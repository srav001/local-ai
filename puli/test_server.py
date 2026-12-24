"""CPU-only server tests using the supplied tokenizer and fake generation."""

import http.client
import json
import os
import socket
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

# Also permit python -I puli/test_server.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from server import CREDIT, Engine, Handler, MAX_BODY, ROOT

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Lookup values",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "count": {"type": "integer"},
                    "data": {"type": "object"},
                    "active": {"type": "boolean"},
                },
            },
        },
    }
]
CALL = (
    '<atem:function_calls>\n<atem:invoke name="lookup">\n'
    '<atem:parameter name="path">  false  </atem:parameter>\n'
    '<atem:parameter name="count">2</atem:parameter>\n'
    '<atem:parameter name="data">{"a":1}</atem:parameter>\n'
    '<atem:parameter name="active">true</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)
OUTPUT = " to=self<|message|>Thinking.<|eom|><|start|>assistant to=lookup<|message|>" + CALL + "<|eot|>"
ARGS = {"path": "  false  ", "count": 2, "data": {"a": 1}, "active": True}


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        from transformers import AutoTokenizer

        model_dir = ROOT / ".local/models/Loyal-Puli-1.5-30B"
        if not (model_dir / "tokenizer.json").is_file():
            raise unittest.SkipTest("Puli tokenizer not available locally")
        cls.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    def setUp(self):
        self.model = SimpleNamespace(c={"max_position_embeddings": 131072}, reuse=0)
        self.engine = Engine(self.tokenizer, self.model, self.generate, 32768)
        self.output = OUTPUT
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.engine = self.engine
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02})
        self.thread.start()
        self.addCleanup(self.close_server)

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def generate(self, model, ids, limit, **kwargs):
        model.reuse = 12
        for token in self.tokenizer.encode(self.output, add_special_tokens=False)[:limit]:
            yield [token]

    def payload(self, **kwargs):
        return {
            "model": "puli",
            "messages": [{"role": "user", "content": "Lookup values"}],
            "tools": TOOLS,
            **kwargs,
        }

    def request(self, method="POST", path="/v1/chat/completions", payload=None, headers=None):
        client = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            data = json.dumps(payload).encode() if payload is not None else None
            client.request(
                method, path, body=data, headers={"Content-Type": "application/json", **(headers or {})}
            )
            response = client.getresponse()
            return response.status, response.getheaders(), response.read()
        finally:
            client.close()

    def completion(self, **kwargs):
        status, headers, body = self.request(payload=self.payload(**kwargs))
        self.assertEqual(status, 200, body)
        self.assertIn(CREDIT, dict(headers)["X-Model-Attribution"])
        if kwargs.get("stream"):
            items = [line[6:] for line in body.decode().splitlines() if line.startswith("data: ")]
            self.assertEqual(items[-1], "[DONE]")
            return [json.loads(item) for item in items[:-1]]
        return json.loads(body)

    def test_models_and_nonstream_tool_history(self):
        status, _, body = self.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["data"][0]["id"], "puli")
        result = self.completion()
        choice = result["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        message = choice["message"]
        self.assertEqual(message["reasoning_content"], "Thinking.")
        self.assertIsNone(message["content"])
        call = message["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), ARGS)
        self.assertEqual(result["usage"]["prompt_tokens_details"], {"cached_tokens": 12})
        history = self.payload()["messages"] + [
            message,
            {"role": "tool", "tool_call_id": call["id"], "content": "result"},
        ]
        ids, *_ = self.engine.prepare(self.payload(messages=history))
        prompt = self.tokenizer.decode(ids)
        self.assertIn('<atem:parameter name="path">  false  </atem:parameter>', prompt)
        self.assertIn('<tool_output name="lookup">\nresult', prompt)

    def test_stream_parallel_calls_and_usage(self):
        self.output = (
            OUTPUT.removesuffix("<|eot|>")
            + "<|eom|><|start|>assistant to=lookup<|message|>"
            + CALL
            + "<|eot|>"
        )
        chunks = self.completion(stream=True, stream_options={"include_usage": True})
        choices = [event["choices"][0] for event in chunks[:-1]]
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        calls = [c["delta"]["tool_calls"][0] for c in choices if c["delta"].get("tool_calls")]
        self.assertEqual([call["index"] for call in calls], [0, 1])
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        self.assertTrue(all(json.loads(call["function"]["arguments"]) == ARGS for call in calls))
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 12)

    def test_stream_text_reasoning_and_truncated_tool(self):
        text = "Olá 🌍\n世界"
        self.output = (
            " to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>" + text + "<|eot|>"
        )
        chunks = self.completion(stream=True)
        deltas = [chunk["choices"][0]["delta"] for chunk in chunks]
        self.assertEqual("".join(delta.get("content", "") for delta in deltas), text)
        self.assertEqual("".join(delta.get("reasoning_content", "") for delta in deltas), "Plan.")
        self.output = OUTPUT.split("</atem:invoke>")[0]
        limit = len(self.tokenizer.encode(self.output, add_special_tokens=False))
        result = self.completion(max_tokens=limit)["choices"][0]
        self.assertEqual(result["finish_reason"], "length")
        self.assertNotIn("tool_calls", result["message"])

    def test_request_guards(self):
        checks = [
            ({"Host": "example.com"}, self.payload(), 403),
            ({"Origin": "https://example.com"}, self.payload(), 403),
            ({"Content-Length": str(MAX_BODY + 1)}, None, 413),
            ({"Transfer-Encoding": "chunked"}, None, 415),
            ({}, self.payload(messages=[]), 400),
            ({}, self.payload(max_tokens=-1), 400),
            ({}, self.payload(model="unknown"), 404),
            ({}, self.payload(temperature="infinite"), 400),
            ({}, self.payload(chat_template_kwargs={"reasoning_strength": "none"}), 400),
            ({}, self.payload(tool_choice="required"), 400),
        ]
        for headers, payload, expected in checks:
            with self.subTest(expected=expected, headers=headers):
                status, response_headers, raw = self.request(payload=payload, headers=headers)
                self.assertEqual(status, expected, raw)
                self.assertIn("error", json.loads(raw))
                self.assertNotIn("Access-Control-Allow-Origin", dict(response_headers))

    def test_modes_and_context(self):
        for options, strength in [
            ({}, 8),
            ({"reasoning_effort": "medium"}, 32),
            ({"reasoning_effort": "high"}, 256),
            ({"reasoning_effort": "xhigh"}, 512),
            ({"chat_template_kwargs": {"reasoning_effort": "medium"}}, 32),
            ({"chat_template_kwargs": {"reasoning_strength": "high"}}, 256),
        ]:
            request = self.payload(**options)
            ids, *_ = self.engine.prepare(request)
            self.assertIn(f"Reasoning strength: {strength}.", self.tokenizer.decode(ids))
            self.engine.context = len(ids) + 1
            self.assertEqual(self.engine.prepare(request)[1], 1)
            self.engine.context = len(ids)
            self.assertEqual(self.request(payload=request)[0], 400)
            self.engine.context = 32768

    def test_inference_errors(self):
        def fail(*args, **kwargs):
            yield from ()
            raise ValueError("internal failure")

        self.engine.generate = fail
        status, _, raw = self.request(payload=self.payload())
        self.assertEqual(status, 500)
        self.assertNotIn(b"internal failure", raw)
        events = self.completion(stream=True)
        self.assertEqual(events[-1]["error"]["type"], "server_error")
        self.assertNotIn("internal failure", str(events))

    def test_disconnect_closes_generator(self):
        started, release, closed = threading.Event(), threading.Event(), threading.Event()

        def generate(*args, **kwargs):
            try:
                started.set()
                release.wait(5)
                yield [200008]
            finally:
                closed.set()

        self.engine.generate = generate
        body = json.dumps(self.payload(stream=True)).encode()
        with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=5) as client:
            client.sendall(
                (
                    "POST /v1/chat/completions HTTP/1.1\r\n"
                    "Host: 127.0.0.1:19761\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n"
                ).encode()
                + body
            )
            self.assertTrue(started.wait(5))
            client.shutdown(socket.SHUT_RDWR)
        release.set()
        self.assertTrue(closed.wait(5))


if __name__ == "__main__":
    unittest.main()
