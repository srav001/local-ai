"""Local OpenAI Chat Completions adapter for packed Loyal Puli 1.5 30B."""

import argparse
import copy
import json
import os
import select
import socket
import sys
import threading
import time
import uuid
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL = "puli"
CREDIT = "Powered by Loyal Puli 1.5 30B by Loyal"
STOP_IDS = {200001, 200008}
MAX_BODY = 4 << 20
ROOT = Path(__file__).resolve().parents[1]


class RequestError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def input_messages(request):
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a nonempty array")
    messages = copy.deepcopy(messages)
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in (
            "system",
            "developer",
            "user",
            "assistant",
            "tool",
        ):
            raise RequestError("Invalid message role")
        if message["role"] == "developer":
            message["role"] = "system"
        content = message.get("content")
        if isinstance(content, list):
            if any(
                not isinstance(part, dict)
                or part.get("type") != "text"
                or not isinstance(part.get("text"), str)
                for part in content
            ):
                raise RequestError("Puli accepts text only")
        elif content is not None and not isinstance(content, str):
            raise RequestError("Puli accepts text only")
        calls = message.get("tool_calls")
        if calls is None:
            continue
        if not isinstance(calls, list) or message["role"] != "assistant":
            raise RequestError("tool_calls must be an array on an assistant message")
        for call in calls:
            try:
                if call.get("type", "function") != "function":
                    raise ValueError
                function = call["function"]
                if not isinstance(function.get("name"), str) or not function["name"]:
                    raise ValueError
                args = function["arguments"]
                function["arguments"] = json.loads(args) if isinstance(args, str) else args
                if not isinstance(function["arguments"], dict):
                    raise ValueError
            except (AttributeError, KeyError, TypeError, ValueError):
                raise RequestError("Tool calls need a function name and object arguments") from None
    return messages


def request_tools(request):
    choice = request.get("tool_choice")
    if choice not in (None, "auto", "none"):
        raise RequestError("Only auto and none tool_choice are supported")
    tools = request.get("tools")
    if tools is None or choice == "none":
        return []
    if not isinstance(tools, list):
        raise RequestError("tools must be an array")
    normalized = []
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise RequestError("Only function tools are supported")
        fn = tool.get("function")
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise RequestError("Function tools need a name")
        if fn["name"] in names:
            raise RequestError("Function tool names must be unique")
        names.add(fn["name"])
        parameters = fn.get("parameters")
        if parameters is not None and not isinstance(parameters, dict):
            raise RequestError("Function parameters must be a JSON schema object")
        normalized.append(
            {
                "type": "function",
                "function": {
                    "description": "",
                    **fn,
                    "parameters": parameters or {"type": "object"},
                },
            }
        )
    return normalized


def response_parser(tokenizer, ids, tools):
    from transformers.utils.chat_parsing import ResponseParser

    # ATEM strings are literal. Apply types from the tool schema, not JSON
    # guessing (which would turn a string value such as "false" into False).
    schema = copy.deepcopy(tokenizer.response_template)
    schema["fields"]["tool_calls"]["content_args"]["value_parser"] = {
        "name": "text",
        "args": {"strip": False},
    }
    return ResponseParser(schema, prefix=ids, tools=tools, tokenizer=tokenizer)


def deltas(parser, tokens, limit, tool_names, check_client):
    """Yield text deltas and explicit, complete ATEM invocations."""
    index = count = 0
    last = None
    timed = os.environ.get("LOCAL_AI_TIMINGS") == "1"
    first_at = last_at = None

    def convert(events, accept_tools):
        nonlocal index
        for event in events:
            field = event["field"]
            if event["type"] == "region_chunk" and field in ("content", "reasoning_content"):
                if event["text"]:
                    yield {field: event["text"]}
            elif event["type"] == "region_close" and field == "tool_calls" and accept_tools:
                function = event["value"]["function"]
                if function["name"] not in tool_names:
                    raise RuntimeError("Model requested an undeclared tool")
                yield {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": "call_" + uuid.uuid4().hex,
                            "type": "function",
                            "function": {
                                "name": function["name"],
                                "arguments": json.dumps(
                                    function["arguments"], ensure_ascii=False, allow_nan=False
                                ),
                            },
                        }
                    ]
                }
                index += 1

    yield {"role": "assistant"}, None, 0
    check_client()
    for batch in tokens:
        check_client()
        if not batch:
            continue
        if timed:
            last_at = time.perf_counter()
            if not count:
                first_at = last_at
                first_count = len(batch)
        count += len(batch)
        last = batch[-1]
        for delta in convert(parser.feed(batch), accept_tools=True):
            yield delta, None, count

    if timed and count and last_at > first_at:
        rate = (count - first_count) / (last_at - first_at)
        print(f"Puli decode: {count} tokens, {rate:.3f} tok/s", flush=True)

    # finalize() also closes *unterminated* regions. Never execute a call
    # manufactured from an incomplete generation at this point.
    _, tail = parser.finalize()
    for delta in convert(tail, accept_tools=False):
        yield delta, None, count
    reason = "tool_calls" if index else ("stop" if last in STOP_IDS or count < limit else "length")
    yield {}, reason, count


class Engine:
    def __init__(self, tokenizer, model, generate, context):
        self.tokenizer = tokenizer
        self.model = model
        self.generate = generate
        self.context = min(context, model.c["max_position_embeddings"])
        self.busy = threading.Lock()

    def prepare(self, request):
        if request.get("model", MODEL) != MODEL:
            raise RequestError(f"Unknown model; use {MODEL}", 404)
        if request.get("n", 1) != 1:
            raise RequestError("Only one completion per request is supported")
        if request.get("stop"):
            raise RequestError("Custom stop sequences are not supported")
        if "stream" in request and not isinstance(request["stream"], bool):
            raise RequestError("stream must be a boolean")
        options = request.get("stream_options")
        if options is not None and (
            not isinstance(options, dict) or not isinstance(options.get("include_usage", False), bool)
        ):
            raise RequestError("stream_options.include_usage must be a boolean")
        tools = request_tools(request)
        kwargs = request.get("chat_template_kwargs")
        if kwargs is not None and not isinstance(kwargs, dict):
            raise RequestError("chat_template_kwargs must be an object")
        kwargs = kwargs or {}
        effort = (
            request.get("reasoning_effort")
            or kwargs.get("reasoning_effort")
            or kwargs.get("reasoning_strength")
            or "low"
        )
        if effort not in ("low", "medium", "high", "xhigh"):
            raise RequestError("Use low, medium, high or xhigh reasoning effort")
        requested = request.get("max_completion_tokens")
        if requested is None:
            requested = request.get("max_tokens")
        if requested is None:
            requested = 4096
        if type(requested) is not int or requested < 1:
            raise RequestError("max_tokens must be a positive integer")
        temperature = self.number(request, "temperature", 0.0, 0, 2)
        top_p = self.number(request, "top_p", 0.95, 0, 1)
        messages = input_messages(request)
        try:
            ids = self.tokenizer.apply_chat_template(
                messages,
                tools=tools,
                tokenize=True,
                return_dict=False,
                reasoning_effort=effort,
                add_generation_prompt=True,
                response_format=request.get("response_format"),
            )
        except (ValueError, TypeError, KeyError, UnicodeError) as exc:
            raise RequestError("Could not render the supplied messages or tools") from exc
        limit = min(requested, self.context - len(ids))
        if limit < 1:
            raise RequestError(f"No generation room within {self.context} token context")
        return (
            ids,
            limit,
            response_parser(self.tokenizer, ids, tools),
            {fn["function"]["name"] for fn in tools},
            temperature,
            top_p,
        )

    @staticmethod
    def number(request, key, default, minimum, maximum):
        value = request.get(key)
        if value is None:
            return default
        if type(value) not in (int, float) or not minimum <= value <= maximum:
            raise RequestError(f"{key} must be between {minimum} and {maximum}")
        return float(value)

    def complete(self, ids, limit, parser, tool_names, temperature, top_p, check_client):
        tokens = self.generate(
            self.model, ids, limit, temperature=temperature, top_p=top_p, check_client=check_client
        )
        with closing(tokens):
            yield from deltas(parser, tokens, limit, tool_names, check_client)


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def response_headers(self, status, content_type, length=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("X-Model-Attribution", CREDIT + " (https://loyal.ai)")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def json_response(self, status, value):
        payload = json.dumps(value, allow_nan=False).encode()
        self.response_headers(status, "application/json", len(payload))
        self.wfile.write(payload)

    def error_response(self, status, message):
        self.json_response(
            status,
            {
                "error": {
                    "message": message,
                    "type": "server_error" if status >= 500 else "invalid_request_error",
                }
            },
        )

    def check_host(self):
        host = self.headers.get("Host", "").partition(":")[0].lower()
        # Reject DNS rebinding and foreign browser origins. Non-browser
        # loopback clients, including the desktop router, need no CORS.
        if host not in ("127.0.0.1", "localhost") or self.headers.get("Origin"):
            raise RequestError("This endpoint is for local clients only", 403)

    def do_GET(self):
        try:
            self.check_host()
            if self.path in ("/", "/health"):
                self.json_response(200, {"status": "ok", "model": MODEL})
            elif self.path.rstrip("/") == "/v1/models":
                self.json_response(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": MODEL, "object": "model", "owned_by": "Loyal"},
                        ],
                    },
                )
            else:
                self.error_response(404, "Not found")
        except RequestError as error:
            self.error_response(error.status, str(error))
        except (ConnectionError, TimeoutError):
            pass

    def request_json(self):
        if self.headers.get("Transfer-Encoding") or self.headers.get_content_type() != "application/json":
            raise RequestError("Send application/json with a Content-Length", 415)
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            raise RequestError("A valid Content-Length is required", 411)
        if len(lengths[0]) > 10 or int(lengths[0]) > MAX_BODY:
            raise RequestError("Request body exceeds 4 MiB", 413)
        size = int(lengths[0])
        try:
            body = self.rfile.read(size)
            if len(body) != size:
                raise RequestError("Incomplete request body")
            request = json.loads(body)
        except (ValueError, UnicodeError, RecursionError):
            raise RequestError("Invalid JSON request") from None
        if not isinstance(request, dict):
            raise RequestError("Request must be a JSON object")
        return request

    def check_client(self):
        # MSG_PEEK does not consume any request data. Detect a cancelled
        # client even when generated tokens are buffered by the parser.
        if select.select([self.connection], [], [], 0)[0]:
            if not self.connection.recv(1, socket.MSG_PEEK):
                raise ConnectionResetError

    def event(self, value):
        body = value if isinstance(value, str) else json.dumps(value, allow_nan=False)
        self.wfile.write(f"data: {body}\n\n".encode())
        self.wfile.flush()

    def do_POST(self):
        started = False
        try:
            self.check_host()
            if self.path.rstrip("/") != "/v1/chat/completions":
                raise RequestError("Not found", 404)
            request = self.request_json()
            engine = self.server.engine
            while not engine.busy.acquire(timeout=0.2):
                self.check_client()
            try:
                self.check_client()
                prepared = engine.prepare(request)
                stream = request.get("stream", False)
                include_usage = (request.get("stream_options") or {}).get("include_usage", False)
                base = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": MODEL}
                chunk = {**base, "object": "chat.completion.chunk"}
                fields = {"content": [], "reasoning_content": []}
                calls = []
                if stream:
                    started = True
                    self.response_headers(200, "text/event-stream")
                with closing(engine.complete(*prepared, self.check_client)) as completion:
                    for delta, finish, count in completion:
                        if stream:
                            self.event(
                                {
                                    **chunk,
                                    "choices": [
                                        {"index": 0, "delta": delta, "finish_reason": finish},
                                    ],
                                    **({"usage": None} if include_usage else {}),
                                }
                            )
                        else:
                            for key in fields.keys() & delta.keys():
                                fields[key].append(delta[key])
                            for call in delta.get("tool_calls", []):
                                calls.append({k: v for k, v in call.items() if k != "index"})
                prompt_count = len(prepared[0])
                usage = {
                    "prompt_tokens": prompt_count,
                    "completion_tokens": count,
                    "total_tokens": prompt_count + count,
                    "prompt_tokens_details": {"cached_tokens": engine.model.reuse},
                }
                if stream:
                    if include_usage:
                        self.event({**chunk, "choices": [], "usage": usage})
                    self.event("[DONE]")
                else:
                    message = {"role": "assistant", "content": "".join(fields["content"]) or None}
                    if fields["reasoning_content"]:
                        message["reasoning_content"] = "".join(fields["reasoning_content"])
                    if calls:
                        message["tool_calls"] = calls
                    self.json_response(
                        200,
                        {
                            **base,
                            "object": "chat.completion",
                            "choices": [
                                {"index": 0, "message": message, "finish_reason": finish},
                            ],
                            "usage": usage,
                        },
                    )
            finally:
                engine.busy.release()
        except (ConnectionError, TimeoutError):
            pass
        except RequestError as error:
            self.error_response(error.status, str(error))
        except Exception as error:
            self.log_error("Completion failed: %s", type(error).__name__)
            try:
                if started:
                    self.event({"error": {"type": "server_error", "message": "Puli inference failed"}})
                    self.event("[DONE]")
                else:
                    self.error_response(500, "Puli inference failed")
            except (ConnectionError, TimeoutError):
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--m5-prefill", action="store_true", help="Use packed short-prompt kernels on the base M5")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.context < 1:
        parser.error("port must be 1–65535 and context must be positive")

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    # Python -I excludes the script's own directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from engine import load, generate
    from transformers import AutoTokenizer

    model_dir = ROOT / ".local/models/Loyal-Puli-1.5-30B"
    print(CREDIT + " — https://loyal.ai", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = load(model_dir, m5_prefill=args.m5_prefill)
    engine = Engine(tokenizer, model, generate, args.context)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.engine = engine
        print(f"Ready: http://127.0.0.1:{args.port}/v1 (context {engine.context})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
