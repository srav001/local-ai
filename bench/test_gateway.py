"""Loopback-only gateway tests with a synthetic reader and streaming router."""

from contextlib import closing
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Event, Thread
import unittest
from unittest.mock import patch

from bench import gateway
from bench.test_attachments import PNG, image, user

MODELS = ("code", "puli", "glimmer-3bit", "neutrino-2", "inkling-u3")
FIRST = b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
DONE = b"data: [DONE]\n\n"


class Router(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, body, self.headers))
        if body["model"] == "local-vision":
            self.send_response(self.server.status)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": self.server.answer}}]}).encode())
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(FIRST)
            self.server.finish.wait(5)
            self.wfile.write(DONE)


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.router = ThreadingHTTPServer(("127.0.0.1", 0), Router)
        self.router.calls = []
        self.router.answer = "The badge says BLUE."
        self.router.status = 200
        self.router.finish = Event()
        self.router.finish.set()
        Thread(target=self.router.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(self.router.server_close)
        self.addCleanup(self.router.shutdown)
        self.server = gateway.Gateway(f"127.0.0.1:{self.router.server_port}", MODELS, port=0)
        self.server.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.router.finish.set)

    def client(self):
        return HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)

    def post(self, body, *, status_only=False, **headers):
        with closing(self.client()) as client:
            client.request("POST", gateway.API, json.dumps(body), {"Content-Type": "application/json", **headers})
            with client.getresponse() as response:
                return response.status if status_only else (response.status, response.read())

    def visual(self, model="code", question="What color?", url=PNG):
        return dict(model=model, stream=True, messages=[user(dict(type="text", text=question), image(url))])

    def test_stream_before_upstream_finishes(self):
        self.router.finish.clear()
        payload = dict(model="puli", stream=True, messages=[dict(role="user", content="Hello!")], temperature=0)
        with closing(self.client()) as client:
            client.request("POST", gateway.API, json.dumps(payload),
                           {"Content-Type": "application/json", "Authorization": "Bearer synthetic"})
            with client.getresponse() as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader("Content-Type"), "text/event-stream")
                self.assertEqual(response.getheader("Cache-Control"), "no-store")
                self.assertEqual(response.read(len(FIRST)), FIRST)
                self.router.finish.set()
                self.assertEqual(response.read(), DONE)
        [(path, body, headers)] = self.router.calls
        self.assertEqual((path, body), (gateway.API, payload))
        self.assertNotIn("Authorization", headers)

    def test_image_context_shared_across_profiles_but_not_questions(self):
        for model in MODELS:
            with self.subTest(model=model):
                self.assertEqual(self.post(self.visual(model)), (200, FIRST + DONE))
                _, chat, _ = self.router.calls[-1]
                self.assertEqual(chat["model"], model)
                self.assertTrue(chat["stream"])
                content = chat["messages"][0]["content"]
                self.assertIsInstance(content, str)
                self.assertIn("What color?", content)
                self.assertIn(self.router.answer, content)
                self.assertNotIn(PNG, json.dumps(chat))
        self.assertEqual(len(self.router.calls), 1 + len(MODELS))
        path, reader, _ = self.router.calls[0]
        self.assertEqual((path, reader["model"], reader["stream"]), (gateway.API, "local-vision", False))
        parts = reader["messages"][0]["content"]
        self.assertIn(image(PNG), parts)
        self.assertIn("What color?", parts[-1]["text"])
        self.assertEqual(self.post(self.visual(question="Which label?"))[0], 200)
        self.assertEqual(self.router.calls[-2][1]["model"], "local-vision")

    def test_reader_cache_expires(self):
        with patch.object(gateway, "time") as clock:
            clock.monotonic.return_value = 1
            self.assertEqual(self.post(self.visual())[0], 200)
            clock.monotonic.return_value = 602
            self.router.answer = "New observation"
            self.assertEqual(self.post(self.visual())[0], 200)
        self.assertEqual(len(self.router.calls), 4)
        self.assertIn("New observation", self.router.calls[-1][1]["messages"][0]["content"])

    def test_reader_failures_are_not_cached_or_forwarded(self):
        for upstream, answer, expected in [(400, "bad", 400), (503, "private", 502), (200, " ", 502)]:
            self.router.status, self.router.answer = upstream, answer
            status, body = self.post(self.visual())
            self.assertEqual(status, expected)
            self.assertIn("error", json.loads(body))
            self.assertNotIn(b"private", body)
        self.assertEqual([call[1]["model"] for call in self.router.calls], ["local-vision"] * 3)

    def test_local_only(self):
        for headers in ({"Host": "elsewhere.invalid"}, {"Origin": "https://example.org"},
                        {"Sec-Fetch-Site": "cross-site"}):
            self.assertEqual(self.post(self.visual(), status_only=True, **headers), 403)
        self.assertEqual(self.post(self.visual("local-vision"))[0], 400)
        self.assertEqual(self.post(self.visual(url="https://example.org/image.jpg"))[0], 400)
        self.assertFalse(self.router.calls)

    def test_request_limits(self):
        with patch.object(gateway, "MAX_REQUEST", 100):
            self.assertEqual(self.post(self.visual(), status_only=True), 413)
        for headers in ({"Content-Type": "text/plain"}, {"Content-Encoding": "gzip"}):
            self.assertEqual(self.post(self.visual(), status_only=True, **headers), 400)
        self.assertFalse(self.router.calls)
