"""Verify the local API boundary and launch contract without loading weights."""

import http.client
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import metal


class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    do_POST = do_GET


class MetalTests(unittest.TestCase):
    def send(self, method, path, **headers):
        with metal.LocalServer((metal.HOST, 0), Fixture) as server:
            thread = threading.Thread(target=server.handle_request)
            thread.start()
            client = http.client.HTTPConnection(metal.HOST, server.server_port, timeout=3)
            try:
                client.request(method, path, headers=headers)
                with client.getresponse() as resp:
                    self.assertIsNone(resp.getheader("Access-Control-Allow-Origin"))
                    return resp.status
            finally:
                client.close()
                thread.join(timeout=3)

    def test_api_only(self):
        self.assertEqual(self.send("GET", "/v1/models"), 204)
        self.assertEqual(self.send("POST", "/v1/chat/completions", Host="127.0.0.1:18761"), 204)
        self.assertEqual(self.send("POST", "/api/config"), 403)
        self.assertEqual(self.send("GET", "/v1/models", Origin="https://example.org"), 403)
        self.assertEqual(self.send("GET", "/v1/models", Host="example.org"), 403)

    @patch.dict("os.environ")
    @patch("os.execv")
    def test_inkling_vision(self, launch):
        base = ["inkling-u3", "--port", "19001", "--context", "16384"]
        with TemporaryDirectory() as directory:
            projector = Path(directory) / "mmproj-F16.gguf"
            projector.touch()
            settings = metal.parse_args([*base, "--mmproj", str(projector), "--memory", "9"])
            metal.splash(settings.model, settings.port, settings.context, settings.memory, settings.mmproj)
            args = launch.call_args.args[1]
            self.assertNotIn("--language-only", args)
            self.assertIn("--offline", args)
            for flag, expected in (
                ("--mmproj", projector), ("--max-image-pixels", "1048576"), ("--max-request-size", "24M"),
                ("--model-dir", metal.LOCAL / "models" / metal.SPLASH["inkling-u3"]), ("--max-memory", "9G"),
            ):
                self.assertEqual(args[args.index(flag) + 1], expected)
            for name, file in (("inkling-u3", directory), ("inkling-u3", projector.with_suffix(".missing")),
                               ("qwen4", projector), ("neutrino-2", projector)):
                with self.subTest(name=name, file=file), patch("sys.stderr"), self.assertRaises(SystemExit):
                    metal.parse_args([name, *base[1:], "--mmproj", str(file)])

    @patch.dict("os.environ")
    @patch("os.execv")
    def test_pinned_splash(self, launch):
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "runtime.lock.json").read_text())
        lock = manifest["models"]
        models = json.loads((root / "config/opencode.json").read_text())["providers"]["local"]["models"]
        self.assertEqual(lock.keys(), models.keys())
        for alias in metal.SPLASH.keys() & models.keys():
            with self.subTest(alias=alias):
                context = models[alias]["limit"]["context"]
                metal.splash(alias, 19001, context, 11)
                args = launch.call_args.args[1]
                for flag in ("--offline", "--no-webui", "--language-only"):
                    self.assertIn(flag, args)
                self.assertNotIn("--mmproj", args)
                self.assertNotIn("--max-image-pixels", args)
                self.assertEqual(args[args.index("--max-request-size") + 1], "2M")
                fast = 0 if alias.startswith("qwen4") else 32
                default = 256 if alias in ("inkling-q4", "inkling-u3") else fast
                budgets = {v["id"]: v["body"]["thinking_token_budget"] for v in models[alias]["variants"]}
                self.assertEqual(budgets, {"fast": fast, "think": 1024})
                for flag, expected in (
                    ("--thinking-token-budget", str(default)),
                    ("--port", "19001"), ("--max-cache-disk", "0"), ("--max-concurrent-requests", "1"),
                    ("--max-memory", "11G"), ("--max-context", str(context)), ("--served-model-name", alias),
                ):
                    self.assertEqual(args[args.index(flag) + 1], expected)
                pinned = lock[alias]
                folder = pinned.get("directory", pinned["id"].split("/")[-1])
                model = args[args.index("--model-dir") + 1]
                self.assertIn(str(model.relative_to(metal.LOCAL / "models" / folder)), pinned["weights"])
                draft = args[args.index("--draft-model") + 1]
                self.assertEqual(draft.name, manifest["drafts"][pinned["draft"]]["id"].split("/")[-1])
                if alias.startswith("qwen4"):
                    self.assertEqual(len(pinned["weights"]), 2)
                    self.assertIn("00001-of-00002", model.name)
