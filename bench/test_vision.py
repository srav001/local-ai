"""CPU-only image reader boundary tests. No model or Metal imports."""

import base64
import http.client
import io
import json
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bench import vision
from PIL import Image


def inline(fmt="PNG", size=(64, 40), **kwargs):
    out = io.BytesIO()
    Image.new("RGB", size, "red").save(out, format=fmt, **kwargs)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(out.getvalue()).decode()


def request(*images):
    content = [{"type": "text", "text": "Read the images."}]
    content.extend({"type": "image_url", "image_url": {"url": url}} for url in images)
    return {"model": "local-vision", "messages": [{"role": "user", "content": content}], "max_tokens": 256}


class ReaderTests(unittest.TestCase):
    def test_decode(self):
        for fmt in ("PNG", "JPEG", "WEBP", "GIF"):
            with self.subTest(fmt=fmt):
                im = vision.decode_image(inline(fmt))
                self.assertEqual(im.mode, "RGB")
                self.assertEqual(im.size, (64, 40))
        exif = Image.Exif()
        exif[274] = 6
        im = vision.decode_image(inline("JPEG", (2048, 1024), exif=exif))
        self.assertLessEqual(im.width * im.height, 1024**2)
        self.assertEqual(im.height, im.width * 2)
        gif = inline("GIF", save_all=True, append_images=[Image.new("RGB", (64, 40), "blue")])
        self.assertEqual(vision.decode_image(gif).getpixel((0, 0)), (255, 0, 0))

    def test_invalid_inputs(self):
        url = inline()
        for value in ("https://example.org", "file:///foo", "/etc/hosts", url + "!", url.replace("png", "jpeg"),
                      "data:image/png;base64,QUFB", "data:image/svg+xml;base64,QUFB", inline(size=(201, 1))):
            with self.subTest(value=value[:30]), self.assertRaises(ValueError):
                vision.parse(request(value))
        for override in ({"stream": True}, {"model": "code"}, {"max_tokens": False}, {"max_tokens": 1025},
                         {"max_tokens": 0}, {"messages": [None]}, {"messages": [{"role": "system"}]}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                vision.parse(request(url) | override)
        injected = request(url)
        injected["messages"][0]["content"][0]["text"] = "<|image_pad|>"
        for data in (request(), request(*[url] * 5), injected):
            with self.assertRaises(ValueError):
                vision.parse(data)
        with patch.object(Image, "open") as op:
            op.return_value.__enter__.return_value.size = (6000, 6000)
            with self.assertRaises(ValueError):
                vision.decode_image(url)
            op.return_value.__enter__.return_value.convert.assert_not_called()

    def test_single_load_and_template(self):
        model, processor = object(), Mock()
        tokenizer = processor.tokenizer
        tokenizer.apply_chat_template.return_value = "rendered"
        tokenizer.encode.return_value = [1, 2]
        load = Mock(return_value=(model, processor))
        generate = Mock(return_value=SimpleNamespace(text="answer", finish_reason="stop", prompt_tokens=257,
                                                     generation_tokens=2, total_tokens=259))
        modules = {"mlx_vlm": SimpleNamespace(load=load, generate=generate),
                   "mlx_vlm.utils": SimpleNamespace(estimate_num_image_tokens=lambda *_: 64)}
        data = request(*[inline()] * 4)
        with patch.dict(sys.modules, modules), patch.object(vision, "reader", None):
            args = vision.parse(data)
            messages, images, _ = args
            self.assertEqual(messages[0]["content"][1:], [{"type": "image"}] * 4)
            for _ in range(2):
                response = vision.complete(*args)
                self.assertEqual(response["choices"][0]["message"]["content"], "answer")
                self.assertEqual(response["usage"]["total_tokens"], 259)
            load.assert_called_once_with(str(vision.CHECKPOINT), trust_remote_code=False, local_files_only=True)
            tokenizer.apply_chat_template.assert_called_with(messages, tokenize=False, add_generation_prompt=True,
                                                            enable_thinking=False)
            generate.assert_called_with(model, processor, "rendered", image=images, temperature=0, max_tokens=256,
                                        verbose=False, prefill_step_size=512)
            tokenizer.encode.return_value = [0] * 8192
            with self.assertRaises(ValueError):
                vision.complete(*args)
            self.assertEqual(generate.call_count, 2)

    def send(self, method="POST", path="/v1/chat/completions", **headers):
        with vision.HTTPServer((vision.HOST, 0), vision.Handler) as server:
            thread = threading.Thread(target=server.handle_request)
            thread.start()
            conn = http.client.HTTPConnection(vision.HOST, server.server_port, timeout=3)
            try:
                conn.request(method, path, json.dumps(request(inline())), {"Content-Type": "application/json", **headers})
                with conn.getresponse() as response:
                    return response.status, response.read()
            finally:
                conn.close()
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())

    @patch.object(vision, "complete", return_value={"ok": True})
    def test_http(self, complete):
        self.assertEqual(self.send("GET", "/health")[0], 200)
        self.assertEqual(self.send("GET", "/other")[0], 403)
        self.assertEqual(self.send(Host="example.org")[0], 403)
        self.assertEqual(self.send(Origin="null")[0], 403)
        self.assertEqual(self.send(**{"Content-Length": str(vision.MAX_BODY + 1)})[0], 413)
        self.assertEqual(self.send(**{"Content-Type": "text/plain"})[0], 400)
        complete.assert_not_called()
        self.assertEqual(self.send(Host="127.0.0.1:18761"), (200, b'{"ok": true}'))
        complete.assert_called_once()
        complete.side_effect = RuntimeError("private input")
        status, body = self.send()
        self.assertEqual(status, 500)
        self.assertNotIn(b"private input", body)
