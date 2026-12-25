"""Single-slot offline image reader for the local router. Never accepts paths or URLs."""

import argparse
import base64
import io
import json
import math
import os
import signal
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from PIL import Image, ImageOps

HOST = "127.0.0.1"
MODEL = "local-vision"
CHECKPOINT = Path(__file__).resolve().parents[1] / ".local/models/Qwen3.5-4B-MLX-4bit"
MAX_BODY = 24 * 1024**2
FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP", "image/gif": "GIF"}


def decode_image(url):
    if not isinstance(url, str):
        raise ValueError
    header, sep, payload = url.partition(",")
    mime = header.removeprefix("data:").removesuffix(";base64")
    if not sep or mime not in FORMATS or header != f"data:{mime};base64":
        raise ValueError
    raw = base64.b64decode(payload, validate=True)
    try:
        # Restrict decoders, check the declared type, and read only frame zero.
        with Image.open(io.BytesIO(raw), formats=[FORMATS[mime]]) as im:
            w, h = im.size
            if w * h > 32_000_000 or max(w, h) > 200 * min(w, h):
                raise ValueError
            if w * h > 1024**2:
                scale = 1024 / math.sqrt(w * h)
                im.thumbnail((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            ImageOps.exif_transpose(im, in_place=True)
            return im.convert("RGB")
    except Exception as exc:
        # Decoder errors vary by codec. Never include the source bytes in errors.
        raise ValueError from exc


def parse(data):
    if not isinstance(data, dict) or data.get("model") != MODEL or data.get("stream", False) is not False:
        raise ValueError
    limit = data.get("max_tokens", 512)
    messages = data.get("messages")
    if type(limit) is not int or not 1 <= limit <= 1024 or not isinstance(messages, list) or len(messages) != 1:
        raise ValueError
    msg = messages[0]
    if not isinstance(msg, dict) or msg.get("role") != "user":
        raise ValueError
    parts = msg.get("content")
    if not isinstance(parts, list) or not 2 <= len(parts) <= 5:
        raise ValueError
    content, images = [], []
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError
        if part.get("type") == "text":
            text = part.get("text")
            if not isinstance(text, str) or not text.strip() or len(text.encode()) > 16384 or "<|" in text:
                raise ValueError
            content.append({"type": "text", "text": text})
        elif part.get("type") == "image_url" and isinstance(part.get("image_url"), dict) and len(images) < 4:
            images.append(decode_image(part["image_url"].get("url")))
            content.append({"type": "image"})
        else:
            raise ValueError
    if not images or len(parts) != len(images) + 1:
        raise ValueError
    return [{"role": "user", "content": content}], images, limit


def complete(messages, images, limit):
    from mlx_vlm import generate, load
    from mlx_vlm.utils import estimate_num_image_tokens

    global reader
    if reader is None:
        reader = load(str(CHECKPOINT.resolve(strict=True)), trust_remote_code=False, local_files_only=True)
    model, processor = reader
    tokenizer = processor.tokenizer
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    # One image placeholder expands to a grid of visual tokens. Reserve space for the answer.
    tokens = len(tokenizer.encode(prompt)) + sum(estimate_num_image_tokens(processor, im.height, im.width) - 1 for im in images)
    if tokens + limit > 8192:
        raise ValueError
    result = generate(model, processor, prompt, image=images, temperature=0, max_tokens=limit, verbose=False,
                      prefill_step_size=512)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": result.text},
                     "finish_reason": result.finish_reason}],
        "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.generation_tokens,
                  "total_tokens": result.total_tokens},
    }


reader = None


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *_):
        pass

    def parse_request(self):
        if not super().parse_request():
            return False
        if (
            self.headers.get_all("Host") not in ([f"{HOST}:{self.server.server_port}"], [f"{HOST}:18761"])
            or "Origin" in self.headers
            or (self.command, self.path) not in {("GET", "/health"), ("POST", "/v1/chat/completions")}
        ):
            self.send_error(403)
            return False
        return True

    def reply(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200, {"status": "ok"})

    def do_POST(self):
        lengths = self.headers.get_all("Content-Length", [])
        if (len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit() or len(lengths[0]) > 10
                or "Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers
                or self.headers.get_content_type() != "application/json"):
            self.send_error(400)
            return
        size = int(lengths[0])
        if size > MAX_BODY:
            self.send_error(413)
            return
        try:
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError
            args = parse(json.loads(body.decode("utf-8")))
            del body
            response = complete(*args)
        except (ValueError, RecursionError):
            self.reply(400, {"error": {"message": "Invalid visual input or context limit exceeded."}})
        except Exception:
            self.reply(500, {"error": {"message": "Local visual reader failed."}})
        else:
            self.reply(200, response)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import mlx.core as mx
    mx.set_cache_limit(128 << 20)
    # Synchronous HTTPServer keeps MLX on one thread and drains the active turn on exit.
    with HTTPServer((HOST, args.port), Handler) as server:
        def stop(*_):
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        server.serve_forever(poll_interval=0.05)
