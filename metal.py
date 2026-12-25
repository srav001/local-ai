"""Isolated, single-request Apple silicon workers for the local router."""

import argparse
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import signal
import sys
import threading

LOCAL = Path(__file__).resolve().parent / ".local"
HOST = "127.0.0.1"
SPLASH = {
    "inkling": "Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ2_M.gguf",
    "inkling-u2": "Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf",
    "inkling-u3": "Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf",
    "inkling-q4": "Inkling-2-Mini-Q4_K_M-GGUF/Inkling-2-Mini-Q4_K_M.gguf",
    "qwen4": "Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    "qwen4-iq2": "Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf",
}


class LocalServer(ThreadingHTTPServer):
    """Expose only the chat API, not Fermion Studio's UI or control endpoints."""

    def __init__(self, address, handler):
        class ChatOnly(handler):
            timeout = 30

            def _cors(self):
                # The router is the only browser-facing boundary.
                pass

            def parse_request(self):
                if not super().parse_request():
                    return False
                hosts = self.headers.get_all("Host", [])
                if (
                    len(hosts) != 1
                    or hosts[0] not in {f"{HOST}:{self.server.server_port}", f"{HOST}:18761"}
                    or "Origin" in self.headers
                    or (self.command, self.path) not in {("GET", "/v1/models"), ("POST", "/v1/chat/completions")}
                ):
                    self.send_error(403)
                    return False
                return True

        super().__init__(address, ChatOnly)
        self.daemon_threads = False

    def serve_forever(self, poll_interval=0.05):
        # Wait for active handlers before freeing Metal buffers. The Studio
        # default exits after 350 ms even during a long prefill.
        def stop(*_):
            threading.Thread(target=self.shutdown, daemon=True).start()

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        super().serve_forever(poll_interval)


def neutrino(port, context):
    os.environ.update(
        FERMION_HOME=os.environ["HOME"],
        FERMION_NO_PREFIX_AUTOWARM="1",
        COLLIDER_NO_PREFIX_CACHE="1",  # No disk snapshots. Keep the live turn in RAM.
        FERMION_CONV_CACHE_SLOTS="",
    )
    sys.path.insert(0, str(LOCAL / "tools/fermion-0.3.24"))
    from fermion._neutrino2 import profiles, server

    # The pinned SDK creates its handler inside serve_forever. Bind only this
    # worker's copy to the restricted server; never modify the installed SDK.
    server.ThreadingHTTPServer = LocalServer
    rt = server.ColliderRuntime(
        model_path=LOCAL / "models/Neutrino-2/neutrino-2-mac.weights",
        tok_dir=server.TOKENIZER_DIR,
        max_seq=context,
        spec_path=LOCAL / "models/Neutrino-2-Draft/neutrino-2-draft-mac-v4.weights",
        enable_spec=True,
        spec_mode="tree",
        kv_mode=profiles.resolve_kv_mode("auto", context),
    )
    if not rt.spec_enabled:
        raise SystemExit("Neutrino-2 draft unavailable. Check the pinned runtime with restore.py --check.")
    server.serve_forever(
        rt, host=HOST, port=port, effort="none", temperature=0, top_p=1, max_tokens=2048, write_pid_files=False
    )


def splash(name, port, context, memory, mmproj=None):
    tools = LOCAL / "tools/splash-1.9.1-arm64-macos26"
    qwen = name.startswith("qwen4")
    family = "Qwen4-35B-A3B" if qwen else "Inkling-2-Mini"
    # Explicit Fast and Think requests override this server-side default.
    inkling_budget = "256" if name in ("inkling-q4", "inkling-u3") else "32"
    media = ["--language-only"] if mmproj is None else ["--mmproj", mmproj, "--max-image-pixels", "1048576"]
    os.environ["SPLASH_DATA_DIR"] = str(Path.home() / "data")
    python = tools / "python/bin/python3"
    os.execv(python, [
        python, "-I", "-B", tools / "install/launcher.py", "serve",
        "--host", HOST, "--port", str(port), "--offline", *media, "--no-webui",
        "--model", f"local/{name}", "--served-model-name", name, "--announce-served-name",
        "--model-dir", LOCAL / "models" / SPLASH[name],
        "--draft-model", LOCAL / "models" / f"{family}-DFlash2",
        "--max-context", str(context), "--max-memory", f"{memory}G", "--max-concurrent-requests", "1",
        "--max-cache-disk", "0", "--max-request-size", "24M" if mmproj else "2M", "--sampling-default", "temperature=0",
        "--default-reasoning-effort", "none", "--thinking-token-budget", "0" if qwen else inkling_budget,
    ])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[*SPLASH, "neutrino-2"])
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--context", required=True, type=int)
    parser.add_argument("--memory", type=int, choices=range(7, 13), default=11, help="Splash Metal budget, GiB")
    parser.add_argument("--mmproj", type=Path, metavar="FILE", help="Local Inkling Uncensored vision projector")
    args = parser.parse_args(argv)
    if args.mmproj is not None and (args.model != "inkling-u3" or not args.mmproj.is_file()):
        parser.error("--mmproj requires inkling-u3 and an existing local projector file")
    return args


if __name__ == "__main__":
    args = parse_args()
    os.umask(0o077)
    home = LOCAL / "state" / args.model
    home.mkdir(parents=True, exist_ok=True)
    os.environ.clear()
    os.environ.update(
        HOME=str(home), PATH="/usr/bin:/bin:/usr/sbin:/sbin", NO_PROXY="127.0.0.1,localhost",
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
    )
    if args.model in SPLASH:
        splash(args.model, args.port, args.context, args.memory, args.mmproj)
    else:
        neutrino(args.port, args.context)
