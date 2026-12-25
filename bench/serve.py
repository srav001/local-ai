"""Run just this playground's router and monitor its worker on Apple silicon."""

import ctypes as C
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from measure import _children, _sample, _servers, check_memory, sensor_path

ADDRESS = "127.0.0.1:18761"


def drain(router):
    if router.poll() is None:
        router.terminate()  # Give llama-swap its full 90-second unload window.
        try:
            router.wait(timeout=100)
        except subprocess.TimeoutExpired:
            pass
    # Workers have their own process groups. A router crash reparents them
    # but leaves them in the private session created by start_new_session.
    remaining = _servers(router.pid)
    for pid in remaining:
        try:
            if os.getsid(pid) == router.pid:
                os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 90
    while remaining or router.returncode is None:
        if time.monotonic() >= deadline:
            raise RuntimeError("Router or worker still draining; do not launch a second instance.")
        time.sleep(0.1)
        router.poll()
        remaining = _servers(router.pid)


def serve(desktop):
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    physical = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    base = _sample(None, competition=False)
    check_memory(base, base, physical, benchmark=False)
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    router = subprocess.Popen(
        [ROOT / ".local/tools/swap/llama-swap", "-config", "models.yaml", "-listen", ADDRESS],
        cwd=ROOT, start_new_session=True, env={**os.environ, "LOCAL_AI_SENSOR": sensor_path()},
    )
    opener = None
    try:
        ready = active = False
        child = C.c_int()
        last_idle = time.monotonic()
        deadline = last_idle + 10
        while not stopping and router.poll() is None:
            # A null buffer returns an allocation estimate, not a child count.
            count = _children(router.pid, C.byref(child), C.sizeof(child))
            if count < 0:
                raise RuntimeError("Could not monitor router workers.")
            if count:
                check_memory(base, _sample(router.pid, competition=False), physical, benchmark=False)
            elif active or time.monotonic() - last_idle > 5:
                base = _sample(None, competition=False)
                last_idle = time.monotonic()
            active = bool(count)
            if not ready:
                try:
                    with http.open(f"http://{ADDRESS}/v1/models", timeout=0.1):
                        ready = True
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError("Local AI did not become ready.") from None
                if ready:
                    print("Local AI ready. Guard: 15 GB. Idle unload: Light 5 min, others 1 min. Control-C to stop.", flush=True)
                    if desktop:
                        opener = subprocess.Popen(["/usr/bin/open", "-b", "ai.opencode.desktop",
                                                   f"opencode://open-project?directory={quote(str(ROOT))}"])
            if opener and opener.poll() is not None:
                if opener.returncode:
                    raise RuntimeError("Unable to open OpenCode Desktop.")
                opener = None
            time.sleep(0.1)
        if not stopping:
            raise RuntimeError("Router startup failed." if not ready else f"Router exited: {router.returncode}")
    finally:
        drain(router)
        if opener and opener.poll() is None:
            opener.terminate()
            opener.wait()


if __name__ == "__main__":
    try:
        serve("--server-only" not in sys.argv[1:])
    except RuntimeError as error:
        raise SystemExit(f"Local AI stopped: {error}")
