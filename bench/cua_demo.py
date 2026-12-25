"""End-to-end OpenCode smoke test. Only the disposable Swift target can receive input."""

import json
import os
from pathlib import Path
import plistlib
import pwd
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cua import Control, Driver, checked, serve

APP = "CuaPlayground"
TITLE = "Cua smoke test"
BUNDLE = "local.playground.cua-demo"


class Demo(Control):
    """Allow only this test's six labelled buttons, once, after seeing its pixels."""

    def __init__(self, driver, pid, window):
        super().__init__(driver)
        self.only = dict(pid=pid, window_id=window)
        self.buttons = {}
        self.attempted = False

    def find(self, app, window):
        if app != APP or window not in (None, self.only["window_id"]):
            raise ValueError("Wrong demo target.")
        return self.only

    def format_state(self, app, target, state):
        if target != self.only or state.get("window_title") != TITLE:
            raise ValueError("Demo window changed.")
        self.buttons = {e["element_token"]: e["label"] for e in state["elements"]
                        if e["role"] == "AXButton" and e.get("label") and e.get("enabled")}
        return super().format_state(app, target, state)

    def control(self, app, action, **kwargs):
        button = self.buttons.get(kwargs.get("token"))
        if self.attempted or not (action == "see" or (action == "click" and button)):
            raise ValueError("Only see, then one labelled button click, are available.")
        self.attempted = action == "click"
        output = super().control(app, action, **kwargs)
        if self.attempted:
            if f"Matched: {button}" not in output["content"][0]["text"]:
                raise ValueError("The demo did not confirm the requested selection.")
            Path(sys.argv[4]).write_text(button)
        return output


def launch(folder, driver):
    bundle = folder / (APP + ".app")
    contents = bundle / "Contents"
    (contents / "MacOS").mkdir(parents=True)
    (contents / "Info.plist").write_bytes(plistlib.dumps(dict(
        CFBundleIdentifier=BUNDLE, CFBundleName=APP, CFBundleExecutable=APP, CFBundlePackageType="APPL", LSUIElement=True)))
    subprocess.run(["/usr/bin/swiftc", HERE / "CuaDemo.swift", "-o", contents / "MacOS" / APP], check=True)
    subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", bundle], check=True)
    result = checked(driver.call("launch_app", name=str(bundle), creates_new_application_instance=True))
    if result.get("bundle_id") != BUNDLE or not result.get("pid"):
        raise RuntimeError("Cua did not identify the test app.")
    pid = result["pid"]
    for _ in range(20):
        windows = checked(driver.call("list_windows", pid=pid, on_screen_only=True))["windows"]
        targets = [w["window_id"] for w in windows if w["pid"] == pid and w["app_name"] == APP and w["title"] == TITLE]
        if len(targets) == 1:
            return pid, targets[0]
        time.sleep(0.15)
    raise RuntimeError("Cua did not identify the test window.")


def demo(folder, model="code"):
    from coding import CLI, ROOT, fixture

    project = json.loads((ROOT / "opencode.json").read_text())
    url = project["providers"]["local"]["settings"]["baseURL"].removesuffix("/v1")
    if url != "http://127.0.0.1:18760" or "cua" not in project.get("mcp", {}).get("servers", {}):
        raise SystemExit("Enable --cua, then start Local AI.command first.")
    if model not in project["providers"]["local"]["models"]:
        raise SystemExit("Choose an installed model ID.")
    work, env = fixture(folder, model, url, 512, variant="fast")
    env["OPENCODE_DISABLE_MODELS_FETCH"] = "1"
    path = work / "opencode.json"
    cfg = json.loads(path.read_text())
    driver = Driver()
    try:
        pid, window = launch(folder, driver)
    finally:
        driver.close()
    proof = folder / "matched"
    cfg["mcp"] = project["mcp"]
    cfg["mcp"]["servers"]["cua"]["command"] = [
        sys.executable, "-IB", str(Path(__file__).resolve()), "--bridge", str(pid), str(window), str(proof)]
    cfg["policies"] = project["policies"]
    # The non-interactive harness cannot approve actions. Authorize only the
    # restricted one-click fixture here. The actual project always asks.
    cfg["agents"]["local"]["permissions"] = [
        dict(action="*", resource="*", effect="deny"),
        dict(action="cua_control", resource="*", effect="allow"),
    ]
    path.write_text(json.dumps(cfg))
    prompt = (f'Use cua_control with app "{APP}" and action "see" now. Read the large Select heading '
              'in the screenshot. Use action "click" once with the exact token of the button named '
              'in that heading. If no button matches do nothing. Report the observed result briefly.')
    try:
        proc = subprocess.run([CLI, "run", "--standalone", "--format", "json", prompt], env=env, cwd=work,
                              capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
        if proc.returncode:
            raise SystemExit(f"OpenCode exited with status {proc.returncode}.")
        output = proc.stdout
    except subprocess.TimeoutExpired:
        if not proof.is_file():
            raise SystemExit("Timed out without a verified click.") from None
        print("The click was verified, but OpenCode timed out writing its summary.")
        output = ""
    for line in output.splitlines():
        if not line.startswith("{"):
            continue
        event = json.loads(line)
        if event.get("type") == "tool_use":
            state = event["part"]["state"]
            print(event["part"]["tool"], state["input"].get("action"), state["status"])
    if not proof.is_file():
        raise SystemExit("No verified match. Check launcher, permissions and model output.")
    print("Verified in Cua Driver: Matched:", proof.read_text())


if __name__ == "__main__":
    if sys.argv[1:2] == ["--bridge"]:
        # Only the signed driver needs the real user's TCC service; OpenCode
        # itself runs in the synthetic, temporary home from coding.fixture.
        os.environ["HOME"] = pwd.getpwuid(os.getuid()).pw_dir
        driver = Driver()
        try:
            serve(Demo(driver, int(sys.argv[2]), int(sys.argv[3])))
        finally:
            driver.close()
    else:
        from argparse import ArgumentParser
        parser = ArgumentParser(description=__doc__)
        parser.add_argument("--model", default="code", help="Installed model ID (default: code)")
        args = parser.parse_args()
        with TemporaryDirectory(dir=HERE.parent / ".local") as temp:
            demo(Path(temp), args.model)
