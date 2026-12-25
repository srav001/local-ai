"""OpenCode editing trials: isolated project, real tools, out-of-project checks."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from measure import _footprint
from fixture_shell import replacement

ROOT = Path(__file__).resolve().parents[1]
CLI = "/Applications/OpenCode.app/Contents/Resources/opencode-cli"


def score(source, tests):
    """No evaluation on the host outside the sandboxed child."""
    if len(source) > 16000:
        return False
    with subprocess.Popen(
        [sys.executable, "-ISB", str(ROOT / "bench/check.py")],
        env={},
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd="/",
    ) as child:
        child.stdin.write(json.dumps([source, tests]).encode())
        child.stdin.close()
        deadline = time.monotonic() + 6
        while child.poll() is None:
            if time.monotonic() > deadline or (_footprint(child.pid) or 0) > 256 << 20:
                child.terminate()
                return False
            time.sleep(0.02)
        if child.returncode == 2:
            raise RuntimeError("macOS sandbox unavailable; refusing to score")
        if child.returncode == 3:
            raise RuntimeError("Grader blocked a dependency or attempted I/O; review before scoring")
        return child.returncode == 42


def fixture(
    base, model, url, turn_tokens, prompt_override=None, *, sampling=None, variant=None, write_fixture=False
):
    for folder in ("home", "config/opencode", "cache", "tmp", "data", "state", "work", "bin"):
        (base / folder).mkdir(parents=True)
    env = dict(
        HOME=str(base / "home"),
        USER="local",
        LOGNAME="local",
        PATH="/usr/bin:/bin:/usr/sbin:/sbin",
        TMPDIR=str(base / "tmp") + "/",
        NO_PROXY="127.0.0.1,localhost",
        OPENCODE_DISABLE_AUTOUPDATE="true",
        OPENCODE_DISABLE_FREE_MODELS="1",
    )
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env[key] = "http://127.0.0.1:1"
    for name in ("config", "data", "state", "cache"):
        env["XDG_" + name.upper() + "_HOME"] = str(base / name)
    work = base / "work"
    subprocess.run(["git", "init", "-q"], check=True, cwd=work, env=env)
    config = json.loads((ROOT / "opencode.json").read_text())
    # Trial workspaces never inherit access to the Mac or a parent project's MCP.
    env.update(OPENCODE_DISABLE_PROJECT_CONFIG="1", OPENCODE_CONFIG=str(work / "opencode.json"))
    config.pop("mcp", None)
    config["policies"] = [p for p in config["policies"] if p["action"] != "mcp.use" or p["effect"] == "deny"]
    agent = config["agents"]["local"]
    agent["permissions"] = [p for p in agent["permissions"] if p["action"] != "cua_control"]
    # Both the configured shell and environment point to a data-only test
    # double. No generated command runs in the real login shell.
    shell = base / "bin/bash"
    shutil.copyfile(ROOT / "bench/fixture_shell.py", shell)
    shell.chmod(0o700)
    env["SHELL"] = config["shell"] = str(shell)
    provider = config["providers"]["local"]
    provider["settings"]["baseURL"] = url + "/v1"
    if sampling:
        provider["body"].update(sampling)
    key = model if model in provider["models"] else "target"
    # The MLX worker uses its checkpoint path. Other profiles work without Light installed.
    definition = provider["models"]["code" if key == "target" else key]
    definition["modelID"] = model
    definition["limit"]["output"] = turn_tokens
    provider["models"] = {key: definition}
    config["model"] = "local/" + key
    agent = config["agents"]["local"]
    if variant:
        if variant not in {v["id"] for v in definition.get("variants", [])}:
            raise ValueError(f"No variant named {variant} for {model}")
        agent["model"] = f"local/{key}#{variant}"
    if prompt_override is not None:
        agent["system"] = prompt_override
    # Preserve Desktop's step limit and approvals unless a repair requires
    # writing to the isolated, non-executing heredoc handler.
    if write_fixture:
        agent["permissions"].append(dict(action="shell", resource="*", effect="allow"))
    (work / "opencode.json").write_text(json.dumps(config))
    return work, env


def final_text(events, turns):
    """Score only the last reply, not narration from earlier tool turns."""
    message = turns[-1].get("messageID") if turns and turns[-1]["reason"] == "stop" else None
    if not message:
        return ""
    return "".join(e["part"]["text"] for e in events
                   if e["type"] == "text" and e["part"].get("messageID") == message)


def run_case(work, env, prompt, path, name, guard):
    start = time.monotonic()
    with (
        path.open("wb") as out,
        subprocess.Popen(
            [CLI, "run", "--standalone", "--format", "json", prompt],
            cwd=work,
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        ) as p,
    ):
        try:
            while p.poll() is None:
                guard()
                if time.monotonic() - start > 180:
                    raise TimeoutError("OpenCode task deadline")
                time.sleep(0.1)
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=20)
    stop = time.monotonic()
    events = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    calls = [e["part"] for e in events if e["type"] == "tool_use"]
    turns = [e["part"] for e in events if e["type"] == "step_finish"]
    tools = [c["tool"] for c in calls]
    errors = sum(c["state"]["status"] != "completed" for c in calls)
    finished = bool(
        turns
        and turns[-1]["reason"] == "stop"
        and p.returncode == 0
        and all(t["reason"] != "length" for t in turns)
        and not any(e["type"] == "error" for e in events)
    )
    result = dict(
        name=name,
        start=start,
        stop=stop,
        wall=stop - start,
        tools=tools,
        tool_errors=errors,
        turns=len(turns),
        finished=finished,
        tokens=[t.get("tokens") for t in turns],
    )
    return result, calls, final_text(events, turns)


def evaluate(
    model, url, tasks, guard, results, run_path, turn_tokens, prompt_override, sampling=None, variant=None
):
    if not score("x=1", "assert x==1") or not score(
        """try:
    open("/etc/hosts")
except PermissionError:
    blocked = True
""",
        "assert blocked",
    ):
        raise RuntimeError("Invalid grader sandbox")
    with tempfile.TemporaryDirectory(prefix="oc-eval-") as tmp:
        work, env = fixture(
            Path(tmp),
            model,
            url,
            turn_tokens,
            prompt_override,
            sampling=sampling,
            variant=variant,
            write_fixture=True,
        )
        config = (work / "opencode.json").read_bytes()
        target = work / "solution.py"
        for task in tasks:
            guard()
            target.write_text(task["source"])
            prompt = (
                "Use read to inspect solution.py. " + task["prompt"] + " Keep the function signature. "
                "Use shell once to replace solution.py with a single quoted heredoc: "
                "cat > solution.py <<'PY' followed by the complete file and PY on its own line. "
                "Tests run automatically. No other commands. Reply in one short sentence."
            )
            path = run_path.with_suffix("." + task["name"] + ".jsonl")
            r, calls, _ = run_case(work, env, prompt, path, task["name"], guard)
            if (
                target.is_symlink()
                or not target.is_file()
                or (work / "opencode.json").read_bytes() != config
                or {p.name for p in work.iterdir()} != {".git", "opencode.json", "solution.py"}
            ):
                raise RuntimeError("Unexpected workspace change")
            source = target.read_text()
            path.with_suffix(".source.txt").write_text(source)
            for c in calls:
                if c["tool"] == "shell" and c["state"]["status"] == "completed":
                    try:
                        if replacement(c["state"]["input"]["command"]) != source:
                            r["tool_errors"] += 1
                    except (ValueError, KeyError):
                        r["tool_errors"] += 1
            changed = source != task["source"]
            passed = changed and score(source, task["tests"])
            r.update(
                changed=changed,
                correct=passed,
                success=passed and r["finished"] and not r["tool_errors"] and r["tools"] == ["read", "shell"],
            )
            results.append(r)
            print(task["name"], r["success"], r["tools"], round(r["wall"], 2), flush=True)
            guard()
