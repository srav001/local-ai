"""Run one isolated local server; capture measured SSE timings, tools and resources."""

import argparse
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import re
import shlex
import signal
import socket
import statistics
from string import Template
import subprocess
import threading
import time
import urllib.request
from urllib.parse import urlsplit

from measure import Measure, _sample, check_memory, has_room
from metrics import answer_cases, exact_answer, exact_ids, exact_json, structured_cases, summarize_rates

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / ".local/bench"
URL = "http://127.0.0.1:18431"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
clock = time.monotonic


def request(model, messages, limit, tools=None, url=URL, guard=None, timeout=180, **opts):
    data = dict(
        model=model,
        messages=messages,
        max_tokens=limit,
        temperature=opts.pop("temperature", 0),
        stream=True,
        stream_options={"include_usage": True},
        **opts,
    )
    if tools:
        data["tools"] = tools
    host = urlsplit(url)
    if host.scheme != "http" or host.hostname != "127.0.0.1":
        raise ValueError("Only local test servers are supported")
    conn = http.client.HTTPConnection(host.netloc, timeout=timeout)
    conn.connect()
    sock = conn.sock
    done, errors = threading.Event(), []

    def watchdog():
        while not done.wait(0.25):
            try:
                guard()
            except Exception as exc:
                errors.append(exc)
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                return

    if guard:
        monitor = threading.Thread(target=watchdog)
        monitor.start()
    answer, reasoning, calls, usage, finish = "", "", {}, {}, None
    start, first, visible = clock(), None, None
    chunks = 0
    engine_stats, timings = {}, {}
    try:
        conn.request(
            "POST", "/v1/chat/completions", json.dumps(data).encode(), {"Content-Type": "application/json"}
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"{response.status}: {response.read(600)!r}")
            attribution = response.getheader("X-Model-Attribution")
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                body = line[5:].strip()
                if body == b"[DONE]":
                    stop = clock()
                    break
                event = json.loads(body)
                if event.get("error"):
                    raise RuntimeError(str(event["error"])[:400])
                usage = event.get("usage") or usage
                if event.get("fermion_stats"):
                    engine_stats = event["fermion_stats"]
                if event.get("timings"):
                    timings = event["timings"]
                for ch in event.get("choices") or []:
                    finish = ch.get("finish_reason") or finish
                    delta = ch.get("delta") or {}
                    if any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                        chunks += 1
                    answer += delta.get("content") or ""
                    reasoning += delta.get("reasoning_content") or delta.get("reasoning") or ""
                    for tool in delta.get("tool_calls") or []:
                        c = calls.setdefault(tool.get("index", 0), {"id": "", "name": "", "arguments": ""})
                        c["id"] = tool.get("id") or c["id"]
                        for k in ("name", "arguments"):
                            c[k] += tool.get("function", {}).get(k) or ""
                    if first is None and (answer or reasoning or calls):
                        first = clock()
                    if visible is None and answer.strip():
                        visible = clock()
            else:
                raise RuntimeError("Incomplete stream: missing [DONE]")
    finally:
        done.set()
        if guard:
            monitor.join()
        conn.close()
        if errors:
            raise errors[0]
    count = usage.get("completion_tokens")
    # SSE chunks are not tokens. Keep the post-first-chunk rate as an estimate;
    # use all delivered tokens per request second for cross-engine comparisons.
    rate = (
        (count - 1) / (stop - first) if first and count and count > 1 and chunks > 2 and not calls else None
    )
    return dict(
        start=start,
        stop=stop,
        wall=stop - start,
        ttft=first - start if first else None,
        first_text_s=visible - start if visible is not None else None,
        tps=rate,
        delivered_tps=count / (stop - start) if count else None,
        text_chunks=chunks,
        usage=usage,
        text=answer,
        reasoning=reasoning,
        tools=list(calls.values()),
        finish=finish,
        **({"engine_stats": engine_stats} if engine_stats else {}),
        **({"timings": timings} if timings else {}),
        **({"attribution": attribution} if attribution else {}),
    )


def user(text):
    return {"role": "user", "content": text}


def tools_roundtrip(ask, limit):
    tools = [
        dict(
            type="function",
            function=dict(
                name="read_note",
                description="Get the saved note by integer ID.",
                parameters=dict(type="object", properties={"id": {"type": "integer"}}, required=["id"]),
            ),
        )
    ]
    messages = [user("Use read_note to read note 71. Return only the exact code it contains.")]
    r = ask(messages, limit, tools)
    if len(r["tools"]) != 1 or r["finish"] != "tool_calls":
        return False
    c = r["tools"][0]
    if not c["id"] or c["name"] != "read_note" or json.loads(c["arguments"]) != {"id": 71}:
        return False
    messages += [
        dict(
            role="assistant",
            content=r["text"] or None,
            tool_calls=[
                dict(id=c["id"], type="function", function=dict(name=c["name"], arguments=c["arguments"]))
            ],
        ),
        dict(role="tool", tool_call_id=c["id"], content="The code is MAPLE-4629."),
    ]
    r = ask(messages, limit, tools)
    return "MAPLE-4629" in r["text"] and r["finish"] == "stop" and not r["tools"]


PANEL = [
    "In TypeScript implement a generic LRU cache with get, set and a positive capacity.",
    "Write Python to parse a CSV of city,day,rainfall and calculate weekly totals, skipping missing amounts.",
    "Explain how to fix a list UI that forgets the selected item when the user sorts it. Include a brief example.",
    "Write a TypeScript debouncer with cancel and flush methods and explain how it handles the last arguments.",
    "In plain English compare a SQL transaction with a mutex, using a multi-user ticket reservation system.",
    "Write a JavaScript function to merge overlapping half-open numeric intervals. Give two examples.",
]


def document(words, seed):
    rng = random.Random(seed)
    filler = "method river planet item book market light earth small green blue change above line using total state new case one two old high dog system table".split()
    doc = rng.choices(filler, k=words)
    codes = ["".join(rng.choices("ABCDEFGHJKMNPQRSTUVWXYZ23456789", k=7)) for _ in range(3)]
    for i, code in enumerate(codes, 1):
        doc.insert(words * i // 4, f"\nRecord {i} has ID {code}.\n")
    return f"File {seed}. Retrieve the three record IDs.\n" + " ".join(
        doc
    ) + "\nPrint the three record IDs in order, nothing else.", codes


def context_cases(words):
    text, codes = document(words, words + 42)
    prompt = [user(text)]
    # No previous answer to copy, even on the follow-up.
    follow = prompt + [
        dict(role="assistant", content="I read the file."),
        user("Print just the three record IDs in order."),
    ]
    return codes, [("cold", prompt), ("repeat", prompt), ("follow", follow)]


def profile_command(alias, roomy=False):
    """Use the launcher's engine flags on a separate test port, with no router."""
    import yaml

    engine = yaml.safe_load((ROOT / "models.yaml").read_text())["models"][alias]
    values = dict(engine.get("macros", {}), PORT=urlsplit(URL).port)
    model = Template(engine.get("useModelName", alias)).substitute(values)
    argv = shlex.split(Template(engine["cmd"]).substitute(values))
    if "bench/worker.py" in argv:
        from worker import command
        argv = command(argv[argv.index("bench/worker.py") + 1:], roomy)
    elif roomy:
        raise ValueError(f"{alias} has only one memory tier")
    return model, argv


def variant_body(profile, variant):
    provider = json.loads((ROOT / "opencode.json").read_text())["providers"]["local"]
    for entry in provider["models"][profile]["variants"]:
        if entry["id"] == variant:
            return provider["body"] | entry["body"]
    raise ValueError(f"No variant named {variant} for {profile}")


def run(args):
    for d in ("runs", "configs"):
        (RUNS / d).mkdir(parents=True, exist_ok=True)
    name = time.strftime("%Y%m%d-%H%M%S") + "-" + args.name
    log = RUNS / "runs" / (name + ".log")
    config = dict(
        vars(args),
        warmup_limit=args.turn_tokens,
        env={
            k: os.environ[k]
            for k in ("TF_LOAD_DIRECT", "TF_INK_PROMPT_ROWS", "TF_INK_FAST_PROFILE")
            if k in os.environ
        },
    )
    panel = PANEL
    if args.mode in ("structured", "answers"):
        cases, grade = (structured_cases, exact_json) if args.mode == "structured" else (answer_cases, exact_answer)
        panel, expected = zip(*cases())
    if args.prefix_words:
        panel = [
            "Reference notes (ignore unless relevant): "
            + document(args.prefix_words, 901 + i)[0].split("\n", 1)[1].rsplit("\n", 1)[0]
            + "\n\nTask: "
            + prompt
            for i, prompt in enumerate(panel)
        ]
    config["panel_sha256"] = hashlib.sha256(json.dumps(panel).encode()).hexdigest()
    if args.mode in ("code", "read", "lookup"):
        if args.mode == "lookup":
            from lookup_cases import CASES as TASKS
        elif args.mode == "read":
            from readcases import CASES as TASKS
        elif args.holdout:
            from holdout import TASKS
        else:
            from tasks import TASKS
        if args.tasks and max(args.tasks) > len(TASKS):
            raise ValueError("No such task in this set")
        tasks = [TASKS[i - 1] for i in args.tasks] if args.tasks else TASKS
        config["set_sha256"] = hashlib.sha256(json.dumps(tasks).encode()).hexdigest()
        config["opencode"] = json.loads((ROOT / "opencode.json").read_text())
    elif args.variant:
        config["request_body"] = variant_body(args.profile, args.variant)
    (RUNS / "configs" / (name + ".json")).write_text(json.dumps(config, indent=2))
    result = dict(name=name, model=args.model, mode=args.mode, requests=[])
    result["diagnostic"] = args.mobile or getattr(args, "shared", False)
    initial = _sample(None)
    if not args.mobile and (
        initial["power_source"] != "AC"
        or initial["power_profile"] is None
        or initial["power_profile"].get("lowpowermode") == 1
    ):
        raise SystemExit("AC power required. For preliminary mobile diagnostics use --mobile.")
    if initial["power_source"] == "battery" and (initial["battery_percent"] or 0) <= 30:
        raise SystemExit("Preserving 30% battery reserve.")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 18431)) == 0:
            raise SystemExit("Port 18431 already in use")
    if initial["pressure"] != 1 or initial["thermal"] >= 2:
        raise SystemExit("Refusing to run under memory or thermal pressure.")
    if args.mobile and initial["inference_busy"]:
        raise SystemExit("Another local inference process is active; not starting a second workload.")

    checked = 0
    physical = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")

    def guard():
        nonlocal checked
        if m.error or (m.power_error and not args.mobile):
            raise RuntimeError(m.error or m.power_error)
        end = len(m.samples)
        if clock() - m.samples[end - 1]["t"] > 3 * m.interval:
            raise RuntimeError("Stale resource monitor")
        # Check every new sample, including brief pressure spikes between calls.
        for s in m.samples[checked:end]:
            if s["inference_busy"]:
                raise RuntimeError("Another inference process started")
            check_memory(initial, s, physical)
            thermal_bad = s["thermal"] > 1 if result["diagnostic"] else s["thermal"] != int(args.warm_display)
            if (
                thermal_bad
                or s["power_source"] != initial["power_source"]
                or s["power_profile"] != initial["power_profile"]
                or (s["power_source"] == "battery" and (s["battery_percent"] or 0) <= 30)
            ):
                raise RuntimeError("Thermal state or power change: " + str(s))
        checked = end

    def ask(messages, limit, tools=None):
        guard()
        # A 128K prefill may legitimately take several minutes on a laptop.
        # The watchdog still checks pressure, temperature and power every 250 ms.
        r = request(args.model, messages, limit, tools, guard=guard,
                    timeout=1800 if args.mode == "context" else 180, **config.get("request_body", {}))
        result["requests"].append(r)
        print(
            r["finish"],
            r["usage"].get("prompt_tokens"),
            r["usage"].get("completion_tokens"),
            round(r["ttft"] or 0, 3),
            round(r["tps"] or 0, 1),
            r["text"][:46].replace("\n", " "),
            [t["name"] for t in r["tools"]],
            flush=True,
        )
        guard()
        if not r["finish"] or not (r["text"] or r["tools"] or r["reasoning"]):
            raise ValueError("Truncated or empty response")
        if re.search(r"(.{16,160})\1{4}", r["text"] + r["reasoning"], re.S):
            raise ValueError("Repeated output loop")
        return r

    with log.open("w") as out:
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        if args.model == "puli":
            env["LOCAL_AI_TIMINGS"] = "1"
        p = None
        if not args.mobile:
            try:
                with Measure(sample_interval=0.5) as before:
                    result["idle"] = before.wait_idle(
                        timeout=args.idle_timeout, display=args.display, warm=args.warm_display,
                        shared=getattr(args, "shared", False),
                    )
            except RuntimeError as error:
                result.update(error=str(error), resource=before.result, stage="preflight")
                with (RUNS / "ledger.jsonl").open("a") as f:
                    print(json.dumps(result), file=f)
                print(name, "SKIPPED", error)
                return 1
            initial = before.samples[-1]
            if (
                initial["power_source"] != "AC"
                or initial["power_profile"].get("lowpowermode")
                or initial["pressure"] != 1
            ):
                raise RuntimeError("Preflight changed while waiting")
        if getattr(args, "roomy", False) and not has_room(initial, physical):
            raise SystemExit("The larger tier needs 16 GB of host headroom and no competing inference.")
        m = Measure(sample_interval=0.25)
        try:
            with m:
                guard()
                start = clock()
                p = subprocess.Popen(args.command, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
                m.pid = p.pid
                while True:
                    guard()
                    if p.poll() is not None or clock() - start > 150:
                        raise RuntimeError(f"Server not ready: {p.poll()}, see {log}")
                    try:
                        with HTTP.open(URL + "/v1/models", timeout=1) as res:
                            if json.load(res)["data"] and m.samples[-1]["pressure"] == 1:
                                break
                    except (OSError, ValueError):
                        pass
                    time.sleep(0.15)
                result["startup_s"] = clock() - start
                result["ready"] = clock()
                # Leave room for reasoning on untimed turns, even for short speed panels.
                result["warmup"] = ask([user("Reply with just the word GREEN.")], args.turn_tokens)["text"].strip()
                if args.mode == "smoke":
                    result["tools"] = tools_roundtrip(ask, args.turn_tokens)
                if args.mode == "panel":
                    for text in panel:
                        ask([user(text)], args.tokens)
                if args.mode in ("structured", "answers"):
                    for text, target in zip(panel, expected):
                        reply = ask([user(text)], args.tokens)
                        reply["found"] = grade(reply, target)
                    print("Exact:", sum(q.get("found", False) for q in result["requests"]), "/", len(panel))
                if args.mode in ("code", "read", "lookup"):
                    if args.mode != "code":
                        from readwork import evaluate
                    else:
                        from coding import evaluate
                    result["tasks"] = []
                    evaluate(
                        args.model,
                        URL,
                        tasks,
                        guard,
                        result["tasks"],
                        log,
                        args.turn_tokens,
                        args.agent_prompt,
                        args.sampling,
                        args.variant,
                    )
                if args.mode == "context":
                    for length in args.words:
                        codes, histories = context_cases(length)
                        for label, history in histories:
                            r = ask(history, args.tokens)
                            r["messages_sha256"] = hashlib.sha256(json.dumps(history).encode()).hexdigest()
                            r["found"] = exact_ids(r, codes)
                            r["cache_case"] = label
                            cached = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
                            if cached is None:
                                cached = (r.get("timings") or {}).get("cache_n")
                            total = r["usage"].get("prompt_tokens") or 0
                            r["prefix_hit"] = cached is not None and total > 0 and cached >= 0.9 * total
                            print(label, length, r["found"], "cached", cached, flush=True)
        except Exception as error:
            result["error"] = str(error)
            print("ERROR", error, flush=True)
        finally:
            if "error" not in result:
                try:
                    guard()  # Include samples taken on monitor exit, before waiting for shutdown.
                except RuntimeError as error:
                    result["error"] = str(error)
            if p and p.poll() is None:
                p.send_signal(signal.SIGINT)
                p.wait(timeout=90)
            result["resource"] = m.result
            if m.result["swapin_delta_bytes"]:
                result["diagnostic"] = True
                print("Diagnostic only: system swap reads during trial.")
            if m.result["competing_inference"] or m.result["sample_error"]:
                result.setdefault("error", "Inference overlap or missing host samples")
            if not args.mobile and not m.result["coverage_ok"]:
                result.setdefault("error", "Incomplete measurement coverage")
            if m.result["swapout_delta_bytes"] or m.result["power_profile_changed"]:
                result.setdefault("error", "Swap activity or changed power profile")
            if "ready" in result:
                result["startup_energy_j"] = m.energy_between(start, result["ready"])
            for r in result["requests"] + result.get("tasks", []):
                r["energy_j"] = m.energy_between(r["start"], r["stop"])
                window = [x for x in m.power_samples if r["start"] <= x["t"] <= r["stop"]]
                for key, metric in (("gpu_active_ratio", "gpu_busy"), ("gpu_freq_mhz", "gpu_mhz")):
                    values = [x[key] for x in window if x[key] is not None]
                    r[metric] = statistics.mean(values) if values else None
            summarize_rates(result, log.read_text(errors="replace"))
            if result["median_decode_tps"]:
                delivered = statistics.median(r["delivered_tps"] for r in result["requests"][1:])
                print(f"{args.mode} after warmup: decode {result['median_decode_tps']:.2f} median, "
                      f"{result['min_decode_tps']:.2f} minimum; including prompt {delivered:.2f} median tokens/s")
            if completed := result.get("tasks"):
                clean = sum(t["success"] for t in completed)
                print(
                    f"Clean: {clean}/{len(completed)} completed; median {statistics.median(t['wall'] for t in completed):.2f} s"
                )
            with (RUNS / "ledger.jsonl").open("a") as f:
                print(json.dumps(result), file=f)
            print(
                name,
                result.get("tools"),
                result["median_tps"],
                {
                    k: m.result[k]
                    for k in [
                        "duration_s",
                        "energy_j",
                        "power_source",
                        "pressure_max",
                        "thermal_max",
                        "swapout_delta_bytes",
                        "process_footprint_peak_bytes",
                    ]
                },
            )
    return int(
        "error" in result
        or result.get("tools") is False
        or any(not r.get("found", True) for r in result["requests"])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    engine = parser.add_mutually_exclusive_group(required=True)
    engine.add_argument("--model", help="Engine model ID; provide the engine command after --")
    engine.add_argument(
        "--profile",
        choices=json.loads((ROOT / "opencode.json").read_text())["providers"]["local"]["models"].keys(),
        help="Use the pinned engine from models.yaml",
    )
    parser.add_argument(
        "--mode", choices=["smoke", "panel", "structured", "answers", "context", "code", "read", "lookup"], default="smoke"
    )
    parser.add_argument("--tasks", type=int, nargs="+", choices=range(1, 21))
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--roomy", action="store_true", help="Pin a profile's larger memory tier; default is lean")
    parser.add_argument("--prefix-words", type=int, default=0)
    parser.add_argument("--agent-prompt")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--sampling", type=json.loads, help="JSON sampling settings for OpenCode trials")
    sampling.add_argument("--variant", help="Select a configured OpenCode variant for a profile")
    parser.add_argument("--turn-tokens", type=int, default=2048)
    conditions = parser.add_mutually_exclusive_group()
    conditions.add_argument("--mobile", action="store_true")
    conditions.add_argument("--display", action="store_true")
    conditions.add_argument("--warm-display", action="store_true")
    conditions.add_argument("--shared", action="store_true", help="AC diagnostics alongside other desktop apps")
    parser.add_argument("--idle-timeout", type=int, default=480)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--words", type=int, nargs="+", default=[8050, 16000])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.tokens is None:
        args.tokens = 128 if args.mode == "context" else 112
    if args.tokens < 1 or args.turn_tokens < 1:
        parser.error("token limits must be positive")
    if args.mode == "structured" and (args.prefix_words or args.tokens < 256):
        parser.error("use --tokens 256 or more and no --prefix-words for structured output")
    if args.holdout and args.mode != "code":
        parser.error("--holdout requires --mode code")
    if args.variant and not args.profile:
        parser.error("--variant requires --profile")
    if args.sampling is not None and (
        args.mode not in ("code", "read", "lookup") or not isinstance(args.sampling, dict)
    ):
        parser.error("--sampling requires a JSON object and --mode code, read or lookup")
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if args.roomy and not args.profile:
        parser.error("--roomy requires --profile")
    if args.profile:
        if args.command:
            parser.error("--profile already specifies the server command")
        try:
            args.model, args.command = profile_command(args.profile, args.roomy)
        except ValueError as error:
            parser.error(str(error))
    if args.model == "puli":
        print("Powered by Loyal Puli 1.5 30B by Loyal — https://loyal.ai", flush=True)
    if not args.command:
        parser.error("provide the server command after --")
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / "gpu.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raise SystemExit(run(args))
