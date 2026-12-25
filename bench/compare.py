"""Offline interleaved A0/B/A1 comparison of the trial.py six-request panel.

Panel ratio CIs resample the same request indices across all runs; they
measure prompt-to-prompt variability, not independent run-to-run noise.
No model quality or energy-per-useful-task claim follows from this panel.
"""

import argparse
import json
import math
from pathlib import Path
import random
from statistics import median


N = 6


def positive(x):
    return isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def footprint(resource):
    """Peak memory signal, not a sum of overlapping unified-memory counters."""
    peaks = [resource.get(k + "_peak_bytes") or 0 for k in ("process_footprint", "process_resident")]
    for k in ("gpu_in_use", "wired", "system_used"):
        base, peak = (resource.get(k + s) for s in ("_baseline_bytes", "_peak_bytes"))
        if base is not None and peak is not None:
            peaks.append(peak - base)
    return max(peaks)


def bootstrap(rows, draws=10_000, seed=42):
    """Median(B)/median(A) and 95% paired percentile intervals."""
    rng = random.Random(seed)
    samples = [[], [], []]

    def ratios(a0, b, a1):
        return b / a0, b / a1, b / ((a0 + a1) / 2)

    for _ in range(draws):
        indices = rng.choices(range(N), k=N)
        for s, r in zip(samples, ratios(*(median(row[i] for i in indices) for row in rows))):
            s.append(r)
    estimates = ratios(*(median(row) for row in rows))
    return [
        (estimate, s[int(0.025 * draws)], s[int(0.975 * draws) - 1])
        for estimate, s in zip(estimates, map(sorted, samples))
    ]


def load_runs(ledger, ids):
    records = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
    chosen = []
    for name in ids:
        matches = [(i, r) for i, r in enumerate(records) if r["name"] == name]
        if not matches:
            matches = [(i, r) for i, r in enumerate(records) if r["name"].endswith("-" + name)]
        if len(matches) != 1:
            raise ValueError(f"{name}: expected one matching run, found {len(matches)}")
        chosen.append(matches[0])
    indices, runs = zip(*chosen)
    config_dir = ledger.parent / "configs"
    configs = []
    for r in runs:
        path = config_dir / (r["name"] + ".json")
        configs.append(json.loads(path.read_text()) if path.is_file() else {})
    adjacent = indices == tuple(range(indices[0], indices[0] + 3))
    return runs, configs, adjacent


def _issues(run, config, panel):
    r = run.get("resource", {})
    issues = []
    if config.get("shared") or run.get("diagnostic"):
        issues.append("diagnostic run")
    if config.get("mobile") is not False or r.get("power_source") != "AC":
        issues.append("mobile or unverified AC")
    if (
        not r.get("power_profile_start")
        or r.get("power_profile_changed") is not False
        or r.get("power_profile_end") != r.get("power_profile_start")
        or r.get("power_profile_start", {}).get("lowpowermode") == 1
    ):
        issues.append("power profile changed or unavailable")
    if r.get("pressure_max") != 1:
        issues.append("memory pressure or missing pressure")
    if config.get("warm_display"):
        if (
            r.get("thermal_min") != 1
            or r.get("thermal_max") != 1
            or run.get("idle", {}).get("mode") != "warm-display"
        ):
            issues.append("warm measurement did not hold a fixed fair thermal state")
    elif r.get("thermal_max") != 0:
        issues.append("thermal pressure or missing thermal state")
    if (
        r.get("swapin_delta_bytes") != 0
        or r.get("swapout_delta_bytes") != 0
        or r.get("swap_used_baseline_bytes") is None
        or r.get("swap_used_peak_bytes") != r.get("swap_used_baseline_bytes")
    ):
        issues.append("swap activity or missing swap data")
    if run.get("error") or r.get("sample_error") or r.get("power_error"):
        issues.append("run or monitor error")
    if r.get("competing_inference") is not False or r.get("coverage_ok") is not True:
        issues.append("competing inference or incomplete sample coverage")
    if (
        not positive(r.get("samples"))
        or r["samples"] < 2
        or not positive(r.get("power_samples"))
        or r["power_samples"] < 2
        or not positive(r.get("process_footprint_peak_bytes"))
        or not positive(r.get("gpu_active_ratio_mean"))
    ):
        issues.append("missing memory, GPU or power samples")
    else:
        busy = [p.get("gpu_busy") for p in panel]
        active = sum(busy) / len(busy) if busy and None not in busy else r["gpu_active_ratio_mean"]
        if active < 0.60:
            issues.append("GPU mean busy <60%")
    if run.get("warmup") != "GREEN":
        issues.append("failed or missing warmup")
    if footprint(r) >= 15e9:
        issues.append("memory signal exceeded 15 GB")
    if not run.get("idle"):
        issues.append("no recorded pre-run idle gate")
    if run.get("mode") != "panel" or config.get("mode") != "panel" or len(panel) != N:
        issues.append("not exactly six panel requests")
    if any(
        p.get("finish") not in ("stop", "length")
        or p.get("tools")
        or not p.get("text")
        and not p.get("reasoning")
        or not positive(p.get("wall"))
        or not positive(p.get("ttft"))
        or (p.get("usage", {}).get("completion_tokens") or 0) < 32
        or not positive(p.get("usage", {}).get("prompt_tokens"))
        for p in panel
    ):
        issues.append("invalid or missing wall/TTFT/usage/output sample")
    return issues


def compare(runs, configs, adjacent=True):
    panels = [r.get("requests", [])[1:] for r in runs]
    issues = [
        f"{label}: {issue}"
        for label, run, cfg, panel in zip(("A0", "B", "A1"), runs, configs, panels)
        for issue in _issues(run, cfg, panel)
    ]
    if not adjacent:
        issues.append("A0/B/A1 not adjacent in ledger order")
    if len({run.get("idle", {}).get("mode", "quiet") for run in runs}) != 1:
        issues.append("different idle envelopes")
    if not configs[0].get("command") or any(
        configs[0].get(k) != configs[2].get(k) for k in ("command", "model", "env")
    ):
        issues.append("controls do not have matching recorded launch configuration")
    if not configs[0].get("panel_sha256") or len({cfg.get("panel_sha256") for cfg in configs}) != 1:
        issues.append("different or unrecorded panel prompts")
    if any(cfg.get("request_body") != configs[0].get("request_body") for cfg in configs):
        issues.append("different request settings")
    if len({cfg.get("warmup_limit", 96) for cfg in configs}) != 1:
        issues.append("different warmup limits")
    if not positive(configs[0].get("tokens")) or len({cfg.get("tokens") for cfg in configs}) != 1:
        issues.append("token cap differs or missing")
    profiles = [r.get("resource", {}).get("power_profile_start") for r in runs]
    if not profiles[0] or not all(p == profiles[0] for p in profiles):
        issues.append("different or unverified power profiles across runs")

    prompt_counts = [[p.get("usage", {}).get("prompt_tokens") for p in panel] for panel in panels]
    matched = all(len(p) == N and all(positive(n) for n in p) for p in prompt_counts)
    matched = matched and all(p == prompt_counts[0] for p in prompt_counts)
    if not matched:
        issues.append("panel lengths or ordered prompt-token counts differ")

    output = dict(issues=issues, metrics={}, ratios={}, drift={}, exact=None)

    def values(panel, key):
        if key == "delivered_tps":
            return [
                p["usage"]["completion_tokens"] / p["wall"]
                if positive(p.get("wall")) and positive(p.get("usage", {}).get("completion_tokens"))
                else None
                for p in panel
            ]
        if key == "j/token":
            return [
                p["energy_j"] / p["usage"]["completion_tokens"]
                if positive(p.get("energy_j")) and positive(p.get("usage", {}).get("completion_tokens"))
                else None
                for p in panel
            ]
        return [p.get(key) for p in panel]

    decode = "decode_tps" if all(positive(p.get("decode_tps")) for panel in panels for p in panel) else "tps"
    for key in ("delivered_tps", "wall", decode, "ttft", "j/token"):
        rows = [values(panel, key) for panel in panels]
        medians = [median(row) if len(row) == N and all(positive(x) for x in row) else None for row in rows]
        output["metrics"][key] = medians
        if positive(medians[0]) and positive(medians[2]):
            output["drift"][key] = medians[2] / medians[0] - 1
        if matched and all(positive(m) for m in medians):
            output["ratios"][key] = bootstrap(rows)

    peaks = [footprint(run.get("resource", {})) / 1e9 for run in runs]
    output["metrics"]["footprint_GB"] = peaks
    if matched:

        def answer(p):
            return p.get("text"), p.get("reasoning"), p.get("finish"), p.get("usage", {}).get("completion_tokens")

        output["exact"] = {
            label: sum(answer(a) == answer(b) for a, b in zip(panels[i], panels[j]))
            for label, i, j in (("B/A0", 1, 0), ("B/A1", 1, 2), ("A1/A0", 2, 0))
        }
        if min(output["exact"].values()) != N:
            issues.append("ordered completion counts, text, reasoning or finishes differ")
    for key in ("delivered_tps", "wall", "ttft"):
        if abs(output["drift"].get(key, math.inf)) > 0.05:
            issues.append(f"{key} control drift >5% or unavailable")
        if key not in output["ratios"]:
            issues.append(f"missing paired {key} ratios")
        elif any((r[0] > 1.03 if key != "delivered_tps" else r[0] < 0.97) for r in output["ratios"][key][:2]):
            issues.append(f"candidate median {key} regression >3% vs control")
    output["speed_win"] = not issues and all(
        rate[1] > 1 and wall[2] < 1
        for rate, wall in zip(output["ratios"]["delivered_tps"][:2], output["ratios"]["wall"][:2])
    )
    output["energy_win"] = (
        not issues
        and abs(output["drift"].get("j/token", math.inf)) <= 0.05
        and "j/token" in output["ratios"]
        and all(r[2] < 1 for r in output["ratios"]["j/token"][:2])
    )
    # Faster generation alone is not enough to recommend a laptop setting.
    output["resource_gate"] = (
        not issues
        and peaks[1] <= 1.03 * min(peaks[0], peaks[2])
        and abs(peaks[2] / peaks[0] - 1) <= 0.05
        and abs(output["drift"].get("j/token", math.inf)) <= 0.05
        and "j/token" in output["ratios"]
        and all(r[0] <= 1.03 for r in output["ratios"]["j/token"][:2])
    )
    return output


def print_comparison(runs, result):
    for label, run in zip(("A0", "B", "A1"), runs):
        print(f"{label}: {run['name']}")

    def fmt(n):
        return "N/A" if n is None else f"{n:.4g}"

    print(f"{'metric':<16} {'A0':>10} {'B':>10} {'A1':>10}  A1/A0 drift")
    for key, vals in result["metrics"].items():
        drift = result["drift"].get(key)
        print(
            f"{key:<16} {fmt(vals[0]):>10} {fmt(vals[1]):>10} {fmt(vals[2]):>10}  "
            + ("N/A" if drift is None else f"{drift:+.1%}")
        )
    for key, ratios in result["ratios"].items():
        for label, (ratio, low, high) in zip(("B/A0", "B/A1", "B/mean(A)"), ratios):
            print(f"{key} {label}: {ratio:.3f}x [paired 95% CI {low:.3f}, {high:.3f}]")
    if result["exact"] is not None:
        print(
            "Greedy exact response equality (not model-quality score): "
            + ", ".join(f"{k}={v}/{N}" for k, v in result["exact"].items())
        )
    if result["issues"]:
        print("NON-QUALIFYING: " + "; ".join(result["issues"]))
    else:
        print("MEASUREMENT GATES PASSED")
    print("Speed: " + ("supported improvement" if result["speed_win"] else "no qualifying speed win"))
    print("Energy/token: " + ("supported reduction" if result["energy_win"] else "no qualifying reduction"))
    print("Memory and energy non-regression: " + ("passed" if result["resource_gate"] else "not established"))
    print("delivered_tps includes prefill; decode_tps is native, tps is a post-first-chunk estimate only.")
    print("Energy is request-window whole-system J/token, not energy per successful task.")
    print("Fixed panel order and prompt-token counts are checked; older ledger rows have no prompt hashes.")
    print(
        "Intervals capture matched-panel variation, not independent-run uncertainty. "
        "Model quality and full-context stability require separate qualification."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs=3, metavar="RUN")
    parser.add_argument(
        "--ledger", type=Path, default=Path(__file__).resolve().parents[1] / ".local/bench/ledger.jsonl"
    )
    args = parser.parse_args()
    try:
        runs, configs, adjacent = load_runs(args.ledger, args.ids)
        result = compare(runs, configs, adjacent)
        print_comparison(runs, result)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return int(bool(result["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
