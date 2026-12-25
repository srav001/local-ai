"""Native decode rates, kept separate from streamed chunks and request wall time."""

import json
import math
import re
import statistics


def exact_ids(reply, codes):
    """Require just the ordered record IDs, separated by commas or whitespace."""
    return reply["finish"] == "stop" and re.split(r"\s*,\s*|\s+", reply["text"].strip()) == codes


def _rate(value):
    if type(value) in (int, float) and 0 < value < math.inf:
        return value


def _matching_rate(stats, count, size, speed):
    if isinstance(stats, dict) and type(count) is int and count > 0:
        if type(stats.get(size)) is int and stats[size] == count:
            return _rate(stats.get(speed))


def native_rates(requests, log):
    counts = [q["usage"].get("completion_tokens") for q in requests]
    rates = [
        _matching_rate(q.get("engine_stats"), count, "completion_tokens", "decode_tok_s")
        or _matching_rate(q.get("timings"), count, "predicted_n", "predicted_per_second")
        for q, count in zip(requests, counts)
    ]

    # Match the entire batch, including warmup. Never shift a later timing
    # onto an earlier request or replace a rate from the response itself.
    if not all(rates) and all(type(n) is int and n > 0 for n in counts):
        patterns = (
            r"Done · request \d+ .*?· output (\d+) · .*?· (\S+) tok/s",
            r"Puli decode: (\d+) tokens, (\S+) tok/s",
            r"(?<!prompt )eval time =[^\n]*?ms /\s+(\d+) tokens .*?,\s*(\S+) tokens per second",
        )
        for pattern in patterns:
            matches = re.findall(pattern, log)
            if [int(n) for n, _ in matches] == counts:
                for i, (_, value) in enumerate(matches):
                    if not rates[i] and re.fullmatch(r"\d+(?:\.\d+)?", value):
                        rates[i] = _rate(float(value))
                break
    for q, rate in zip(requests, rates):
        if rate:
            q["decode_tps"] = rate
        else:
            q.pop("decode_tps", None)
    # Request zero is always the warmup.
    return statistics.median(rates[1:]) if len(rates) > 1 and all(rates[1:]) else None


def summarize_rates(result, log):
    """Keep timings on individual requests, but don't rank incomplete or mixed batches."""
    panel = result["requests"][1:]
    native = native_rates(result["requests"], log)
    complete = (
        result["mode"] in ("panel", "structured")
        and not result.get("error")
        and result.get("warmup") == "GREEN"
        and len(panel) == 6
        and all(
            r["finish"] in ("length", "stop")
            and not r["tools"]
            and r.get("found", True)
            and (r["usage"].get("completion_tokens") or 0) >= 32
            for r in panel
        )
    )
    result["median_decode_tps"] = native if complete else None
    result["min_decode_tps"] = min(r["decode_tps"] for r in panel) if complete and native else None
    result["median_tps"] = (
        statistics.median(r["tps"] for r in panel) if complete and all(r["tps"] for r in panel) else None
    )


def structured_cases():
    """Predictable output, comparable by format but not by prompt to vendor figures."""
    for key, value in (
        ("status", "ready"), ("city", "London"), ("color", "green"),
        ("language", "Python"), ("state", "open"), ("type", "file"),
    ):
        yield (
            "Return only a JSON array of 12 objects. For each integer from 1 to 12 in ascending order, "
            f'include an object with exactly two keys: "id" set to that integer and "{key}" set to "{value}". '
            "No Markdown, no code fences and no extra text.",
            [{"id": i, key: value} for i in range(1, 13)],
        )


def answer_cases():
    """Short, objectively gradable replies. No code or responses are executed."""
    for question, value in (
        ("What does Python print? print('marble'[1:5:2])", "ab"),
        ("How many distinct elements are in [4, 4, 7, 9, 4, 7]?", "3"),
        ("What is the median of 19, 4, 20, 6, 10?", "10"),
        ("Which job ran last? build 08:02, check 08:11, pack 07:55. Give the job name.", "check"),
        ("What value is logged by JavaScript? console.log([2,7,9].map(x=>x*2)[1])", "14"),
        ('Extract the ID of the active record: [{"id":"K4","active":false},{"id":"M9","active":true}].', "M9"),
    ):
        yield question + " Reply with just the value, no quotes, formatting or explanation.", value


def exact_answer(reply, expected):
    return reply["finish"] == "stop" and not reply["tools"] and reply["text"].strip() == expected


def exact_json(reply, expected):
    def unique_object(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return obj

    if reply["finish"] != "stop" or reply["tools"]:
        return False
    try:
        actual = json.loads(reply["text"], object_pairs_hook=unique_object)
    except ValueError:
        return False
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
