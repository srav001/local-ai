"""Native decode rates, kept separate from streamed chunks and request wall time."""

import json
import re
import statistics


def native_rates(requests, log):
    # Bracket each rate with its token count. A missing timing must never
    # shift every later measurement onto the preceding prompt.
    rates = [q.get("engine_stats", {}).get("decode_tok_s") for q in requests]
    if not all(rates):
        patterns = (
            r"Done · request \d+ .*?· output (\d+) · .*?· ([\d.]+) tok/s",
            r"Puli decode: (\d+) tokens, ([\d.]+) tok/s",
            r"(?<!prompt )eval time =[^\n]*?ms /\s+(\d+) tokens .*?([\d.]+) tokens per second",
        )
        counts = [q["usage"].get("completion_tokens") for q in requests]
        for pattern in patterns:
            matches = re.findall(pattern, log)
            if [int(n) for n, _ in matches] == counts:
                rates = [float(value) for _, value in matches]
                break
    for q, rate in zip(requests, rates):
        if rate:
            q["decode_tps"] = rate
    # Request zero is always the warmup.
    samples = [r for r in rates[1:] if r]
    return statistics.median(samples) if samples and len(samples) == len(requests) - 1 else None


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


def exact_json(reply, expected):
    try:
        actual = json.loads(reply["text"])
    except ValueError:
        return False
    return reply["finish"] == "stop" and json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
