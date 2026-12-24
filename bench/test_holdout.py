"""Validate author-written held-out fixtures using the actual isolated grader."""

import inspect
import json
from pathlib import Path
import subprocess
import sys
import unittest

from bench.holdout import TASKS


def export_items(fetch):
    seen = set()
    cursor = None
    result = []
    while cursor not in seen:
        seen.add(cursor)
        page = fetch(cursor)
        result.extend(page["items"])
        cursor = page["next"]
        if cursor is None:
            return result
    raise ValueError("repeated cursor")


def latest_customers(records):
    chosen = {}
    for record in records:
        key = record["id"]
        if key not in chosen or record["revision"] > chosen[key]["revision"]:
            chosen[key] = record
    return list(chosen.values())


def retry(operation, attempts, wait):
    for i in range(attempts):
        try:
            return operation()
        except TimeoutError:
            if i == attempts - 1:
                raise
            wait(2**i)


def missing_ranges(received, lower, upper):
    result = []
    for item in sorted({i for i in received if lower <= i < upper}):
        if lower < item:
            result.append((lower, item))
        lower = item + 1
    if lower < upper:
        result.append((lower, upper))
    return result


def reserve(stock, order):
    remaining = stock.copy()
    for sku, qty in order:
        if sku not in remaining or remaining[sku] < qty:
            return False
        remaining[sku] -= qty
    stock.update(remaining)
    return True


def patch_headers(base, patch):
    result = {}
    for name, value in list(base.items()) + list(patch.items()):
        if value is None:
            result.pop(name.lower(), None)
        else:
            result[name.lower()] = value
    return result


def daily_totals(events):
    from datetime import datetime, timezone

    totals = {}
    for stamp, amount in events:
        key = datetime.fromisoformat(stamp).astimezone(timezone.utc).strftime("%Y-%m-%d")
        totals[key] = totals.get(key, 0) + amount
    return totals


def allocate_cents(amount, weights):
    total = sum(weights)
    quotas = [divmod(amount * w, total) for w in weights]
    values = [q for q, _ in quotas]
    ranking = sorted(range(len(weights)), key=lambda i: -quotas[i][1])
    for i in ranking[: amount - sum(values)]:
        values[i] += 1
    return values


def flatten_errors(errors):
    result = []

    def walk(node, path):
        if isinstance(node, str):
            result.append((path, node))
        else:
            entries = node.items() if isinstance(node, dict) else enumerate(node)
            for key, child in entries:
                walk(child, path + (key,))

    walk(errors, ())
    return result


def allowed_requests(times, limit, window):
    from collections import deque

    accepted = deque()
    result = []
    for t in times:
        while accepted and accepted[0] <= t - window:
            accepted.popleft()
        permit = len(accepted) < limit
        result.append(permit)
        if permit:
            accepted.append(t)
    return result


REFERENCES = [
    export_items,
    latest_customers,
    retry,
    missing_ranges,
    reserve,
    patch_headers,
    daily_totals,
    allocate_cents,
    flatten_errors,
    allowed_requests,
]


def grade(source, tests):
    checker = Path(__file__).resolve().with_name("check.py")
    return subprocess.run(
        [sys.executable, "-ISB", str(checker)],
        env={},
        cwd="/",
        input=json.dumps([source, tests]),
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=6,
    ).returncode


class HoldoutTests(unittest.TestCase):
    def test_originals_fail_sandbox(self):
        self.assertEqual(len(TASKS), 10)
        self.assertEqual(len({task["name"] for task in TASKS}), 10)
        for task in TASKS:
            with self.subTest(task=task["name"]):
                self.assertEqual(grade(task["source"], task["tests"]), 1)

    def test_references_pass_sandbox(self):
        self.assertEqual(len(REFERENCES), len(TASKS))
        for task, reference in zip(TASKS, REFERENCES):
            with self.subTest(task=task["name"]):
                self.assertEqual(grade(inspect.getsource(reference), task["tests"]), 42)


if __name__ == "__main__":
    unittest.main()
