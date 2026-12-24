"""Validate benchmark fixtures against independent reference implementations."""

import csv
import io
import math
import posixpath
import unittest
from itertools import groupby
from urllib.parse import parse_qs

from bench.tasks import TASKS


def page_count(items, size):
    return (items + size - 1) // size


def overlaps(a, b):
    return max(a[0], b[0]) < min(a[1], b[1])


def unique_contacts(contacts):
    return list(dict.fromkeys(contacts))


def sort_incidents(incidents):
    return sorted(incidents, key=lambda incident: (-incident[0], incident[1]))


def tax_cents(subtotal, percent):
    return (subtotal * percent + 50) // 100


def matching_tags(tags, query):
    return [tag for tag in tags if tag.casefold() == query.casefold()]


def ledger_snapshots(transactions):
    result = []
    last = {}
    for account, delta in transactions:
        last = {**last, account: last.get(account, 0) + delta}
        result.append(last)
    return result


def batches(records, size):
    return [records[start : start + size] for start in range(0, len(records), size)]


def extension(path):
    return posixpath.splitext(path)[1]


def setting(config, key, fallback):
    return config[key] if key in config else fallback


def rolling_average(samples, window):
    slices = [samples[max(0, end - window) : end] for end in range(1, len(samples) + 1)]
    return [sum(values) / len(values) for values in slices]


def merge_windows(windows):
    result = []
    for start, end in sorted(windows):
        if not result or result[-1][1] < start:
            result.append((start, end))
        elif result[-1][1] < end:
            result[-1] = (result[-1][0], end)
    return result


def csv_fields(row):
    return next(csv.reader(io.StringIO(row)))


def longest_run(days):
    groups = groupby(enumerate(sorted(set(days))), key=lambda item: item[1] - item[0])
    return max((sum(1 for _ in group) for _, group in groups), default=0)


def schedule(dependencies):
    ordered = []

    def visit(task):
        if task not in ordered:
            for prerequisite in dependencies.get(task, []):
                visit(prerequisite)
            ordered.append(task)

    for task in dependencies:
        visit(task)
    return ordered


def cache_get(cache, key):
    if key in cache:
        value = cache.pop(key)
        cache[key] = value
        return value
    return None


def balanced(text):
    brackets = "".join(c for c in text if c in "()[]{}")
    while True:
        reduced = brackets.replace("()", "").replace("[]", "").replace("{}", "")
        if reduced == brackets:
            return not reduced
        brackets = reduced


def query_params(query):
    return parse_qs(query, keep_blank_values=True)


def percentile(values, p):
    ordered = sorted(values)
    index = (len(values) - 1) * p
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def merge_settings(base, override):
    result = {}
    for key in base.keys() | override.keys():
        if key not in override:
            result[key] = base[key]
        elif isinstance(base.get(key), dict) and isinstance(override[key], dict):
            result[key] = merge_settings(base[key], override[key])
        else:
            result[key] = override[key]
    return result


REFERENCE = [
    page_count,
    overlaps,
    unique_contacts,
    sort_incidents,
    tax_cents,
    matching_tags,
    ledger_snapshots,
    batches,
    extension,
    setting,
    rolling_average,
    merge_windows,
    csv_fields,
    longest_run,
    schedule,
    cache_get,
    balanced,
    query_params,
    percentile,
    merge_settings,
]


class FixtureTests(unittest.TestCase):
    def test_each_original_fails(self):
        self.assertEqual(len(TASKS), 20)
        self.assertEqual(len({task["name"] for task in TASKS}), len(TASKS))
        for task in TASKS:
            with self.subTest(task=task["name"]):
                script = compile(task["source"] + task["tests"], task["name"], "exec")
                with self.assertRaises((AssertionError, IndexError)):
                    exec(script, {})

    def test_independent_references_pass(self):
        self.assertEqual(len(TASKS), len(REFERENCE))
        from collections import OrderedDict

        for task, reference in zip(TASKS, REFERENCE):
            with self.subTest(task=task["name"]):
                exec(task["tests"], {reference.__name__: reference, "OrderedDict": OrderedDict})


if __name__ == "__main__":
    unittest.main()
