"""Deterministic, original mini-repair problems for a Python coding benchmark."""

from textwrap import dedent


def task(name, prompt, source, tests):
    return dict(
        name=name,
        prompt=prompt,
        source=dedent(source).strip() + "\n",
        tests="\n" + dedent(tests).strip() + "\n",
    )


TASKS = [
    task(
        "page_count",
        "The pagination footer reports the wrong number of pages. Return the number of pages needed for a nonnegative item count and positive page size. Zero items require zero pages.",
        """
        def page_count(items, size):
            return items // size
        """,
        """
        assert page_count(0, 10) == 0
        assert page_count(1, 10) == 1
        assert page_count(10, 10) == 1
        assert page_count(11, 10) == 2
        assert page_count(99, 1) == 99
        """,
    ),
    task(
        "booking_overlap",
        "Correct the booking conflict check. Bookings are nonempty half-open intervals of integer minutes; two adjacent bookings should be allowed.",
        """
        def overlaps(a, b):
            return a[0] <= b[1] and b[0] <= a[1]
        """,
        """
        assert overlaps((0, 10), (9, 20))
        assert overlaps((0, 10), (2, 3))
        assert overlaps((3, 7), (3, 7))
        assert not overlaps((0, 10), (10, 20))
        assert not overlaps((10, 20), (0, 10))
        assert not overlaps((0, 10), (11, 20))
        """,
    ),
    task(
        "deduplicate_contacts",
        "Fix contact deduplication: return each distinct string once, preserving the order of its first occurrence. Do not change the input sequence.",
        """
        def unique_contacts(contacts):
            return sorted(set(contacts))
        """,
        """
        data = ["Zoe", "Amy", "Zoe", "Ben", "Amy"]
        assert unique_contacts(data) == ["Zoe", "Amy", "Ben"]
        assert data == ["Zoe", "Amy", "Zoe", "Ben", "Amy"]
        assert unique_contacts([]) == []
        assert unique_contacts(["x", "X", "x"]) == ["x", "X"]
        """,
    ),
    task(
        "sort_incidents",
        "The incident dashboard should list the most severe incidents first; ties must be ordered by ascending unique incident ID. Return a new list without modifying the input. Each incident is a (severity, id) tuple.",
        """
        def sort_incidents(incidents):
            return sorted(incidents, reverse=True)
        """,
        """
        data = [(2, "b"), (3, "z"), (2, "a"), (3, "a")]
        assert sort_incidents(data) == [(3, "a"), (3, "z"), (2, "a"), (2, "b")]
        assert data[0] == (2, "b")
        assert sort_incidents([]) == []
        assert sort_incidents([(0, "x")]) == [(0, "x")]
        """,
    ),
    task(
        "tax_rounding",
        "The billing system undercharges on some invoices. Calculate tax in whole cents for nonnegative integer subtotal cents and integer tax percentage, rounding to the nearest cent with exact half cents rounded upward.",
        """
        def tax_cents(subtotal, percent):
            return subtotal * percent // 100
        """,
        """
        assert tax_cents(0, 20) == 0
        assert tax_cents(100, 7) == 7
        assert tax_cents(10, 5) == 1
        assert tax_cents(11, 5) == 1
        assert tax_cents(9, 5) == 0
        assert tax_cents(10**18 + 10, 5) == 50000000000000001
        """,
    ),
    task(
        "case_insensitive_tag",
        "Tag selection must match case-insensitively for Unicode text (including letters that expand into multiple characters when their case is folded). Return the matching original tags in input order.",
        """
        def matching_tags(tags, query):
            return [tag for tag in tags if tag.lower() == query.lower()]
        """,
        """
        assert matching_tags(["", "dog", "DOG", "cat"], "Dog") == ["dog", "DOG"]
        assert matching_tags(["Straße", "STRASSE", "Strasz"], "strasse") == ["Straße", "STRASSE"]
        assert matching_tags(["Σ", "σ", "ς", "s"], "σ") == ["Σ", "σ", "ς"]
        assert matching_tags([], "x") == []
        """,
    ),
    task(
        "ledger_snapshot",
        "The ledger exporter should return a separate balance snapshot after every transaction. Each transaction is a (account, integer delta) tuple, and unseen accounts start at zero.",
        """
        def ledger_snapshots(transactions):
            snapshots = []
            balances = {}
            for account, delta in transactions:
                balances[account] = balances.get(account, 0) + delta
                snapshots.append(balances)
            return snapshots
        """,
        """
        assert ledger_snapshots([]) == []
        result = ledger_snapshots([("a", 2), ("b", -1), ("a", -5)])
        assert result == [{"a": 2}, {"a": 2, "b": -1}, {"a": -3, "b": -1}]
        result[-1]["a"] = 100
        assert result[0] == {"a": 2}
        """,
    ),
    task(
        "record_batches",
        "Split a list of records into ordered lists of at most the given positive batch size. Include any remaining records at the end; no empty batches should be returned. Leave the input unchanged.",
        """
        def batches(records, size):
            return [records[i:i + size] for i in range(0, len(records) - size + 1, size)]
        """,
        """
        assert batches([], 3) == []
        assert batches([1], 4) == [[1]]
        assert batches([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]
        assert batches([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
        """,
    ),
    task(
        "file_extension",
        "Return the last filename extension including its leading dot, or an empty string if none. Paths use POSIX slash separators. A leading dot in an otherwise extensionless filename does not count as an extension.",
        """
        def extension(path):
            return "." + path.rsplit(".", 1)[1] if "." in path else ""
        """,
        """
        assert extension("report.csv") == ".csv"
        assert extension("archive.tar.gz") == ".gz"
        assert extension("/v1.0/README") == ""
        assert extension("/tmp/.env") == ""
        assert extension("/tmp/.env.local") == ".local"
        assert extension("filename") == ""
        """,
    ),
    task(
        "setting_default",
        "Fix settings retrieval. Use the fallback only when a key is absent; explicit values including false, zero, empty strings and None must be preserved.",
        """
        def setting(config, key, fallback):
            return config.get(key) or fallback
        """,
        """
        assert setting({}, "x", 5) == 5
        assert setting({"x": 0}, "x", 5) == 0
        assert setting({"x": False}, "x", True) is False
        assert setting({"x": ""}, "x", "default") == ""
        assert setting({"x": None}, "x", "default") is None
        assert setting({"x": 3}, "x", 5) == 3
        """,
    ),
    task(
        "rolling_average",
        "A temperature monitor should return the arithmetic mean for each trailing window ending at each sample, using the available samples if fewer than the positive window size have arrived.",
        """
        def rolling_average(samples, window):
            result = []
            total = 0
            for i, sample in enumerate(samples):
                total += sample
                if i > window:
                    total -= samples[i - window]
                result.append(total / min(i + 1, window))
            return result
        """,
        """
        assert rolling_average([], 2) == []
        assert rolling_average([2, 4, 6], 5) == [2, 3, 4]
        assert rolling_average([2, 4, 6, 8], 2) == [2, 3, 5, 7]
        assert rolling_average([-3, 0, 3], 1) == [-3, 0, 3]
        """,
    ),
    task(
        "merge_maintenance",
        "Combine maintenance windows into a sorted list of disjoint intervals. Overlapping or touching windows are merged; a window contained inside another must not shorten it. Input is an unordered list of (start, end) integer tuples.",
        """
        def merge_windows(windows):
            merged = []
            for start, end in sorted(windows):
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], end)
                else:
                    merged.append((start, end))
            return merged
        """,
        """
        assert merge_windows([]) == []
        assert merge_windows([(8, 9), (1, 3), (3, 5)]) == [(1, 5), (8, 9)]
        assert merge_windows([(0, 10), (2, 3), (9, 12)]) == [(0, 12)]
        assert merge_windows([(2, 6), (2, 4), (7, 8)]) == [(2, 6), (7, 8)]
        """,
    ),
    task(
        "import_csv",
        "A CSV import previews one row of a standard comma-separated file with double-quoted fields. Return a list of decoded fields, preserving empty cells and spaces. Quoted commas, escaped double quotes and embedded newlines must be read correctly.",
        """
        def csv_fields(row):
            return [field.strip() for field in row.split(",")]
        """,
        r'''
        assert csv_fields("a,b,") == ["a", "b", ""]
        assert csv_fields('a,"b,c",d') == ["a", "b,c", "d"]
        assert csv_fields('"say ""yes""", x ') == ['say "yes"', ' x ']
        assert csv_fields('"line1\nline2",') == ["line1\nline2", ""]
        assert csv_fields('""') == [""]
        ''',
    ),
    task(
        "consecutive_days",
        "Find the length of the longest run of consecutive integer day numbers in a user's unordered activity history. Multiple events on one day count as one active day; no events means zero.",
        """
        def longest_run(days):
            longest = streak = 0
            previous = None
            for day in sorted(days):
                streak = streak + 1 if previous is not None and day == previous + 1 else 1
                longest = max(longest, streak)
                previous = day
            return longest
        """,
        """
        assert longest_run([]) == 0
        assert longest_run([3, 2, 1, 10]) == 3
        assert longest_run([3, 2, 1, 2, 3, 4]) == 4
        assert longest_run([8, 8, 8]) == 1
        assert longest_run([-1, -2, 0, 4, 5]) == 3
        """,
    ),
    task(
        "dependency_order",
        "Restore a valid task execution schedule. The dependencies mapping gives each task a list of prerequisites, which must execute before it. Return each required task exactly once, visiting independent tasks and prerequisite lists in their given order. Graphs are acyclic.",
        """
        def schedule(dependencies):
            ordered = []
            visited = set()
            def visit(task):
                if task in visited:
                    return
                visited.add(task)
                ordered.append(task)
                for prerequisite in dependencies.get(task, []):
                    visit(prerequisite)
            for task in dependencies:
                visit(task)
            return ordered
        """,
        """
        assert schedule({}) == []
        assert schedule({"publish": ["build"], "build": ["fetch"]}) == ["fetch", "build", "publish"]
        assert schedule({"a": ["c", "d"], "b": ["d"], "c": ["e"]}) == ["e", "c", "d", "a", "b"]
        assert schedule({"x": [], "y": []}) == ["x", "y"]
        """,
    ),
    task(
        "cache_access",
        "Fix the cache-hit behavior in this least-recently-used cache. The OrderedDict has least-recently-used entries first. An existing key's value should be returned and that entry should become most recently used, even when its value is false or None. A miss returns None without creating an entry.",
        """
        from collections import OrderedDict

        def cache_get(cache, key):
            value = cache.get(key)
            if value:
                cache.move_to_end(key)
            return value
        """,
        """
        cache = OrderedDict([("a", 0), ("b", None), ("c", 3)])
        assert cache_get(cache, "a") == 0
        assert list(cache) == ["b", "c", "a"]
        assert cache_get(cache, "b") is None
        assert list(cache) == ["c", "a", "b"]
        assert cache_get(cache, "missing") is None
        assert list(cache) == ["c", "a", "b"]
        assert cache_get(cache, "c") == 3
        assert list(cache) == ["a", "b", "c"]
        """,
    ),
    task(
        "balanced_brackets",
        "Validate whether parentheses, square brackets, and braces in text are properly matched and nested. Ignore all other characters. The function must return a boolean for every string.",
        """
        def balanced(text):
            openings = "([{"
            pairs = {")": "(", "]": "[", "}": "{"}
            stack = []
            for char in text:
                if char in openings:
                    stack.append(char)
                elif char in pairs:
                    if stack[-1] != pairs[char]:
                        return False
                    stack.pop()
            return True
        """,
        """
        assert balanced("") is True
        assert balanced("print([x, {y}])") is True
        assert balanced("([)]") is False
        assert balanced("a)") is False
        assert balanced("([") is False
        assert balanced("ignore") is True
        """,
    ),
    task(
        "query_parameters",
        "Fix search URL query decoding. Return a dictionary mapping each decoded parameter name to a list of its decoded values in encounter order, including repeated names and blank values. The input is the query string alone, not the full URL.",
        """
        from urllib.parse import parse_qsl

        def query_params(query):
            return {key: [value] for key, value in parse_qsl(query)}
        """,
        """
        assert query_params("") == {}
        assert query_params("tag=a&tag=b&empty=") == {"tag": ["a", "b"], "empty": [""]}
        assert query_params("x=hello+world&x=%2B&y=%C3%A9") == {"x": ["hello world", "+"], "y": ["é"]}
        assert query_params("flag&flag=on") == {"flag": ["", "on"]}
        """,
    ),
    task(
        "moving_percentile",
        "Fix the p-th percentile displayed by a monitoring dashboard. Use linear interpolation at index (n-1)*p of the observations sorted ascending, where p is between 0 and 1 inclusive and the input sequence is nonempty. Do not mutate the input.",
        """
        def percentile(values, p):
            ordered = sorted(values)
            position = (len(ordered) - 1) * p
            return ordered[round(position)]
        """,
        """
        assert percentile([11], 0.8) == 11
        assert percentile([10, 0], 0.25) == 2.5
        assert percentile([1, 4, 9, 16], 0.5) == 6.5
        assert percentile([12, 4, 9], 0) == 4
        values = [12, 4, 9]
        assert percentile(values, 1) == 12
        assert values == [12, 4, 9]
        """,
    ),
    task(
        "merge_settings",
        "Merge nested configuration dictionaries. When both values under a key are dictionaries, merge their entries recursively. Otherwise the override wins, including false and None. Keep all keys from either input and leave both input dictionaries unchanged.",
        """
        def merge_settings(base, override):
            result = dict(base)
            for key, value in override.items():
                result[key] = value
            return result
        """,
        """
        assert merge_settings({}, {"x": 1}) == {"x": 1}
        base = {"ui": {"theme": "light", "font": {"size": 12, "family": "mono"}}, "enabled": True}
        override = {"ui": {"font": {"size": 14}}, "enabled": False, "limit": None}
        assert merge_settings(base, override) == {"ui": {"theme": "light", "font": {"size": 14, "family": "mono"}}, "enabled": False, "limit": None}
        assert base["ui"]["font"] == {"size": 12, "family": "mono"}
        assert override == {"ui": {"font": {"size": 14}}, "enabled": False, "limit": None}
        assert merge_settings({"a": {"x": 1}}, {"a": 0}) == {"a": 0}
        assert merge_settings({"a": 0}, {"a": {"x": 1}}) == {"a": {"x": 1}}
        """,
    ),
]
