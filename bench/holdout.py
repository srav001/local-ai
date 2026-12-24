"""Independent held-out Python repair tasks; hidden checks stay outside OpenCode."""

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
        "cursor_export",
        "The export client must collect every item from a cursor-paginated API. "
        "fetch(cursor) returns a dictionary with items (list) and next (string cursor or None). "
        "Start with None, continue even through empty pages, and stop only at a None next cursor. "
        "Preserve item order and duplicates. Raise ValueError before fetching any repeated cursor.",
        """
        def export_items(fetch):
            cursor = None
            items = []
            while True:
                page = fetch(cursor)
                if not page["items"]:
                    return items
                items += page["items"]
                cursor = page["next"]
                if not cursor:
                    return items
        """,
        """
        def exercise(pages, expected_calls, result=None, cycle=False):
            calls = []
            def fetch(cursor):
                calls.append(cursor)
                assert calls.count(cursor) == 1
                return pages[cursor]
            if cycle:
                try:
                    export_items(fetch)
                except ValueError:
                    pass
                else:
                    assert False, "cycle not detected"
            else:
                assert export_items(fetch) == result
            assert calls == expected_calls

        exercise({None: {"items":[1,1], "next":"a"}, "a":{"items":[], "next":""},
                  "":{"items":[2], "next":None}}, [None,"a",""], [1,1,2])
        exercise({None: {"items":[], "next":None}}, [None], [])
        exercise({None: {"items":[1], "next":"x"}, "x":{"items":[2], "next":"y"},
                  "y":{"items":[], "next":"x"}}, [None,"x","y"], cycle=True)
        """,
    ),
    task(
        "latest_customer_record",
        "Fix customer record consolidation. Each record is a dictionary with an id and integer revision, "
        "plus arbitrary other fields. Keep only the record with the highest revision for each id; ties "
        "retain the earlier record. Return a list in the order each id first appeared. Do not modify any input.",
        """
        def latest_customers(records):
            current = {}
            for record in sorted(records, key=lambda r: r["revision"]):
                current[record["id"]] = record
            return list(current.values())
        """,
        """
        def rec(id, revision, value):
            return dict(id=id, revision=revision, value=value)
        records = [rec("b",9,"new"), rec("a",2,"old"), rec("b",1,"old"),
                   rec("a",8,"new"), rec("b",9,"tie"), rec("c",0,None)]
        before = [r.copy() for r in records]
        assert latest_customers(records) == [records[0], records[3], records[5]]
        assert records == before
        assert latest_customers([]) == []
        for count in range(1,8):
            data = [rec(i, 5-i, False) for i in range(count)]
            data += [rec(i, -i, True) for i in range(count)]
            assert latest_customers(data) == data[:count]
        """,
    ),
    task(
        "retry_timeout",
        "Retry a callable up to the given positive attempt count, including the first call. "
        "Only TimeoutError should be retried; propagate any other exception immediately. "
        "Between timeout failures and the next attempt call wait with delays 1, 2, 4, ... seconds. "
        "Return any successful value unchanged, including false or None. If all attempts time out, "
        "re-raise the last TimeoutError without waiting again.",
        """
        def retry(operation, attempts, wait):
            for attempt in range(attempts):
                try:
                    value = operation()
                    if value:
                        return value
                except Exception:
                    wait(2 ** attempt)
            return None
        """,
        """
        def run(outcomes, attempts):
            calls, waits = [], []
            def operation():
                item = outcomes[len(calls)]
                calls.append(item)
                if isinstance(item, Exception):
                    raise item
                return item
            try:
                result = retry(operation, attempts, waits.append)
            except Exception as e:
                result = e
            return result, calls, waits

        a, b, c = TimeoutError("a"), TimeoutError("b"), TimeoutError("c")
        result, calls, waits = run([a,b,False], 3)
        assert result is False and calls == [a,b,False] and waits == [1,2]
        result, calls, waits = run([None], 4)
        assert result is None and len(calls) == 1 and waits == []
        result, calls, waits = run([a,b,c], 3)
        assert result is c and calls == [a,b,c] and waits == [1,2]
        failure = ValueError("bad request")
        result,calls,waits = run([a,failure], 4)
        assert result is failure and calls == [a,failure] and waits == [1]
        result,calls,waits = run([a], 1)
        assert result is a and waits == []
        """,
    ),
    task(
        "missing_sequence_ranges",
        "Find gaps in a sequence of received integer record numbers. Inputs are an inclusive lower bound "
        "and an exclusive upper bound (lower <= upper), and an unordered list of received numbers. "
        "Return maximal missing ranges as ascending (start, end) tuples, also half-open. "
        "Ignore duplicates and numbers outside the bounds. Do not modify received. "
        "Bounds can be very large, so avoid iterating through every missing integer.",
        """
        def missing_ranges(received, lower, upper):
            ranges = []
            cursor = lower
            for item in sorted(received):
                if item > cursor:
                    ranges.append((cursor, item))
                cursor = item + 1
            if cursor <= upper:
                ranges.append((cursor, upper))
            return ranges
        """,
        """
        items = [9,2,2,-3,4,20,7,10]
        assert missing_ranges(items, 0, 10) == [(0,2),(3,4),(5,7),(8,9)]
        assert items == [9,2,2,-3,4,20,7,10]
        assert missing_ranges([6,5,7], 5, 8) == []
        assert missing_ranges([-1,4,2,8], 2, 2) == []
        assert missing_ranges([], -5, 1) == [(-5,1)]
        assert missing_ranges([0, 10**12-1], 0, 10**12) == [(1,10**12-1)]
        for n in range(9):
            received = [i for i in range(-2,n+2) if i % 3 != 1]
            got = missing_ranges(received, 0, n)
            assert all(a < b for a,b in got)
            assert all(b < c for (_,b),(c,_) in zip(got,got[1:]))
            assert [i for a,b in got for i in range(a,b)] == [i for i in range(n) if i not in received]
        """,
    ),
    task(
        "atomic_inventory",
        "Reserve inventory for an entire order. stock maps SKU strings to nonnegative available integers; "
        "order lists (SKU, positive quantity) pairs, potentially repeating a SKU. Return True and deduct "
        "every requested unit in place when stock suffices. If any SKU is unknown or total quantity "
        "exceeds stock, return False and leave stock completely unchanged. Do not modify order.",
        """
        def reserve(stock, order):
            for sku, quantity in order:
                if stock.get(sku, 0) < quantity:
                    return False
                stock[sku] -= quantity
            return True
        """,
        """
        stock = {"a":5, "b":2, "c":0}
        original = stock.copy()
        assert reserve(stock, [("a",1),("unknown",1)]) is False
        assert stock == original
        assert reserve(stock, [("a",3),("b",1),("a",3)]) is False
        assert stock == original
        assert reserve(stock, [("c",1)]) is False and stock == original
        assert reserve(stock, []) is True and stock == original
        order = [("b",1),("a",3),("b",1),("a",2)]
        assert reserve(stock, order) is True and stock == {"a":0,"b":0,"c":0}
        assert order == [("b",1),("a",3),("b",1),("a",2)]
        for n in range(1,9):
            stock = {"x":n,"y":n}
            assert reserve(stock, [("x",n),("y",n)]) and stock == {"x":0,"y":0}
        """,
    ),
    task(
        "http_header_patch",
        "Build a merged HTTP header dictionary with lowercase names. Both inputs are dictionaries "
        "iterated in insertion order; header names are ASCII and case-insensitive. Later entries "
        "override earlier entries even if capitalization differs. Apply base first then patch; "
        "a patch value of None deletes the header, while an empty string is a real value. "
        "Return a new dictionary without modifying either input. Base values are strings.",
        """
        def patch_headers(base, patch):
            result = {name.lower(): value for name, value in base.items()}
            for name, value in patch.items():
                if value:
                    result[name.lower()] = value
                elif name in result:
                    del result[name]
            return result
        """,
        """
        base = {"Accept":"json", "X-A":"1", "x-a":"2", "X-B":"", "User-Agent":"mobile"}
        patch = {"X-A":None, "ACCEPT":"", "user-agent":"new", "X-New":"first",
                 "x-new":None, "X-NEW":"last", "absent":None}
        assert patch_headers(base, patch) == {"accept":"", "x-b":"", "user-agent":"new", "x-new":"last"}
        assert base == {"Accept":"json", "X-A":"1", "x-a":"2", "X-B":"", "User-Agent":"mobile"}
        assert patch == {"X-A":None,"ACCEPT":"","user-agent":"new","X-New":"first",
                         "x-new":None,"X-NEW":"last","absent":None}
        assert patch_headers({}, {"Empty":""}) == {"empty":""}
        assert patch_headers({"Z":"a","z":"b"}, {}) == {"z":"b"}
        assert patch_headers({"z":"a"}, {"Z":None,"z":"b"}) == {"z":"b"}
        """,
    ),
    task(
        "utc_daily_totals",
        "Calculate daily event totals keyed by UTC calendar dates formatted YYYY-MM-DD. "
        "Input is a list of (ISO 8601 timestamp, integer amount) pairs. Timestamps always include "
        "an explicit UTC offset or Z, and may include fractional seconds. Sum amounts after converting "
        "each timestamp to UTC, including zeros and negative amounts. Do not modify input.",
        """
        from datetime import datetime, timezone

        def daily_totals(events):
            totals = {}
            for stamp, amount in events:
                day = datetime.fromisoformat(stamp).date().isoformat()
                totals[day] = totals.get(day, 0) + amount
            return totals
        """,
        """
        events = [
            ("2025-01-01T00:15:00+01:00",5),
            ("2024-12-31T23:30:00Z",-2),
            ("2024-12-31T22:59:00-02:00",7),
            ("2025-01-01T00:00:00.001+00:00",3),
            ("2025-01-01T05:29:59.99+05:30",-10),
            ("2025-01-01T23:00:00-01:00",0),
        ]
        before = events.copy()
        assert daily_totals(events) == {"2024-12-31":-7, "2025-01-01":10, "2025-01-02":0}
        assert events == before
        assert daily_totals([]) == {}
        assert daily_totals([("2024-03-01T00:00:00+00:01",4)]) == {"2024-02-29":4}
        assert daily_totals([("2025-01-01T12:00:00+06:00",1),
                             ("2025-01-01T06:00:00Z",-1)]) == {"2025-01-01":0}
        """,
    ),
    task(
        "allocate_cents",
        "Distribute a nonnegative integer amount of cents proportionally across a nonempty list of "
        "nonnegative integer weights, with positive total weight. Return an integer allocation list "
        "in original order whose sum equals the amount. Give each entry its quota rounded down, then "
        "distribute remaining cents in descending order of fractional quota remainder, breaking equal "
        "remainders by original order. Preserve exact arithmetic even for very large integers.",
        """
        def allocate_cents(amount, weights):
            total = sum(weights)
            return [round(amount * weight / total) for weight in weights]
        """,
        """
        assert allocate_cents(5,[1,1,1]) == [2,2,1]
        assert allocate_cents(7,[1,2,3]) == [1,2,4]
        assert allocate_cents(2,[0,1,1,1]) == [0,1,1,0]
        assert allocate_cents(0,[3,5]) == [0,0]
        assert allocate_cents(3,[0,0,9]) == [0,0,3]
        assert allocate_cents(10**20+1,[1,1]) == [50000000000000000001,50000000000000000000]
        for amount in range(12):
            weights = [3,0,8,5]
            result = allocate_cents(amount,weights)
            assert sum(result) == amount
            total = sum(weights)
            quotas = [divmod(amount*w,total) for w in weights]
            assert all(q <= r <= q+bool(rem) for r,(q,rem) in zip(result,quotas))
            rounded_up = [i for i,r in enumerate(result) if r > quotas[i][0]]
            ranked = sorted(range(len(weights)),key=lambda i:(-quotas[i][1],i))
            assert set(rounded_up) == set(ranked[:len(rounded_up)])
            assert weights == [3,0,8,5]
        """,
    ),
    task(
        "flatten_validation_errors",
        "Convert a nested validation error tree to an ordered list of (path, message) pairs. "
        "The root is a dictionary. Nodes are dictionaries with string keys or lists, and leaves "
        "are strings (including empty strings). Each path is a tuple of dictionary keys and integer "
        "list indices, without converting indices to strings. Traverse depth-first in dictionary "
        "insertion order and list order. Ignore empty dictionaries and lists. Leave the tree unchanged.",
        """
        def flatten_errors(errors):
            result = []
            def visit(node, path):
                if isinstance(node, dict):
                    for key, value in node.items():
                        visit(value, path + (key,))
                elif isinstance(node, list):
                    for value in node:
                        visit(value, path)
                elif node:
                    result.append((path, node))
            visit(errors, ())
            return result
        """,
        """
        tree = {"users":[{"name":["required",""]},{"age":["invalid"]}], "meta":{}, "other":"error"}
        assert flatten_errors(tree) == [
            (("users",0,"name",0),"required"), (("users",0,"name",1),""),
            (("users",1,"age",0),"invalid"), (("other",),"error")]
        assert tree == {"users":[{"name":["required",""]},{"age":["invalid"]}],"meta":{},"other":"error"}
        assert flatten_errors({"x":[],"y":{},"z":""}) == [(("z",),"")]
        assert flatten_errors({}) == []
        assert flatten_errors({"a":[["x"],[]],"0":"v"}) == [(("a",0,0),"x"),(("0",),"v")]
        """,
    ),
    task(
        "sliding_rate_limit",
        "Decide whether each incoming request may proceed, in order. Input timestamps are "
        "nondecreasing integer seconds, possibly equal. A request at time t is allowed if fewer "
        "than the positive limit accepted requests occurred at timestamps strictly greater than "
        "t-window and at most t, including earlier requests at t. Window is positive. Rejected "
        "requests never count toward later capacity. Return a list of booleans, preserving order. "
        "Use a moving history rather than rescanning all prior requests.",
        """
        from collections import deque

        def allowed_requests(times, limit, window):
            history = deque()
            allowed = []
            for t in times:
                while history and history[0] < t-window:
                    history.popleft()
                allowed.append(len(history) < limit)
                history.append(t)
            return allowed
        """,
        """
        assert allowed_requests([0,0,0,1,5,5,5,6,10],2,5) == [True,True,False,False,True,True,False,False,True]
        assert allowed_requests([],1,1) == []
        assert allowed_requests([0,1,2,3],1,1) == [True]*4
        assert allowed_requests([-2,-2,-1,0,2],1,2) == [True,False,False,True,True]
        times = [i//3 for i in range(100)]
        for limit in (1,2,5):
            for window in (1,3,9):
                seen, expected = [], []
                for t in times:
                    permit = sum(old > t-window for old in seen) < limit
                    expected.append(permit)
                    if permit:
                        seen.append(t)
                assert allowed_requests(times,limit,window) == expected
        """,
    ),
]
