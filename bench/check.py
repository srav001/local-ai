"""Run a generated edit and hidden assertions in a short-lived, deny-all macOS child."""

import ctypes
import json
import resource
import sys

# Preload task dependencies before giving up filesystem access.
import collections, copy, csv, datetime, decimal, fractions, io, itertools, math  # noqa: F401
import functools, heapq, pathlib, posixpath, re, statistics, typing, unicodedata, urllib.parse  # noqa: F401


def check():
    source, tests = json.load(sys.stdin)
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    sandbox = ctypes.CDLL("/usr/lib/libsandbox.1.dylib")
    error = ctypes.c_char_p()
    if sandbox.sandbox_init(b"(version 1)(deny default)", 0, ctypes.byref(error)):
        return 2
    try:
        namespace = {"__name__": "solution"}
        exec(compile(source, "solution.py", "exec"), namespace)
        exec(compile(tests, "checks", "exec"), namespace)
    except (ImportError, PermissionError):
        return 3
    except BaseException:
        return 1
    return 42  # Exiting normally before the assertions is not a pass.


if __name__ == "__main__":
    sys.exit(check())
