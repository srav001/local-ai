"""Grading and fixture checks without running a model or any candidate file."""

from pathlib import Path
import unittest
from bench.readcases import CASES
from bench.lookup_cases import CASES as LOOKUPS
from bench.readwork import matches, lookup_matches


class ReadTests(unittest.TestCase):
    def test_lookup(self):
        self.assertTrue(lookup_matches("**PREVIEW-64**.", "preview-64"))
        self.assertFalse(lookup_matches("Preview 64", "preview-64"))
        self.assertFalse(lookup_matches("It's 42", "42"))
        self.assertEqual(len({case["name"] for case in LOOKUPS}), 6)
        self.assertEqual(sorted(len(c["files"]) for c in LOOKUPS), [1, 1, 1, 2, 2, 2])
        for case in LOOKUPS:
            self.assertTrue(case["answer"].strip() and case["prompt"].strip())
            self.assertTrue(all(Path(n).name == n for n in case["files"]))

    def test_ordered_lists(self):
        self.assertTrue(matches(" `X, Y,z`\n", "X,Y,z"))
        for sample in ("X, z, Y", "X,Y,z,", "x,Y,z", "[X,Y,z]", "X,Y,z\nDone"):
            self.assertFalse(matches(sample, "X,Y,z"))

    def test_one_value(self):
        self.assertTrue(matches(" `3`\n", "3"))
        for sample in ("13", "The answer is 3", "3,4", "3.0"):
            self.assertFalse(matches(sample, "3"))

    def test_cases(self):
        self.assertEqual(len({c["name"] for c in CASES}), len(CASES))
        for case in CASES:
            self.assertRegex(case["name"], r"^[a-z0-9-]+$")
            self.assertTrue(case["answer"].strip())
            self.assertTrue(case["question"].strip())
            self.assertIn(len(case["files"]), (2, 3))
            for name, data in case["files"].items():
                self.assertEqual(name, Path(name).name)
                self.assertTrue(data.strip())
