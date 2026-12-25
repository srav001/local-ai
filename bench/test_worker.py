"""Check load-time selection without allocating model memory."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import trial
from measure import has_room
from worker import command


class WorkerTests(unittest.TestCase):
    def test_unsupervised_and_forced_lean_do_not_open_a_sensor(self):
        script = Path(__file__).with_name("worker.py")
        for env in ({}, {"LOCAL_AI_SENSOR": "absent", "LOCAL_AI_LEAN": "1"}):
            output = subprocess.check_output(
                [sys.executable, "-IB", script, "/usr/bin/printf", "%s", "--lean", "small", "--roomy", "big"],
                env=env, text=True,
            )
            self.assertEqual(output.splitlines()[-1], "small")

    def test_shared_machine(self):
        sample = dict(pressure=1, inference_busy=False, system_used_bytes=8_000_000_000)
        physical = 24_000_000_000
        self.assertTrue(has_room(sample, physical))
        self.assertFalse(has_room(sample, physical - 1))
        self.assertFalse(has_room(dict(sample, pressure=2), physical))
        self.assertFalse(has_room(dict(sample, inference_busy=True), physical))

    def test_tiers_are_exclusive_and_preserve_arguments(self):
        shared = ["program", "--model", "path with spaces"]
        lean = ["--memory", "8"]
        large = ["--memory", "12"]
        for small in (lean, []):
            argv = shared + ["--lean", *small, "--roomy", *large]
            self.assertEqual(command(argv, False), shared + small)
            self.assertEqual(command(argv, True), shared + large)

    def test_direct_trials_pin_exact_worker_arguments(self):
        with TemporaryDirectory() as folder, patch.object(trial, "ROOT", Path(folder)):
            (trial.ROOT / "models.yaml").write_text("""
models:
  one:
    cmd: python -IB bench/worker.py engine --port ${PORT} --lean --memory 8 --roomy --memory 12
  two:
    cmd: plain
""")
            for roomy, size in ((False, "8"), (True, "12")):
                self.assertEqual(trial.profile_command("one", roomy),
                                 ("one", ["engine", "--port", "18431", "--memory", size]))
            self.assertEqual(trial.profile_command("two"), ("two", ["plain"]))
            with self.assertRaisesRegex(ValueError, "one memory tier"):
                trial.profile_command("two", True)
