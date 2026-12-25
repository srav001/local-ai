"""Deterministic tests: no live workload or monitor subprocesses."""

import math
import plistlib
import subprocess
import unittest
from unittest.mock import patch

from bench.measure import (
    Measure, _competing, _integrate, _sample, _tree_memory, check_memory, disk_reads, internal_reads, read_delta,
)


class MemoryTests(unittest.TestCase):
    @patch("bench.measure._sensor")
    @patch("bench.measure._children")
    @patch("bench.measure._process_memory")
    def test_exiting_vision_helper_but_not_unreadable_live_worker(self, memory, children, sensor):
        def descendants(pid, out, capacity):
            if pid == 1:
                out[0] = 2
                return 1
            return 0
        children.side_effect = descendants
        memory.side_effect = lambda pid, reads: (50, 60) if pid == 1 else (None, None)
        exited = sensor.return_value.process_exited
        exited.return_value = 1
        self.assertEqual(_tree_memory(1), (50, 60))
        exited.assert_called_once_with(2)
        exited.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "Missing live"):
            _tree_memory(1)

    @patch("bench.measure.subprocess.check_output")
    def test_only_internal_nvme_drivers(self, ioreg):
        def drive(location, key):
            return {
                "Protocol Characteristics": {"Physical Interconnect Location": location},
                "IORegistryEntryChildren": [
                    {"IOClass": "Other"},
                    {"IOClass": "IOBlockStorageDriver", "IORegistryEntryID": key, "Statistics": {"Bytes (Read)": 100}},
                ],
            }

        ioreg.return_value = plistlib.dumps([drive("Internal", 17), drive("External", 18)])
        self.assertEqual(internal_reads(), {17: 100})
        self.assertEqual(read_delta({17: 60}, internal_reads()), 40)
        for before in ({}, {18: 60}, {17: 110}):
            self.assertIsNone(read_delta(before, internal_reads()))
        ioreg.return_value = b""
        self.assertEqual(internal_reads(), {})

    def test_worker_disk_reads(self):
        rows = [{"reads": x} for x in (
            {"1:10": 40}, {"1:10": 60, "2:20": 50}, {"1:10": 60}, {"1:10": 61, "2:30": 14},
        )]
        self.assertEqual(disk_reads(rows), 85)
        self.assertEqual(disk_reads([rows[0], rows[0]]), 0)
        self.assertIsNone(disk_reads([{"reads": {}}]))
        self.assertIsNone(disk_reads([rows[0], {"reads": None}]))

    @patch("bench.measure.os.kill")
    @patch("bench.measure._children", return_value=0)
    @patch("bench.measure._process_memory", return_value=(None, None))
    def test_missing_worker(self, memory, children, probe):
        with self.assertRaisesRegex(RuntimeError, "live worker"):
            _tree_memory(42)
        probe.side_effect = ProcessLookupError
        self.assertEqual(_tree_memory(42), (None, None))
        probe.side_effect = None
        memory.return_value = (50, 60)
        children.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "live worker"):
            _tree_memory(42)

    def test_budget_and_pressure(self):
        base = dict(
            system_used_bytes=7e9, wired_bytes=2e9, gpu_in_use_bytes=1e9, pressure=1,
            process_footprint_bytes=None, process_resident_bytes=None,
            swap_used_bytes=1e9, swapin_bytes=100, swapout_bytes=200,
        )
        # The same 10 GB can be visible in all five counters.
        ok = dict(base, system_used_bytes=17e9, wired_bytes=12e9, gpu_in_use_bytes=11e9,
                  process_footprint_bytes=10e9, process_resident_bytes=10e9)
        check_memory(base, ok, 24e9)
        check_memory(base, dict(ok, swapin_bytes=101), 24e9)
        for key, value in (
            ("system_used_bytes", 22e9), ("wired_bytes", 17e9), ("gpu_in_use_bytes", 16e9),
            ("process_footprint_bytes", 15e9), ("process_resident_bytes", 15e9),
            ("swapout_bytes", 201), ("swap_used_bytes", 1e9 + 1),
            ("pressure", 2), ("pressure", 4),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError):
                check_memory(base, {**ok, key: value}, 24e9)
        with self.assertRaisesRegex(RuntimeError, "headroom"):
            check_memory(base, ok, 18e9)


class EnergyTests(unittest.TestCase):
    @patch("bench.measure._children")
    @patch("bench.measure._process_memory")
    def test_frontend_and_nested_worker(self, memory, children):
        def descendants(pid, out, capacity):
            group = {1: [2, 3], 2: [4], 3: [4]}.get(pid, [])
            out[:len(group)] = group
            return len(group)

        children.side_effect = descendants
        memory.side_effect = lambda pid, reads: (pid, pid * 10)
        self.assertEqual(_tree_memory(1), (10, 100))
        self.assertEqual(memory.call_count, 4)
        self.assertEqual(_tree_memory(None), (None, None))
        children.side_effect = lambda *args: 64
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            _tree_memory(1)

    @patch("bench.measure._servers", return_value=set())
    @patch("bench.measure._sensor")
    def test_native_counter_mapping_and_failure(self, sensor, servers):
        def counters(out):
            out[:] = [300, 500, 21, 22, 23, 24, 25, 1, 0, 2, 1, 46, 27]
            return 0

        sensor.return_value.sample_host.side_effect = counters
        row = _sample(None)
        self.assertEqual(row["power_source"], "battery")
        self.assertEqual(row["power_profile"], {"lowpowermode": 1})
        self.assertEqual(row["battery_percent"], 46)
        self.assertEqual(row["swapout_bytes"], 25)
        self.assertEqual(row["gpu_in_use_bytes"], 27)
        sensor.return_value.sample_host.side_effect = lambda _: 5
        with self.assertRaises(RuntimeError):
            _sample(None)

    @patch("bench.measure._servers", return_value={10, 11})
    @patch("bench.measure.subprocess.run", side_effect=subprocess.TimeoutExpired("ps", 0.15))
    def test_stalled_cpu_check_is_not_an_idle_sample(self, ps, servers):
        self.assertTrue(_competing(10))
        self.assertLess(ps.call_args.kwargs["timeout"], 0.25)

    @patch("bench.measure._servers", return_value={10, 11, 33})
    @patch("bench.measure.subprocess.run")
    @patch("bench.measure._sensor")
    def test_foreign_inference_not_our_runner_or_idle_service(self, sensor, ps, servers):
        sensor.return_value.descends_from.side_effect = lambda parent, root: root == 10 and parent in (10, 11)
        ps.return_value.returncode = 0
        ps.return_value.stdout = " 10 31.5\n 11 82.0\n 1 0.0\n"
        self.assertFalse(_competing(10))
        self.assertTrue(_competing(None))
        ps.return_value.stdout += " 1 9.0\n"
        self.assertTrue(_competing(10))
        servers.return_value = {10}
        self.assertFalse(_competing(10))

    def setUp(self):
        self.m = Measure(sample_interval=1)
        self.m._start, self.m._end = 10, 13
        self.m.power_samples = [{"t": 10 + i, "watts": w} for i, w in enumerate((2, 4, 6, 8))]
        self.m.samples = [{"power_source": "battery", "power_profile": {"lowpowermode": 1}} for _ in range(4)]

    def test_integral_and_monotonic_subwindow(self):
        self.assertEqual(self.m.energy_between(10, 13), 15)
        self.assertEqual(self.m.energy_between(10.5, 12.5), 10)
        self.assertIsNone(self.m.energy_between(9, 10))
        self.assertIsNone(self.m.energy_between(12, 12))

    def test_endpoint_estimation(self):
        self.assertIsNone(self.m.energy_between(10.1, 10.9))
        self.assertIsNone(self.m.energy_between(10.5, 11.5))
        self.assertEqual(_integrate([(1, 2), (2, 2)], 0, 3, 1), 6)
        self.assertIsNone(_integrate([(2, 2), (3, 2)], 0, 3, 1))
        self.assertIsNone(_integrate([(0, 2), (1, 2)], 0, 3, 1))

    def test_invalid_readings_and_gaps(self):
        for points in (
            [(10, 2)],
            [(10, 2), (13, 2)],
            [(10, 2), (10, 2)],
            [(10, math.nan), (11, 2)],
            [(10, 0), (11, 2)],
            [(10, None), (11, 2)],
        ):
            with self.subTest(points=points):
                self.assertIsNone(_integrate(points, 10, 13, 1))
        self.m.power_samples.pop(1)
        self.m.power_samples.pop(1)
        self.assertIsNone(self.m.energy_between(10.5, 11))

    def test_source_profile_or_monitor_change(self):
        for key, value in (
            ("power_source", "AC"),
            ("power_profile", {"lowpowermode": 0}),
            ("power_profile", None),
        ):
            with self.subTest(key=key, value=value):
                before = self.m.samples[1][key]
                self.m.samples[1][key] = value
                self.assertIsNone(self.m.energy_between(10, 13))
                self.m.samples[1][key] = before
        self.m.power_error = "macmon exited"
        self.assertIsNone(self.m.energy_between(10, 13))


if __name__ == "__main__":
    unittest.main()
