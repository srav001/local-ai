"""Offline comparison fixtures, no inference or host measurements."""

import tempfile
from pathlib import Path
import json
import unittest

from bench.compare import compare, load_runs, bootstrap


def fixture():
    runs, configs = [], []
    for label, rate in zip(("a0", "b", "a1"), (20, 25, 20)):
        panel = [
            dict(
                tps=rate,
                wall=100 / rate + 0.1,
                ttft=0.1,
                energy_j=8 if label == "b" else 10,
                usage={"prompt_tokens": i + 20, "completion_tokens": 100},
                text="fixture result " + str(i),
                reasoning="",
                finish="length",
                tools=[],
            )
            for i in range(6)
        ]
        runs.append(
            dict(
                name="trial-" + label,
                mode="panel",
                requests=[{}] + panel,
                warmup="GREEN",
                idle={"gpu_power": 0.1},
                resource=dict(
                    power_source="AC",
                    power_profile_start={"lowpowermode": 0},
                    power_profile_end={"lowpowermode": 0},
                    power_profile_changed=False,
                    pressure_max=1,
                    thermal_max=0,
                    swapin_delta_bytes=0,
                    competing_inference=False,
                    coverage_ok=True,
                    swapout_delta_bytes=0,
                    swap_used_baseline_bytes=0,
                    swap_used_peak_bytes=0,
                    samples=20,
                    power_samples=20,
                    process_footprint_peak_bytes=1e9,
                    gpu_active_ratio_mean=0.8,
                ),
            )
        )
        configs.append(
            dict(
                mode="panel",
                model="fixture",
                mobile=False,
                tokens=100,
                panel_sha256="fixed",
                command=["a" if label != "b" else "b"],
            )
        )
    return runs, configs


class CompareTests(unittest.TestCase):
    def test_valid_fixture_and_offline_cli_selection(self):
        runs, configs = fixture()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "configs").mkdir()
            ledger = path / "ledger.jsonl"
            ledger.write_text("\n".join(map(json.dumps, runs)))
            for r, c in zip(runs, configs):
                (path / "configs" / (r["name"] + ".json")).write_text(json.dumps(c))
            self.assertEqual(load_runs(ledger, ["a0", "trial-b", "a1"]), (tuple(runs), configs, True))
            with self.assertRaises(ValueError):
                load_runs(ledger, ["a0", "missing", "a1"])
        result = compare(runs, configs)
        self.assertEqual(result["issues"], [])
        self.assertTrue(result["speed_win"])
        self.assertTrue(result["energy_win"])
        self.assertTrue(result["resource_gate"])
        self.assertEqual(result["ratios"]["tps"][0], (1.25, 1.25, 1.25))
        self.assertEqual(result["exact"]["A1/A0"], 6)

    def test_different_generation_settings(self):
        runs, configs = fixture()
        configs[1]["request_body"] = {"thinking_token_budget": 128}
        self.assertIn("different request settings", compare(runs, configs)["issues"])
        configs[2]["warmup_limit"] = 2048
        self.assertIn("different warmup limits", compare(runs, configs)["issues"])

    def test_ci_crossing_no_improvement(self):
        runs, cfg = fixture()
        for p, t in zip(runs[1]["requests"][1:], (15, 15, 21, 21, 25, 25)):
            p["wall"] = 100 / t + 0.1
        result = compare(runs, cfg)
        self.assertLessEqual(result["ratios"]["delivered_tps"][0][1], 1)
        self.assertFalse(result["speed_win"])

    def test_decode_is_diagnostic_only(self):
        runs, cfg = fixture()
        for run in runs:
            for p in run["requests"][1:]:
                p.update(decode_tps=21, wall=5)
        result = compare(runs, cfg)
        self.assertFalse(result["speed_win"])
        self.assertEqual(result["metrics"]["decode_tps"], [21] * 3)
        del runs[1]["requests"][1]["decode_tps"]
        result = compare(runs, cfg)
        self.assertNotIn("decode_tps", result["metrics"])
        self.assertFalse(result["speed_win"])

    def test_unusable_batches(self):
        for change in ({"warmup": "RED"}, {"diagnostic": True}):
            runs, cfg = fixture()
            runs[1].update(change)
            result = compare(runs, cfg)
            self.assertFalse(result["speed_win"] or result["energy_win"] or result["resource_gate"])

    def test_lossless_requires_identical_outputs(self):
        for field in ("text", "reasoning", "finish", "completion_tokens"):
            runs, cfg = fixture()
            p = runs[1]["requests"][1]
            if field == "completion_tokens":
                p["usage"][field] -= 1
            else:
                p[field] = "changed"
            result = compare(runs, cfg)
            self.assertEqual(result["exact"]["B/A0"], 5)
            self.assertFalse(result["speed_win"] or result["energy_win"] or result["resource_gate"])

    def test_unified_memory_and_incomplete_metadata(self):
        runs, cfg = fixture()
        r = runs[1]["resource"]
        r.update(
            gpu_in_use_baseline_bytes=2e9, gpu_in_use_peak_bytes=3.5e9, process_resident_peak_bytes=1.2e9
        )
        result = compare(runs, cfg)
        self.assertEqual(result["metrics"]["footprint_GB"][1], 1.5)
        self.assertTrue(result["speed_win"])
        self.assertFalse(result["resource_gate"])
        r.update(gpu_in_use_peak_bytes=18e9)
        self.assertFalse(compare(runs, cfg)["speed_win"])
        runs, cfg = fixture()
        for item in cfg:
            del item["panel_sha256"]
        self.assertFalse(compare(runs, cfg)["speed_win"])

    def test_invalid_runs_and_panel(self):
        for key, value in (
            ("thermal_max", 1),
            ("pressure_max", 2),
            ("swapin_delta_bytes", 16_384),
            ("swapout_delta_bytes", 16_384),
            ("power_source", "battery"),
            ("samples", 1),
            ("power_error", "broken"),
            ("coverage_ok", False),
            ("competing_inference", True),
        ):
            runs, cfg = fixture()
            runs[1]["resource"][key] = value
            with self.subTest(key=key):
                self.assertFalse(compare(runs, cfg)["speed_win"])
        runs, cfg = fixture()
        runs[1]["requests"][3]["usage"]["prompt_tokens"] += 1
        self.assertIsNone(compare(runs, cfg)["exact"])

    def test_delivery_regression_beats_a_fast_stream(self):
        runs, cfg = fixture()
        for p in runs[1]["requests"][1:]:
            p.update(wall=6, delivered_tps=1000)
        result = compare(runs, cfg)
        self.assertFalse(result["speed_win"])
        self.assertAlmostEqual(result["metrics"]["delivered_tps"][1], 100 / 6)
        self.assertIn("candidate median delivered_tps regression >3% vs control", result["issues"])

    def test_drift_and_missing_energy(self):
        runs, cfg = fixture()
        for p in runs[2]["requests"][1:]:
            p["wall"] = 4.6
        self.assertFalse(compare(runs, cfg)["speed_win"])
        runs, cfg = fixture()
        del runs[1]["requests"][1]["energy_j"]
        result = compare(runs, cfg)
        self.assertFalse(result["energy_win"])
        self.assertTrue(result["speed_win"])
        self.assertFalse(result["resource_gate"])

    def test_warm_cohort_requires_fixed_state_throughout(self):
        runs, cfg = fixture()
        for r, c in zip(runs, cfg):
            r["idle"]["mode"] = "warm-display"
            r["resource"].update(thermal_min=1, thermal_max=1)
            c["warm_display"] = True
        self.assertTrue(compare(runs, cfg)["speed_win"])
        runs[2]["resource"]["thermal_min"] = 0
        self.assertFalse(compare(runs, cfg)["speed_win"])
        runs[2]["resource"]["thermal_min"] = 1
        runs[2]["idle"]["mode"] = "display"
        self.assertFalse(compare(runs, cfg)["speed_win"])

    def test_seeded_bootstrap(self):
        rows = [[20] * 6, [21, 23, 25, 27, 29, 31], [20] * 6]
        self.assertEqual(bootstrap(rows, 100), bootstrap(rows, 100))


if __name__ == "__main__":
    unittest.main()
