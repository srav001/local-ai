import json
import unittest

from bench.metrics import exact_json, native_rates, structured_cases


class GenerationMetrics(unittest.TestCase):
    def setUp(self):
        self.replies = [{"usage": {"completion_tokens": n}} for n in (3, 56, 56)]

    def test_splash_and_puli_skip_warmup(self):
        for pattern in (
            "Done · request 1 · input 42 · output {} · TTFT 0.2s · {} tok/s",
            "Puli decode: {} tokens, {} tok/s",
        ):
            log = "\n".join(pattern.format(n, tps) for n, tps in [(3, 155), (56, 15), (56, 25)])
            self.assertEqual(native_rates(self.replies, log), 20)

    def test_neutrino_stats_and_misaligned_logs(self):
        self.assertIsNone(native_rates(self.replies, "Puli decode: 56 tokens, 42 tok/s"))
        self.assertFalse(any("decode_tps" in q for q in self.replies))
        for q, rate in zip(self.replies, (2, 10, 14)):
            q["engine_stats"] = {"decode_tok_s": rate}
        self.assertEqual(native_rates(self.replies, ""), 12)

    def test_json_checks_the_data_not_just_the_shape(self):
        cases = list(structured_cases())
        self.assertEqual(len(cases), 6)
        for _, expected in cases:
            reply = {"finish": "stop", "text": json.dumps(expected, indent=2)}
            self.assertTrue(exact_json(reply, expected))
            self.assertFalse(exact_json(dict(reply, finish="length"), expected))
            self.assertFalse(exact_json(dict(reply, text="[]"), expected))
            self.assertFalse(exact_json(dict(reply, text="not JSON"), expected))
            self.assertFalse(exact_json(dict(reply, text=json.dumps(expected[::-1])), expected))
