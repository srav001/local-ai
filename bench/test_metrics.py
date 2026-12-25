import json
import unittest

from bench.metrics import answer_cases, exact_answer, exact_ids, exact_json, native_rates, structured_cases, summarize_rates


class GenerationMetrics(unittest.TestCase):
    def test_record_ids_require_an_exact_ordered_answer(self):
        codes = ["B5C53UX", "2MWBEH3", "RNFC4X8"]
        answer = " ".join(codes)
        for sep in (",", " , ", "\n", " "):
            self.assertTrue(exact_ids(dict(text=sep.join(codes), finish="stop"), codes))
        for wrong in ("IDs: " + answer, answer + " EXTRA", answer + ",", " ".join(reversed(codes))):
            self.assertFalse(exact_ids(dict(text=wrong, finish="stop"), codes))
        self.assertFalse(exact_ids(dict(text=answer, finish="length"), codes))

    def test_short_answers_require_a_complete_clean_response(self):
        cases = list(answer_cases())
        self.assertEqual(len(set(q for q, _ in cases)), 6)
        for _, value in cases:
            reply = dict(finish="stop", tools=[], text=value + "\n")
            self.assertTrue(exact_answer(reply, value))
            for edit in (dict(finish="length"), dict(tools=["read"]), dict(text="Answer: " + value)):
                self.assertFalse(exact_answer({**reply, **edit}, value))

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
            q["engine_stats"] = {"completion_tokens": q["usage"]["completion_tokens"], "decode_tok_s": rate}
        self.assertEqual(native_rates(self.replies, ""), 12)

    def test_neutrino_requires_a_matching_count(self):
        for count in (None, 55, "56", 56.0, True):
            for q in self.replies:
                q["decode_tps"] = 120  # Previously scored request.
                q["engine_stats"] = {"completion_tokens": count, "decode_tok_s": 120}
            self.assertIsNone(native_rates(self.replies, ""))
            self.assertFalse(any("decode_tps" in q for q in self.replies))

    def test_llama_log_counts_include_first_token_even_when_rate_excludes_it(self):
        # b13665: 80 completion tokens, but 79 / 2.07849 s = 38.01 tok/s.
        log = """prompt eval time = 669.62 ms / 588 tokens (1.14 ms per token, 878.11 tokens per second)
       eval time = 27.55 ms / 2 tokens (27.55 ms per token, 36.29 tokens per second)
       eval time = 2078.49 ms / 80 tokens (26.31 ms per token, 38.01 tokens per second)"""
        replies = [{"usage": {"completion_tokens": n}} for n in (2, 80)]
        self.assertIsNone(native_rates(replies, log.replace("80 tokens", "79 tokens")))
        self.assertEqual(native_rates(replies, log), 38.01)

    def test_response_timings_take_priority_and_logs_fill_gaps(self):
        self.replies[1]["timings"] = {"predicted_n": 56, "predicted_per_second": 15.123}
        self.replies[2]["timings"] = {"predicted_n": 55, "predicted_per_second": 100}
        self.assertIsNone(native_rates(self.replies, ""))
        self.assertNotIn("decode_tps", self.replies[2])
        log = "\n".join(f"Puli decode: {n} tokens, 25 tok/s" for n in (3, 56, 56))
        self.assertEqual(native_rates(self.replies, log), (15.123 + 25) / 2)

    def test_invalid_native_rates_do_not_count(self):
        for value in (0, -1, True, "12", float("nan"), float("inf"), None):
            for q in self.replies:
                q["timings"] = {"predicted_n": q["usage"]["completion_tokens"], "predicted_per_second": value}
            self.assertIsNone(native_rates(self.replies, ""))
            self.assertFalse(any("decode_tps" in q for q in self.replies))

    def test_json_checks_the_data_not_just_the_shape(self):
        cases = list(structured_cases())
        self.assertEqual(len(cases), 6)
        for _, expected in cases:
            reply = {"finish": "stop", "tools": [], "text": json.dumps(expected, indent=2)}
            self.assertTrue(exact_json(reply, expected))
            self.assertFalse(exact_json(dict(reply, finish="length"), expected))
            self.assertFalse(exact_json(dict(reply, tools=["read"]), expected))
            duplicate = reply["text"].replace('"id": 1,', '"id": 0, "id": 1,', 1)
            self.assertFalse(exact_json(dict(reply, text=duplicate), expected))
            self.assertFalse(exact_json(dict(reply, text="[]"), expected))
            self.assertFalse(exact_json(dict(reply, text="not JSON"), expected))
            self.assertFalse(exact_json(dict(reply, text=json.dumps(expected[::-1])), expected))

    def test_summary_rejects_partial_or_mixed_samples(self):
        reply = dict(usage={"completion_tokens": 56}, finish="length", tools=[], tps=23,
                     engine_stats={"completion_tokens": 56, "decode_tok_s": 26})
        r = dict(mode="panel", requests=[reply.copy() for _ in range(7)], warmup="GREEN")
        r["requests"][0]["engine_stats"] = dict(reply["engine_stats"], decode_tok_s=1)
        r["requests"][-1]["engine_stats"] = dict(reply["engine_stats"], decode_tok_s=19)
        summarize_rates(r, "")
        self.assertEqual((r["median_decode_tps"], r["median_tps"]), (26, 23))
        self.assertEqual(r["min_decode_tps"], 19)
        for change in ({"error": "pressure"}, {"mode": "smoke"}, {"warmup": "RED"},
                       {"requests": []}, {"requests": r["requests"][:-1]},
                       {"requests": [*r["requests"][:-1], dict(reply, found=False)]}):
            trial = dict(r, **change)
            summarize_rates(trial, "")
            self.assertIsNone(trial["median_decode_tps"])
            self.assertIsNone(trial["min_decode_tps"])
            self.assertIsNone(trial["median_tps"])
