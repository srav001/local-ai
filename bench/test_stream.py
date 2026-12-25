"""Exercise trial.request against in-memory SSE responses."""

import json
import unittest
from unittest.mock import patch

import trial


class StreamTests(unittest.TestCase):
    def test_context_replays_do_not_supply_the_answer(self):
        codes, cases = trial.context_cases(512)
        self.assertEqual(trial.context_cases(512), (codes, cases))
        cold, repeat, follow = (messages for _, messages in cases)
        self.assertEqual(cold, repeat)
        self.assertEqual(cold, follow[:1])
        for code in codes:
            self.assertEqual(cold[0]["content"].count(code), 1)
            self.assertNotIn(code, str(follow[1:]))

    def stream(self, *events, **options):
        now = 10

        def lines():
            nonlocal now
            for event in events:
                now += 1
                body = event if isinstance(event, str) else json.dumps(event)
                yield f"data: {body}\n".encode()
                yield b"\n"

        def cleanup(*args):
            nonlocal now
            now += 20

        with patch.object(trial.http.client, "HTTPConnection") as connect, patch.object(
            trial, "clock", lambda: now
        ):
            conn = connect.return_value
            response = conn.getresponse.return_value
            response.__enter__.return_value = response
            response.status = 200
            response.getheader.return_value = None
            response.__iter__.return_value = lines()
            response.__exit__.side_effect = conn.close.side_effect = cleanup
            result = trial.request("test", [], 32, **options)
            self.body = json.loads(conn.request.call_args.args[2])
            return result

    def test_configured_sampling_and_default_temperature(self):
        self.stream("[DONE]")
        self.assertEqual(self.body["temperature"], 0)
        self.stream("[DONE]", temperature=1, reasoning_effort="medium", thinking_token_budget=1024)
        self.assertEqual(self.body["temperature"], 1)
        self.assertEqual(self.body["reasoning_effort"], "medium")
        self.assertEqual(self.body["thinking_token_budget"], 1024)

    def test_finished_choice_without_done_is_incomplete(self):
        with self.assertRaisesRegex(RuntimeError, "missing .*DONE"):
            self.stream({"choices": [{"finish_reason": "stop"}]})

    def test_stream_error(self):
        with self.assertRaisesRegex(RuntimeError, "failed to decode"):
            self.stream({"error": {"message": "failed to decode"}}, "[DONE]")

    def test_reasoning_is_not_visible_answer_text(self):
        thinking = {"choices": [{"delta": {"reasoning_content": "thinking"}}]}
        padding = {"choices": [{"delta": {"content": " "}}]}
        answer = {"choices": [{"delta": {"content": "42"}}]}
        result = self.stream(thinking, padding, answer, "[DONE]")
        self.assertEqual(result["ttft"], 1)
        self.assertEqual(result["first_text_s"], 3)
        self.assertIsNone(self.stream(thinking, padding, "[DONE]")["first_text_s"])

    def test_buffered_completion_and_separate_usage(self):
        timings = {"predicted_n": 12, "predicted_ms": 500}
        stats = {"decode_tok_s": 24}
        result = self.stream(
            {"choices": [{"delta": {"content": "buffered answer"}}]},
            {"choices": [{"finish_reason": "stop"}], "timings": timings, "fermion_stats": stats},
            {"choices": [], "usage": {"completion_tokens": 12}},
            "[DONE]",
        )
        self.assertEqual(result["text"], "buffered answer")
        self.assertEqual(result["finish"], "stop")
        self.assertEqual(result["timings"], timings)
        self.assertEqual(result["engine_stats"], stats)
        self.assertEqual(result["ttft"], 1)
        self.assertEqual(result["wall"], 4)
        self.assertEqual(result["delivered_tps"], 3)
        self.assertIsNone(result["tps"])
