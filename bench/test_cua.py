"""Offline MCP and window-bound control tests. No applications or driver processes."""

from contextlib import redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import patch

from bench import cua


WINDOW = dict(app_name="Sample", pid=72, window_id=41, layer=0, is_on_screen=True)
TARGET = dict(pid=72, window_id=41)
PNG = dict(type="image", mimeType="image/png",
           data="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")


def state(token, **updates):
    return {**TARGET, "app_name": "Sample", "elements": [
        dict(role="AXButton", label="Open", element_token=token),
        dict(role="AXButton", label="Unavailable", enabled=False, element_token="disabled"),
        dict(role="AXTextField", subrole="AXSecureTextField", value="private", element_token="hidden"),
    ], **updates}


class FakeDriver:
    def __init__(self):
        self.calls = []
        self.windows = [WINDOW]
        self.view = state("first", screenshot_frame_valid=True)
        self.images = [PNG]
        self.batch = dict(ok=True, observation=dict(ok=True, state=state("second")))

    def call(self, name, **kwargs):
        self.calls.append((name, kwargs))
        if name == "list_windows":
            return dict(structuredContent=dict(windows=self.windows))
        if name == "get_window_state":
            return dict(structuredContent=self.view, content=self.images)
        if name == "run_steps":
            return dict(structuredContent=self.batch)
        raise AssertionError(f"Unexpected driver tool: {name}")


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.driver = FakeDriver()
        self.control = cua.Control(self.driver)
        self.act = self.control.control

    def test_ambiguous_window_requires_explicit_id(self):
        self.driver.windows += [dict(WINDOW, window_id=50, title="Other")]
        with self.assertRaisesRegex(ValueError, "41.*50"):
            self.act("Sample", "look")
        self.assertEqual(self.driver.calls, [("list_windows", dict(app="Sample", on_screen_only=True))])
        self.driver.view = state("chosen", pid=83, window_id=50)
        with self.assertRaises(ValueError):
            self.act("Sample", "look", window=50)
        self.assertEqual(self.driver.calls[-1][1]["pid"], 72)
        self.assertEqual(self.driver.calls[-1][1]["window_id"], 50)

    def test_exact_visible_app_only(self):
        self.driver.windows = [dict(WINDOW, app_name="Sample Beta"), dict(WINDOW, is_on_screen=False),
                               dict(WINDOW, layer=1), dict(WINDOW, kind="menu")]
        with self.assertRaises(ValueError):
            self.act("Sample", "look")
        self.assertEqual(len(self.driver.calls), 1)

    def test_latest_interactive_token_only(self):
        text = self.act("sample", "look", query="Open")["content"][0]["text"]
        self.assertIn("first", text)
        self.assertNotIn("hidden", text)
        self.assertNotIn("private", text)
        self.assertNotIn("disabled", text)
        self.assertEqual(self.driver.calls[-1], ("get_window_state", dict(cua.VIEW, **TARGET, query="Open")))
        for app, window, token in [("Other", 41, "first"), ("Sample", 42, "first"),
                                   ("Sample", 41, "disabled"), ("Sample", 41, "hidden"),
                                   ("Sample", 41, "unknown")]:
            with self.assertRaises(ValueError):
                self.act(app, "click", window=window, token=token)
        self.assertEqual(len(self.driver.calls), 2)
        self.driver.view = state("replacement")
        self.act("Sample", "look")
        with self.assertRaises(ValueError):
            self.act("Sample", "click", token="first")
        self.assertEqual(len(self.driver.calls), 4)

    def test_see_only_verified_window_image(self):
        result = self.act("Sample", "see", window=41)
        self.assertEqual(result["content"][1:], [PNG])
        self.assertEqual(self.driver.calls[-1], ("get_window_state", dict(
            cua.VIEW, **TARGET, include_screenshot=True, max_dimension=1360, screenshot_format="png")))
        for changed, images in [({"pid": 71}, [PNG]), ({"window_id": 10}, [PNG]), ({"app_name": "Other"}, [PNG]),
                                ({"screenshot_frame_valid": False}, [PNG]), ({"screenshot_error": "error"}, [PNG]),
                                ({}, []), ({}, [PNG, PNG]), ({}, [dict(PNG, data="")]),
                                ({}, [dict(PNG, mimeType="image/jpeg")])]:
            with self.subTest(changed=changed, count=len(images)):
                self.driver.view = state("bad", screenshot_frame_valid=True) | changed
                self.driver.images = images
                with self.assertRaises(ValueError):
                    self.act("Sample", "see")
                self.assertFalse(self.control.tokens)

    def test_no_partial_tokens_after_bad_response(self):
        self.driver.view["elements"].append(None)
        with self.assertRaises(AttributeError):
            self.act("Sample", "look")
        self.assertFalse(self.control.tokens)

    def test_every_input_is_one_background_step_and_observation(self):
        for action, tool, extra in [("click", "click", {}), ("type", "type_text", dict(text="A B", literal=True)),
                                    ("scroll_down", "scroll", dict(direction="down", amount=3)),
                                    ("scroll_up", "scroll", dict(direction="up", amount=3))]:
            with self.subTest(action=action):
                self.act("Sample", "look")
                result = self.act("Sample", action, token="first", text=extra.get("text"))
                self.assertEqual(self.driver.calls[-1], ("run_steps", dict(
                    **TARGET, delivery_mode="background", foreground_fallback=False,
                    steps=[dict(tool=tool, args=dict(element_token="first", **extra))],
                    observe=dict(cua.VIEW, since=None, **TARGET))))
                self.assertIn("second", result["content"][0]["text"])
                self.assertEqual(self.control.tokens, {"second"})
                with self.assertRaises(ValueError):
                    self.act("Sample", "click", token="first")

    def test_failed_steps_invalidate_tokens_without_retry(self):
        for batch in [dict(ok=False, observation=dict(ok=True, state=state("bad"))), dict(ok=True),
                      dict(ok=True, observation=dict(ok=False, state=state("bad"))),
                      *(dict(ok=True, observation=dict(ok=True, state=state("bad", **change)))
                        for change in (dict(pid=74), dict(window_id=58), dict(app_name="Other")))]:
            with self.subTest(batch=batch):
                self.driver.calls.clear()
                self.driver.batch = batch
                self.act("Sample", "look")
                for token in ("first", "first", "bad"):
                    with self.assertRaises(ValueError):
                        self.act("Sample", "click", token=token)
                self.assertEqual([name for name, _ in self.driver.calls], ["list_windows", "get_window_state", "run_steps"])

    def test_follow_up_uses_only_the_new_observation(self):
        self.act("Sample", "look")
        self.act("Sample", "click", token="first")
        self.driver.batch["observation"]["state"] = state("third")
        self.act("Sample", "click", token="second")
        self.assertEqual(self.control.tokens, {"third"})
        with patch.object(self.driver, "call", side_effect=OSError("unavailable")) as failed:
            with self.assertRaises(OSError):
                self.act("Sample", "click", token="third")
            with self.assertRaises(ValueError):
                self.act("Sample", "click", token="third")
            failed.assert_called_once()

    def rpc(self, *messages):
        source = StringIO("".join(json.dumps(dict(jsonrpc="2.0", **msg)) + "\n" for msg in messages))
        with patch.object(cua.sys, "stdin", source), redirect_stdout(StringIO()) as out:
            cua.serve(self.control)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_protocol_and_tool_boundary(self):
        init, listing, look, bad = self.rpc(
            dict(id=1, method="initialize"), dict(method="notifications/initialized"),
            dict(id=2, method="tools/list"),
            dict(id="inspect", method="tools/call", params=dict(name="control", arguments=dict(app="Sample", action="look"))),
            dict(id=4, method="tools/call", params=dict(name="run_steps", arguments={})))
        self.assertEqual(init["result"]["protocolVersion"], cua.PROTOCOL)
        self.assertEqual(listing["result"]["tools"], [cua.TOOL])
        self.assertFalse(cua.TOOL["inputSchema"]["additionalProperties"])
        self.assertEqual(look["id"], "inspect")
        self.assertFalse(look["result"]["isError"])
        self.assertEqual(bad["error"]["code"], -32601)
        self.assertEqual(len(self.driver.calls), 2)

    def test_invalid_arguments_do_not_reach_driver(self):
        self.act("Sample", "look")
        invalid = [dict(action="activate"), dict(action="click", foreground_fallback=True, token="first"),
                   dict(action="click", delivery_mode="foreground", token="first"), dict(action="look", window=True),
                   dict(action="look", query=""), dict(action="look", app=" Sample"), dict(action="look", text="x"),
                   dict(action="type", token="first", text="x" * 1001), dict(action="type", token="first", text=""),
                   dict(action="scroll_down", token="first", text="x"), dict(action="click", token="first", query="x")]
        replies = self.rpc(*(dict(id=i, method="tools/call", params=dict(name="control", arguments={"app": "Sample", **a}))
                             for i, a in enumerate(invalid)))
        self.assertEqual(len(replies), len(invalid))
        for reply in replies:
            self.assertTrue(reply["result"]["isError"])
        self.assertEqual(len(self.driver.calls), 2)
