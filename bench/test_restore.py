"""Source-only checkout, opt-in installs and verified sharing of model files."""

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

import restore
import coding
from config import render


class ProjectTests(unittest.TestCase):
    def test_images_and_cua_are_project_options(self):
        names = {"code", "puli", "glimmer-3bit", "inkling-u3", "neutrino-2"}
        for vision, cua in ((False, False), (True, False), (True, True)):
            files = render.profiles(names, vision=vision, cua=cua)
            client = json.loads(files["opencode.json"])
            models = yaml.safe_load(files["models.yaml"])["models"]
            provider = client["providers"]["local"]
            self.assertEqual(provider["models"].keys(), names)
            self.assertEqual({k for k, v in models.items() if not v.get("unlisted")}, names)
            self.assertEqual("local-vision" in models, vision)
            for model in ("glimmer-3bit", "inkling-u3"):
                self.assertNotIn("--mmproj", models[model]["macros"]["input"])
                self.assertNotIn("vision", models[model])
                self.assertEqual(model + "-vision" in models, vision)
                if vision:
                    native = models[model + "-vision"]
                    self.assertTrue(native["unlisted"])
                    self.assertEqual(native["useModelName"], model)
                    self.assertIn("--mmproj .local/models/", native["macros"]["input"])
            self.assertEqual(provider["settings"]["baseURL"], f"http://127.0.0.1:{18760 if vision else 18761}/v1")
            for profile in provider["models"].values():
                self.assertEqual(profile["capabilities"]["input"], ["text", "image", "pdf"] if vision else ["text"])
            self.assertEqual("mcp" in client, cua)
            if cua:
                self.assertEqual(list(client["mcp"]["servers"]), ["cua"])
                self.assertEqual(client["agents"]["local"]["permissions"][-1],
                                 dict(action="cua_control", resource="*", effect="ask"))
                self.assertEqual([p["resource"] for p in client["policies"]
                                  if p["action"] == "mcp.use" and p["effect"] == "allow"], ["cua"])
        with self.assertRaises(SystemExit):
            render.profiles({"puli"}, vision=True)

    def test_isolated_trials_never_inherit_cua(self):
        config = render.profiles({"code"}, vision=True, cua=True)["opencode.json"]
        with TemporaryDirectory() as folder, patch.object(coding, "ROOT", Path(folder)):
            (coding.ROOT / "opencode.json").write_text(config)
            (coding.ROOT / "bench").symlink_to(render.ROOT / "bench")
            work, env = coding.fixture(coding.ROOT, "code", "http://127.0.0.1:1", 2048)
            client = json.loads((work / "opencode.json").read_text())
            self.assertNotIn("mcp", client)
            self.assertFalse(any(p["action"] == "cua_control" for p in client["agents"]["local"]["permissions"]))
            self.assertEqual(env["OPENCODE_DISABLE_PROJECT_CONFIG"], "1")
            self.assertEqual(env["OPENCODE_CONFIG"], str(work / "opencode.json"))

    def test_only_local_tool_help_is_enabled(self):
        client = json.loads(render.profiles({"puli"})["opencode.json"])
        original = json.loads((render.CONFIG / "opencode.json").read_text())
        path = str(render.CONFIG / "tool-text")
        self.assertEqual(client["plugins"], [*original["plugins"], path])
        self.assertEqual([p for p in client["policies"] if p["action"] == "plugin.use"], [
            dict(action="plugin.use", resource="*", effect="deny"),
            dict(action="plugin.use", resource=path, effect="allow"),
        ])
        self.assertEqual(client["agents"], original["agents"])

    def test_single_profile_tool_fixture(self):
        with TemporaryDirectory() as folder, patch.object(coding, "ROOT", Path(folder)):
            (coding.ROOT / "opencode.json").write_text(render.profiles({"puli"})["opencode.json"])
            (coding.ROOT / "bench").symlink_to(render.ROOT / "bench")
            work, _ = coding.fixture(coding.ROOT, "puli", "http://127.0.0.1:1", 2048, variant="fast")
            client = json.loads((work / "opencode.json").read_text())
            self.assertEqual(client["agents"]["local"]["model"], "local/puli#fast")
            self.assertEqual(list(client["providers"]["local"]["models"]), ["puli"])

    def test_hook_requires_dedicated_directory(self):
        for case in ("extra", "link", "glob?"):
            with self.subTest(case=case), TemporaryDirectory() as folder:
                config = Path(folder).resolve() / case
                shutil.copytree(render.CONFIG, config)
                hook = config / "tool-text"
                if case == "extra":
                    (hook / "package.json").write_text("{}")
                elif case == "link":
                    (hook / "index.js").unlink()
                    (hook / "index.js").symlink_to(render.CONFIG / "tool-text/index.js")
                with patch.object(render, "CONFIG", config), self.assertRaisesRegex(SystemExit, "tool-text"):
                    render.profiles({"puli"})


class RestoreTests(unittest.TestCase):
    def test_install_switches_one_precision_per_inkling(self):
        standard = {"puli", "inkling-q4", "inkling-u3"}
        compact = {"puli", "inkling", "inkling-u2"}
        self.assertEqual(restore.enable(compact, standard), standard)
        self.assertEqual(restore.enable(standard, compact), compact)
        self.assertEqual(restore.enable(standard | compact, {"puli"}), standard)
        self.assertEqual(restore.enable(standard, {"inkling"}), {"puli", "inkling", "inkling-u3"})
        for alt, default in restore.ALTERNATIVES.items():
            with self.assertRaisesRegex(SystemExit, "Choose one"):
                restore.main(None, [alt, default], False)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "config").mkdir()
        for name in ("runtime.lock.json", "config/opencode.json", "metal.py"):
            shutil.copyfile(restore.ROOT / name, self.root / name)
        for key, path in (("ROOT", self.root), ("LOCAL", self.root / ".local")):
            change = patch.object(restore, key, path)
            change.start()
            self.addCleanup(change.stop)
        self.addCleanup(os.umask, os.umask(0o077))

    def test_source_checkout_is_offline(self):
        output = io.StringIO()
        with patch("restore.subprocess.run", side_effect=AssertionError("Unexpected process")), redirect_stdout(output):
            restore.main(None, None, False)
            self.assertIn("qwen4", output.getvalue())
            with self.assertRaisesRegex(SystemExit, "Unknown model"):
                restore.main(None, ["typo"], False)
            for mode in ("full", "quick"):
                with self.assertRaisesRegex(SystemExit, "No matching install"):
                    restore.main(mode, None, False)
        self.assertFalse(restore.LOCAL.exists())

    def test_adding_vision_to_existing_install(self):
        lock = json.loads((self.root / "runtime.lock.json").read_text())
        (self.root / "bench").mkdir()
        for file in ("gateway.py", "attachments.py", "vision.py"):
            (self.root / "bench" / file).touch()
        client = json.loads((self.root / "config/opencode.json").read_text())
        catalog = client["providers"]["local"]["models"]
        client["providers"]["local"]["models"] = {"glimmer-3bit": catalog["glimmer-3bit"]}
        (self.root / "opencode.json").write_text(json.dumps(client))
        with (patch("restore.platform.system", return_value="Darwin"), patch("restore.platform.machine", return_value="arm64"),
              patch("restore.shutil.which", return_value="uv"), patch("restore.apple_vision") as apple,
              patch("restore.binary"), patch("restore.python_runtime"), patch("restore.subprocess.run"),
              patch("restore.checkpoint") as checkpoint, redirect_stdout(io.StringIO())):
            restore.main(None, None, False, vision=True)
        self.assertEqual([c.args[0] for c in checkpoint.call_args_list],
                         [lock["projectors"]["glimmer-3bit"], lock["models"]["code"]])
        apple.assert_called_once()

    @patch("restore.platform.system", return_value="Darwin")
    @patch("restore.platform.machine", return_value="arm64")
    @patch("restore.shutil.which", return_value="uv")
    @patch("restore.python_runtime")
    @patch("restore.binary")
    @patch("restore.checkpoint")
    @patch("restore.subprocess.run")
    def test_selective_install(self, run, checkpoint, binary, *_):
        lock = json.loads((self.root / "runtime.lock.json").read_text())
        with redirect_stdout(io.StringIO()):
            restore.main(None, ["qwen4"], False)
        self.assertEqual([c.args[0] for c in checkpoint.call_args_list],
                         [lock["drafts"]["qwen4"], lock["models"]["qwen4"]])
        self.assertEqual([c.args[0]["destination"] for c in binary.call_args_list],
                         ["swap", "splash-1.9.1-arm64-macos26"])
        self.assertEqual(run.call_args.args[0][-2:], ["install", "qwen4"])
        checkpoint.reset_mock()
        with redirect_stdout(io.StringIO()):
            restore.main(None, None, True)
        standard = set(lock["models"]) - {"inkling", "inkling-u2"}
        self.assertEqual(run.call_args.args[0][-len(standard) - 1:], ["install", *sorted(standard)])
        for alt in ("inkling", "inkling-u2"):
            self.assertNotIn(lock["models"][alt], [c.args[0] for c in checkpoint.call_args_list])
        client = json.loads((self.root / "config/opencode.json").read_text())
        catalog = client["providers"]["local"]["models"]
        client["providers"]["local"]["models"] = {"qwen4": catalog["qwen4"]}
        (self.root / "opencode.json").write_text(json.dumps(client))
        checkpoint.reset_mock()
        binary.reset_mock()
        with redirect_stdout(io.StringIO()):
            restore.main(None, ["code"], False)
        self.assertEqual(checkpoint.call_count, 1)
        self.assertEqual(checkpoint.call_args.args[0], lock["models"]["code"])
        self.assertEqual([c.args[0]["destination"] for c in binary.call_args_list], ["swap"])
        self.assertEqual(run.call_args.args[0][-3:], ["install", "code", "qwen4"])

    def test_sharing_across_installs(self):
        data = b"shared"
        digest = hashlib.sha256(data).hexdigest()
        models = {
            name: dict(id="test/" + name, revision="v1", files={"b": digest}, weights={"b": len(data)})
            for name in ("old", "new")
        }
        src = restore.model_path(models["old"]) / "b"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"broken")
        with self.assertRaisesRegex(SystemExit, "Checksum mismatch"):
            restore.shared_weights(models, {"new"})
        src.write_bytes(data)
        verified = restore.shared_weights(models, {"new"})
        with patch("restore.subprocess.run", side_effect=AssertionError("Unnecessary download")):
            restore.checkpoint(models["new"], None, None, verified)
        self.assertTrue((restore.model_path(models["new"]) / "b").samefile(src))

    def test_puli_never_reuses_another_checkpoints_layout(self):
        (self.root / "puli").mkdir()
        for module in ("engine.py", "server.py"):
            (self.root / "puli" / module).touch()
        model = restore.LOCAL / "models" / "new"
        profiles = restore.LOCAL / "profiles"
        profiles.mkdir(parents=True)
        layout = dict(size=3, sha256=hashlib.sha256(b"new").hexdigest())
        for name in ("puli-metal.u32", "old-metal.u32"):
            (profiles / name).write_bytes(b"old")
        with self.assertRaisesRegex(SystemExit, "new-metal"):
            restore.puli_layout(model, layout, "quick")
        (profiles / "new-metal.u32").write_bytes(b"new")
        restore.puli_layout(model, layout, "full")

    def test_shared_shard(self):
        data = b"same table"
        digest = hashlib.sha256(data).hexdigest()
        with TemporaryDirectory() as tmp, patch.object(restore, "LOCAL", Path(tmp)):
            directory = Path(tmp) / "models" / "example"
            table = directory / "a.gguf"
            table.parent.mkdir(parents=True)
            table.write_bytes(data)
            shared = directory / "other/b.gguf"
            verified = {}

            def load(path, check=None):
                name = str(path.relative_to(directory))
                model = dict(id="local/example", revision="test", files={name: digest}, weights={name: len(data)})
                restore.checkpoint(model, None, check, verified)

            load(table)
            with self.assertRaisesRegex(SystemExit, "Missing"):
                load(shared, "full")
            self.assertFalse(shared.exists())
            with patch("restore.subprocess.run", side_effect=AssertionError("Unexpected download")):
                load(shared)
                self.assertTrue(shared.samefile(table))
                load(shared, "full")
                shared.unlink()
                shared.write_bytes(b"wrong data")
                with self.assertRaisesRegex(SystemExit, "Checksum mismatch"):
                    load(shared)
            self.assertEqual(shared.read_bytes(), b"wrong data")
            self.assertEqual(table.read_bytes(), data)
