"""Launcher lifecycle tests without a router or live memory sampling."""

import unittest
from unittest.mock import call, patch

from bench import serve


class ServeTests(unittest.TestCase):
    def setUp(self):
        def mock(name):
            p = patch("bench.serve." + name)
            self.addCleanup(p.stop)
            return p.start()

        self.signal = mock("signal.signal")
        self.spawn = mock("subprocess.Popen")
        self.router = self.spawn.return_value
        self.router.pid = 42
        self.router.returncode = None
        self.router.poll.return_value = None
        self.router.wait.side_effect = self.reap
        self.servers = mock("_servers")
        self.servers.return_value = set()
        self.getsid = mock("os.getsid")
        self.kill = mock("os.kill")
        mock("urllib.request.build_opener")
        mock("os.sysconf").side_effect = [100, 4096]
        mock("time.sleep").side_effect = self.stop
        self.children = mock("_children")
        mock("sensor_path").return_value = "/private/launcher/sensor.dylib"
        self.sample = mock("_sample")
        self.guard = mock("check_memory")

    def reap(self, timeout):
        self.router.returncode = 0

    def stop(self, seconds):
        self.signal.call_args.args[1]()

    def assert_drained(self):
        self.router.terminate.assert_called_once_with()
        self.router.wait.assert_called_once_with(timeout=100)
        self.servers.assert_called_with(42)
        self.kill.assert_not_called()

    def test_idle_stop(self):
        self.children.return_value = 0
        serve.serve(False)
        self.assertEqual(self.spawn.call_args.kwargs["env"]["LOCAL_AI_SENSOR"], "/private/launcher/sensor.dylib")
        self.assertEqual(self.sample.call_args_list, [call(None, competition=False)])
        self.guard.assert_called_once_with(self.sample.return_value, self.sample.return_value, 409600, benchmark=False)
        self.assert_drained()

    def test_startup_pressure(self):
        self.guard.side_effect = RuntimeError("pressure")
        with self.assertRaisesRegex(RuntimeError, "pressure"):
            serve.serve(False)
        self.spawn.assert_not_called()

    def test_child_check_failure(self):
        self.children.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "monitor"):
            serve.serve(False)
        self.assert_drained()

    def test_pressure(self):
        self.children.return_value = 4
        self.sample.side_effect = ["base", "live"]
        self.guard.side_effect = [None, RuntimeError("pressure")]
        with self.assertRaisesRegex(RuntimeError, "pressure"):
            serve.serve(False)
        self.sample.assert_called_with(42, competition=False)
        self.guard.assert_called_with("base", "live", 409600, benchmark=False)
        self.assert_drained()

    def test_media_work_is_guarded_even_when_the_router_is_idle(self):
        # A PDF parser is a child of the media adapter, not llama-swap.
        self.children.return_value = 0
        self.sample.side_effect = ["base", "during PDF"]
        self.guard.side_effect = [None, RuntimeError("pressure")]
        with (patch("gateway.Gateway") as gateway,
              patch("bench.serve.time.sleep", return_value=None),
              self.assertRaisesRegex(RuntimeError, "pressure")):
            gateway.return_value.slot.locked.return_value = True
            serve.serve(False, {"code"})
        self.sample.assert_called_with(serve.os.getpid(), competition=False)
        gateway.return_value.shutdown.assert_called_once()
        gateway.return_value.server_close.assert_called_once()
        self.assert_drained()

    def test_launch_error(self):
        self.children.return_value = 0
        self.spawn.side_effect = [self.router, OSError("launch failed")]
        with self.assertRaisesRegex(OSError, "launch failed"):
            serve.serve(True)
        self.assert_drained()

    def test_router_already_exited(self):
        self.router.poll.return_value = self.router.returncode = 1
        with self.assertRaisesRegex(RuntimeError, "startup failed"):
            serve.serve(False)
        self.router.terminate.assert_not_called()

    def test_crash_drains_only_private_session(self):
        self.router.poll.return_value = self.router.returncode = 1
        self.servers.side_effect = [{100, 101, 102}, set()]

        def session(pid):
            if pid == 102:
                raise ProcessLookupError
            return 42 if pid == 100 else 12

        self.getsid.side_effect = session
        with self.assertRaisesRegex(RuntimeError, "startup failed"):
            serve.serve(False)
        self.kill.assert_called_once_with(100, serve.signal.SIGTERM)
        self.assertEqual(self.servers.call_args_list, [call(42), call(42)])

    def test_worker_outlives_unload_timeout(self):
        self.router.wait.side_effect = serve.subprocess.TimeoutExpired("router", 100)
        self.getsid.return_value = self.router.pid
        self.servers.side_effect = [{100}, set()]
        with patch("bench.serve.time.sleep", side_effect=self.reap):
            serve.drain(self.router)
        self.kill.assert_called_once_with(100, serve.signal.SIGTERM)
