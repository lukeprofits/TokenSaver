"""The watchdog bypasses a proxy that is down, not one that is only slow; it says how a
failure went; the proxy log stays small."""

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import io
import os
import socket
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from tokensaver import proxy, routing, service, watchdog


class SlowOrDownTest(unittest.TestCase):
    def setUp(self):
        d = Path(tempfile.mkdtemp())
        self.events = []
        self.p = [mock.patch.object(routing, "SETTINGS", d / "settings.json"),
                  mock.patch.object(routing, "STATE", d / "routing.json"),
                  mock.patch.object(watchdog, "STATE", d / "watchdog.json"),
                  mock.patch.object(watchdog, "revive", side_effect=self.revived),
                  mock.patch.object(watchdog, "_free_gb", return_value=18.0),
                  mock.patch.object(watchdog.vault, "record",
                                    lambda kind, **k: self.events.append((kind, k)))]
        for x in self.p:
            x.start()
        self.revives = 0
        routing.enable("setup", backup=False)

    def tearDown(self):
        for x in self.p:
            x.stop()

    def revived(self):
        self.revives += 1
        return None

    def kinds(self):
        return [k for k, _ in self.events]

    def test_down_is_bypassed_after_two_checks(self):
        self.assertEqual(watchdog.once(lambda: "refused"), "no change")
        self.assertTrue(watchdog.once(lambda: "refused").startswith("bypassed"))
        self.assertEqual(self.revives, 2)

    def test_slow_is_left_alone_for_two_minutes(self):
        for _ in range(watchdog.SLOW_TO_DISABLE - 1):
            self.assertEqual(watchdog.once(lambda: "slow"), "no change")
        self.assertTrue(routing.is_on())
        self.assertTrue(watchdog.once(lambda: "slow").startswith("bypassed"), "a hung proxy still goes")
        self.assertEqual(self.revives, 0, "a proxy that takes connections is running: nothing to start")

    def test_slow_then_ok_flips_nothing_and_says_why(self):
        watchdog.once(lambda: "slow")
        watchdog.once(lambda: "slow")
        self.assertEqual(watchdog.once(lambda: "ok"), "no change")
        self.assertTrue(routing.is_on())
        self.assertNotIn("routing_flip", self.kinds())
        kind, k = self.events[-1]
        self.assertEqual(kind, "proxy_slow")
        self.assertEqual(k["meta"]["kind"], "slow")
        self.assertEqual(k["meta"]["free_gb"], 18.0)

    def test_slow_turning_to_down_counts_as_down(self):
        watchdog.once(lambda: "slow")
        watchdog.once(lambda: "refused")
        self.assertTrue(watchdog.once(lambda: "refused").startswith("bypassed"))
        self.assertTrue(watchdog.once(lambda: "ok").startswith("restored"))
        self.assertIn("proxy_down", self.kinds())

    def test_old_bool_checks_still_mean_down(self):
        watchdog.once(lambda: False)
        self.assertTrue(watchdog.once(lambda: False).startswith("bypassed"))


class ProbeTest(unittest.TestCase):
    def test_closed_port_is_refused(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        with mock.patch.object(watchdog.config, "get", return_value=port):
            self.assertEqual(watchdog.probe(), "refused")

    def test_listener_that_never_answers_is_slow(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen(8)
        real = watchdog.healthy
        try:
            with mock.patch.object(watchdog.config, "get", return_value=s.getsockname()[1]), \
                 mock.patch.object(watchdog, "healthy", lambda: real(timeout=0.3)):
                self.assertEqual(watchdog.probe(), "slow")
        finally:
            s.close()


class ReviveLoadedTest(unittest.TestCase):
    def test_bootstrap_5_on_a_loaded_job_is_not_reported(self):
        d = Path(tempfile.mkdtemp())
        (d / "p.plist").write_text("x")
        failed = mock.Mock(returncode=5, stderr="Bootstrap failed: 5: Input/output error")
        with mock.patch.object(service, "PLIST", d / "p.plist"), \
             mock.patch.object(service, "platform", return_value="macos"), \
             mock.patch.object(service, "_loaded", side_effect=[False, True]), \
             mock.patch.object(service, "_run", return_value=failed):
            self.assertIsNone(watchdog.revive())

    def test_a_real_bootstrap_failure_is_still_reported(self):
        d = Path(tempfile.mkdtemp())
        (d / "p.plist").write_text("x")
        failed = mock.Mock(returncode=5, stderr="Bootstrap failed: 5: Input/output error")
        with mock.patch.object(service, "PLIST", d / "p.plist"), \
             mock.patch.object(service, "platform", return_value="macos"), \
             mock.patch.object(service, "_loaded", return_value=False), \
             mock.patch.object(service, "_run", return_value=failed):
            self.assertTrue(watchdog.revive().startswith("reload failed"))


class ProxyLogTest(unittest.TestCase):
    def serve(self, handler):
        srv = proxy._Server(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        return srv.server_address[1]

    def test_a_client_that_hangs_up_prints_nothing(self):
        class H(proxy.Handler):
            def handle(self):
                raise ConnectionResetError(54, "Connection reset by peer")
        err = io.StringIO()
        with redirect_stderr(err):
            port = self.serve(H)
            socket.create_connection(("127.0.0.1", port)).close()
            threading.Event().wait(0.3)
        self.assertEqual(err.getvalue(), "")

    def test_other_errors_are_still_printed(self):
        class H(proxy.Handler):
            def handle(self):
                raise ValueError("a real bug")
        err = io.StringIO()
        with redirect_stderr(err):
            port = self.serve(H)
            socket.create_connection(("127.0.0.1", port)).close()
            threading.Event().wait(0.3)
        self.assertIn("a real bug", err.getvalue())

    def test_rotation_keeps_an_open_append_file_writing(self):
        d = Path(tempfile.mkdtemp())
        log = d / "proxy.log"
        fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND)   # as launchd holds it
        try:
            os.write(fd, b"x" * 2000)
            with mock.patch.object(proxy.vault, "VAULT_DIR", d), mock.patch.object(proxy, "LOG_MAX_BYTES", 1000):
                proxy._rotate_log()
            os.write(fd, b"after\n")
        finally:
            os.close(fd)
        self.assertEqual(log.read_bytes(), b"after\n")
        self.assertEqual((d / "proxy.log.1").stat().st_size, 2000)


if __name__ == "__main__":
    unittest.main()
