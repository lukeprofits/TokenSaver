"""TokenSaver can't go off without anyone noticing: entries removed from settings.json by
something else are put back (once a day at most) and said; a session that does not go through
the proxy says so; a Homebrew Python is pinned by a link that survives upgrades; the watchdog
job still works, and says why, when the pinned Python is gone."""

from __future__ import annotations

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tokensaver import routing, service, watchdog

ROOT = Path(__file__).resolve().parent.parent


class LostTest(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.events = []
        self.p = [mock.patch.object(routing, "SETTINGS", self.d / "settings.json"),
                  mock.patch.object(routing, "STATE", self.d / "routing.json"),
                  mock.patch.object(watchdog, "STATE", self.d / "watchdog.json"),
                  mock.patch.object(watchdog, "revive", return_value=None),
                  mock.patch.object(watchdog, "_free_gb", return_value=18.0),
                  mock.patch.object(watchdog.vault, "record",
                                    lambda kind, **k: self.events.append((kind, k)))]
        for x in self.p:
            x.start()
        (self.d / "settings.json").write_text(json.dumps({"model": "opus"}))
        routing.enable("setup", backup=False)

    def tearDown(self):
        for x in self.p:
            x.stop()

    def settings(self) -> dict:
        return json.loads((self.d / "settings.json").read_text())

    def wipe(self, env=None):
        """What a coworker's machine showed: settings.json without our entries."""
        data = {"model": "opus", "promptCacheTtl": "1h"}
        if env:
            data["env"] = env
        (self.d / "settings.json").write_text(json.dumps(data))

    def test_lost_entries_are_put_back_and_said(self):
        self.wipe()
        self.assertEqual(routing.lost(), "missing")
        did = watchdog.once(check=lambda: "ok")
        self.assertTrue(did.startswith("put back"), did)
        self.assertTrue(routing.is_on())
        self.assertEqual(self.settings()["promptCacheTtl"], "1h", "other keys kept")
        self.assertEqual([k for k, _ in self.events], ["routing_lost"])
        self.assertIn("put them back", routing.lost_line())
        self.assertEqual(watchdog.once(check=lambda: "ok"), "no change")

    def test_lost_twice_in_a_day_stays_off_and_says_why(self):
        self.wipe()
        watchdog.once(check=lambda: "ok")
        self.wipe()
        did = watchdog.once(check=lambda: "ok")
        self.assertTrue(did.startswith("left off"), did)
        self.assertFalse(routing.is_on())
        st = routing.state()
        self.assertFalse(st["on"])
        self.assertIn("twice", routing.lost_line())
        for _ in range(3):
            self.assertEqual(watchdog.once(check=lambda: "ok"), "no change", "it stops fighting")
        routing.enable("on: turned on by the user")
        self.assertTrue(routing.is_on())
        self.wipe()
        self.assertTrue(watchdog.once(check=lambda: "ok").startswith("put back"), "`on` starts over")

    def test_a_day_later_it_is_put_back_again(self):
        self.wipe()
        watchdog.once(check=lambda: "ok")
        st = routing.state()
        routing._save_state(dict(st, lost_at=time.time() - routing.LOST_AGAIN_S - 1))
        self.wipe()
        self.assertTrue(watchdog.once(check=lambda: "ok").startswith("put back"))

    def test_another_address_is_not_fought(self):
        self.wipe(env={"ANTHROPIC_BASE_URL": "https://gateway.example"})
        did = watchdog.once(check=lambda: "ok")
        self.assertTrue(did.startswith("left off"), did)
        self.assertEqual(self.settings()["env"]["ANTHROPIC_BASE_URL"], "https://gateway.example")
        self.assertIn("gateway.example", routing.lost_line())

    def test_off_pause_and_bypass_are_left_alone(self):
        for why in ("off: turned off by the user", "pause: until midnight"):
            routing.disable(why, backup=False, until=time.time() + 3600 if why.startswith("pause") else None)
            self.assertIsNone(routing.lost())
            self.assertEqual(watchdog.once(check=lambda: "ok"), "no change", why)
            self.assertFalse(routing.is_on())
            routing.enable("setup", backup=False)
        routing.disable("watchdog: proxy not answering", backup=False)
        self.assertTrue(watchdog.once(check=lambda: "ok").startswith("restored"))

    def test_proxy_down_is_bypassed_not_repaired(self):
        self.wipe()
        for _ in range(2):
            did = watchdog.once(check=lambda: "refused")
        self.assertTrue(did.startswith("bypassed"), did)
        self.assertFalse(routing.is_on(), "never routes new sessions to a dead proxy")

    def test_notice_once(self):
        self.wipe()
        watchdog.once(check=lambda: "ok")
        self.assertTrue(routing.lost_notice())
        self.assertIsNone(routing.lost_notice())


class StatusLineTest(unittest.TestCase):
    def run_line(self, home: Path, base_url: str | None) -> str:
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_BASE_URL"}
        env.update(TOKENSAVER_HOME=str(home), TMPDIR=str(home) + "/", TOKENSAVER_PROXY_PORT="1")
        if base_url:
            env["ANTHROPIC_BASE_URL"] = base_url
        (home / "statusline-orig").write_text("echo my-line")
        out = subprocess.run(["bash", str(ROOT / "tokensaver-statusline")], input='{"session_id":"s1"}',
                             env=env, capture_output=True, text=True, timeout=20)
        return out.stdout

    def test_unrouted_session_says_so_only_when_on(self):
        home = Path(tempfile.mkdtemp())
        self.assertEqual(self.run_line(home, None), "my-line", "not set up: nothing extra")
        (home / "routing.json").write_text(json.dumps({"managed": True, "on": True}, indent=1))
        out = self.run_line(home, None)
        self.assertTrue(out.startswith("my-line"))
        self.assertIn("not routed", out)
        self.assertIn("not routed", self.run_line(home, "https://gateway.example"))
        (home / "routing.json").write_text(json.dumps({"managed": True, "on": False}, indent=1))
        self.assertEqual(self.run_line(home, None), "my-line", "off on purpose: nothing extra")
        (home / "routing.json").write_text(json.dumps({"managed": True, "on": True}, indent=1))
        self.assertNotIn("not routed", self.run_line(home, "http://127.0.0.1:1"), "routed: today's badges")


class StablePythonTest(unittest.TestCase):
    def tree(self):
        root = Path(tempfile.mkdtemp())
        rest = "Frameworks/Python.framework/Versions/3.15/bin/python3.15"
        real = root / "Cellar" / "python@3.15" / "3.15.2" / rest
        real.parent.mkdir(parents=True)
        real.write_text("")
        (root / "opt").mkdir()
        return root, real, rest

    def test_cellar_path_uses_the_opt_link(self):
        root, real, rest = self.tree()
        (root / "opt" / "python@3.15").symlink_to(root / "Cellar" / "python@3.15" / "3.15.2")
        self.assertEqual(service.stable_path(str(real)), str(root / "opt" / "python@3.15" / rest))

    def test_no_link_or_another_file_keeps_the_real_path(self):
        root, real, rest = self.tree()
        self.assertEqual(service.stable_path(str(real)), str(real))
        other = root / "Cellar" / "python@3.15" / "3.15.3"
        (other / rest).parent.mkdir(parents=True)
        (other / rest).write_text("")
        (root / "opt" / "python@3.15").symlink_to(other)
        self.assertEqual(service.stable_path(str(real)), str(real))

    def test_other_paths_unchanged(self):
        for p in ("/Users/x/.pyenv/versions/3.12.5/bin/python3.12", "/usr/bin/python3"):
            self.assertEqual(service.stable_path(p), p)


class WatchdogJobTest(unittest.TestCase):
    """The job's own shell command, run for real with the pinned Python gone."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.settings = self.d / "settings.json"
        self.state = self.d / "routing.json"
        self.settings.write_text(json.dumps({"model": "opus", "env": routing.wanted()}))
        self.state.write_text(json.dumps({"managed": True, "on": True, "why": "setup"}))

    def command(self, cli: Path) -> str:
        with mock.patch.object(service, "python", return_value=str(self.d / "gone" / "python3")), \
                mock.patch.object(service, "CLI", cli), mock.patch.object(routing, "STATE", self.state):
            return service.watchdog_command(self.settings)

    def run_job(self, cmd: str) -> str:
        bindir = self.d / "bin"
        bindir.mkdir(exist_ok=True)
        py = bindir / "python3"
        if not py.exists():
            py.symlink_to(sys.executable)
        env = dict(os.environ, PATH=f"{bindir}:/usr/bin:/bin")
        return subprocess.run(["/bin/sh", "-c", cmd], env=env, capture_output=True, text=True, timeout=30).stdout

    def test_code_there_runs_the_real_watchdog_on_another_python(self):
        cli = self.d / "fake-cli"
        cli.write_text("import sys; print('real watchdog', sys.argv[1:])\n")
        out = self.run_job(self.command(cli))
        self.assertIn("real watchdog ['watchdog']", out)
        self.assertEqual(json.loads(self.settings.read_text())["env"], routing.wanted(), "left to it")

    def test_code_gone_too_removes_routing_and_says_why(self):
        out = self.run_job(self.command(self.d / "no-cli"))
        self.assertIn("removed its routing", out)
        self.assertNotIn("env", json.loads(self.settings.read_text()))
        st = json.loads(self.state.read_text())
        self.assertFalse(st["on"])
        self.assertIn("Python or code was missing", st["why"])
        self.assertIn("gone", st["why"])


if __name__ == "__main__":
    unittest.main()
