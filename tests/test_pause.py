"""The automatic safety pause: never off for good, never silent."""

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import subprocess
import sys
import unittest
import uuid
from pathlib import Path
from unittest import mock

from tokensaver import config, proxy

DAY = 86400
T0 = 2_000_000_000.0


class PauseTest(unittest.TestCase):
    def setUp(self):
        config.set_section("fallback", {})
        proxy._FELL_BACK.clear()
        proxy._FELL_BACK_AT.clear()
        self.n = 0
        self.tag = uuid.uuid4().hex[:8]   # session files stay in the fake HOME between tests

    def trip(self, now):
        """Two session fallbacks at `now`: enough for a pause."""
        for _ in range(2):
            self.n += 1
            proxy._fall_back(f"pause-{self.tag}-{self.n}", "test", now=now)

    def rung(self):
        return proxy._pause_of(config.section("fallback")).get("rung")

    def test_one_fallback_pauses_nothing(self):
        proxy._fall_back(f"only-{self.tag}", "test", now=T0)
        self.assertEqual(proxy._global_off(T0), {})

    def test_pause_ends_by_itself(self):
        self.trip(T0)
        self.assertTrue(proxy._global_off(T0 + 1))
        self.assertTrue(proxy._global_off(T0 + DAY - 1))
        self.assertEqual(proxy._global_off(T0 + DAY + 1), {})
        self.assertTrue(config.section("fallback")["pause"].get("ended"), "its end is recorded")

    def test_trips_again_soon_get_longer_pauses_up_to_a_week(self):
        t = T0
        for want in (DAY, 3 * DAY, 7 * DAY, 7 * DAY):
            self.trip(t)
            p = proxy._global_off(t)
            self.assertEqual(p["until"] - t, want)
            t = p["until"] + 1
            self.assertEqual(proxy._global_off(t), {})
            t += 3600                       # trips again an hour after resuming
        self.assertEqual(self.rung(), 2)

    def test_a_clean_week_starts_over(self):
        self.trip(T0)
        self.trip(T0 + DAY + 3600)          # soon after: 3 days
        end = T0 + DAY + 3600 + 3 * DAY
        self.assertEqual(proxy._global_off(end + 1), {})
        self.trip(end + 8 * DAY)
        self.assertEqual(self.rung(), 0)

    def test_a_code_change_ends_it_and_starts_over(self):
        self.trip(T0)
        with mock.patch.object(proxy, "_CODE_ID", "new-code"), mock.patch.object(proxy, "_SERVING", True):
            self.assertEqual(proxy._global_off(T0 + 60), {})
            self.trip(T0 + 120)
            self.assertEqual(self.rung(), 0)

    def test_only_the_proxy_ends_it_on_new_code(self):
        # `tokensaver status` after a `git pull`, before the proxy restarts: new files on disk,
        # old code running. Run in a separate process, as it really is.
        self.trip(T0)
        # The child inherits this test's fake HOME (importing `tests` there would make a new one).
        child = ("from tokensaver import proxy; proxy._CODE_ID = 'files-changed'; "
                 f"line = proxy.pause_line({T0 + 60}); assert line, 'pause gone'; "
                 "assert 'tokensaver restart' in line, line; print('ok')")
        out = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=60,
                             cwd=str(Path(__file__).resolve().parent.parent))
        self.assertEqual(out.stdout.strip(), "ok", out.stderr[-500:])
        self.assertTrue(proxy._global_off(T0 + 120), "the running proxy must still be paused")

    def test_old_permanent_switch_reads_as_a_pause(self):
        config.set_section("fallback", {"global_off": True, "at": "2033-05-18T03:33:20Z", "why": "old"})
        self.assertTrue(proxy._global_off(T0 + 60))
        self.assertEqual(proxy._global_off(T0 + DAY + 60), {})

    def test_line_and_notice(self):
        self.assertIsNone(proxy.pause_line(T0))
        self.trip(T0)
        line = proxy.pause_line(T0 + 3600)
        self.assertIn("PAUSED", line)
        self.assertIn("--reset-fallback", line)
        self.assertIsNotNone(proxy.pause_notice(T0 + 3600))
        self.assertIsNone(proxy.pause_notice(T0 + 7200), "said once per pause")

    def test_short_time_left_reads_under_1h(self):
        self.trip(T0)
        self.assertIn("under 1 h", proxy.pause_line(T0 + DAY - 600))
        self.assertIn("2.5 days", proxy._left(2.5 * DAY))

    def test_old_fallback_flags_are_pruned(self):
        old, new = f"old-{self.tag}", f"new-{self.tag}"
        proxy._fall_back(old, "test", now=T0 - 40 * DAY)
        proxy._fall_back(new, "test", now=T0)
        proxy._prune_fellback(T0)
        self.assertFalse(proxy._fb_path(old).exists())
        self.assertTrue(proxy._fb_path(new).exists())

    def test_reset_clears_sessions_too(self):
        gone = f"gone-{self.tag}"
        proxy._fall_back(gone, "test", now=T0)
        self.assertTrue(proxy._fell_back(gone))
        config.set_section("fallback", {"reset_at": T0 + 1})
        self.assertFalse(proxy._fell_back(gone))


if __name__ == "__main__":
    unittest.main()
