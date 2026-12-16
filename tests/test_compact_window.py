"""Reading Claude Code's auto-compact window, and what the benchmark and doctor say with it."""

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tokensaver import benchmark, claude_settings as cs, doctor


class ParseTest(unittest.TestCase):
    def test_forms(self):
        for value, want in ((400000, 400_000), ("400k", 400_000), ("1M", 1_000_000), ("1m", 1_000_000),
                            ("250_000", 250_000), (" 300K ", 300_000)):
            self.assertEqual(cs.parse_window(value), want, value)

    def test_garbage(self):
        for value in (None, "", "lots", True, -5, 0, {}, "k"):
            self.assertIsNone(cs.parse_window(value), value)


class WindowTest(unittest.TestCase):
    def setUp(self):
        d = Path(tempfile.mkdtemp())
        self.user, self.managed = d / "settings.json", d / "managed.json"
        for p in (mock.patch.object(cs, "SETTINGS", self.user),
                  mock.patch.object(cs, "managed_paths", lambda: [self.managed]),
                  mock.patch.dict(os.environ, {}, clear=False)):
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("CLAUDE_CODE_AUTO_COMPACT_WINDOW", None)

    def write(self, path, data):
        path.write_text(json.dumps(data))

    def test_unset_is_auto(self):
        self.assertEqual(cs.auto_compact_window("claude-opus-5-5"), (None, "auto"))
        self.assertEqual(cs.compacts_at("claude-opus-5-5")[0], 367_000)

    def test_precedence(self):
        self.write(self.user, {"autoCompactWindow": 500_000,
                               "modelSettings": {"claude-opus-5-5": {"autoCompactWindow": "1M"}}})
        self.assertEqual(cs.auto_compact_window("claude-opus-5-5")[0], 1_000_000, "the model's own wins")
        self.assertEqual(cs.auto_compact_window("claude-sonnet-5-5")[0], 500_000, "others: global")
        self.write(self.managed, {"autoCompactWindow": 300_000})
        self.assertEqual(cs.auto_compact_window("claude-sonnet-5-5")[0], 300_000, "managed beats user")
        self.write(self.user, {"env": {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "200k"}})
        self.assertEqual(cs.auto_compact_window("claude-sonnet-5-5")[0], 200_000,
                         "an env var in any file beats every autoCompactWindow")
        os.environ["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = "900k"
        self.assertEqual(cs.auto_compact_window("claude-sonnet-5-5"), (900_000, "CLAUDE_CODE_AUTO_COMPACT_WINDOW"))

    def test_compacts_below_the_window(self):
        self.write(self.user, {"autoCompactWindow": 1_000_000})
        self.assertEqual(cs.compacts_at("claude-opus-5-5")[0], 967_000)


def _row(at, source, n=3):
    return {"plain_cost": 10.0, "ours_cost": 8.0,
            "over_auto_compact": {"requests": n, "at": at, "source": source,
                                  "plain_cost": 4.0, "ours_cost": 3.0}}


class LineTest(unittest.TestCase):
    def test_auto(self):
        line = benchmark.auto_compact_line([_row(367_000, "Claude Code's auto setting")])
        self.assertIn("367K", line)
        self.assertIn("50% of the saving", line)
        self.assertIn("shrink", line)

    def test_user_keeps_1m(self):
        line = benchmark.auto_compact_line([_row(967_000, "your setting 1,000,000 (x)")])
        self.assertIn("not affected", line)
        self.assertNotIn("shrink", line)


class DoctorTest(unittest.TestCase):
    def render(self, version):
        with mock.patch("tokensaver.cachettl.claude_version", lambda: version):
            return "\n".join(l for l in doctor.render([]).splitlines() if "autoCompactWindow" in l)

    def test_old_claude_code_still_967k(self):
        self.assertIn("still compacts near 967k", self.render((2, 1, 287)))

    def test_new_claude_code_auto(self):
        out = self.render((2, 1, 340))
        self.assertIn("367k", out)
        self.assertIn("rolls out", out)


if __name__ == "__main__":
    unittest.main()
