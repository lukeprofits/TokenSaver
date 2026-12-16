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

    def test_documented_precedence(self):
        self.write(self.user, {"autoCompactWindow": 500_000,
                               "modelSettings": {"claude-opus-5-5": {"autoCompactWindow": 1_000_000}}})
        self.assertEqual(cs.auto_compact_window("claude-opus-5-5")[0], 1_000_000,
                         "in one file the model's own entry wins")
        self.assertEqual(cs.auto_compact_window("claude-opus-5-5-20261007")[0], 1_000_000,
                         "a dated id matches the canonical entry")
        self.assertEqual(cs.auto_compact_window("claude-sonnet-5-5")[0], 500_000, "others: the top level")
        self.write(self.managed, {"autoCompactWindow": 300_000})
        self.assertEqual(cs.auto_compact_window("claude-opus-5-5")[0], 300_000,
                         "a higher file's top-level window beats a lower file's per-model one")
        self.write(self.user, {"env": {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "200k"},
                               "modelSettings": {"claude-opus-5-5": {"autoCompactWindow": 1_000_000}}})
        self.assertEqual(cs.auto_compact_window("claude-opus-5-5")[0], 200_000, "the env var beats every setting")
        os.environ["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = "900k"
        self.assertEqual(cs.auto_compact_window("claude-opus-5-5"), (900_000, "CLAUDE_CODE_AUTO_COMPACT_WINDOW"))

    def test_auto_is_set_and_stops_the_lookup(self):
        self.write(self.user, {"autoCompactWindow": 500_000,
                               "modelSettings": {"claude-opus-5-5": {"autoCompactWindow": "auto"}}})
        window, source = cs.auto_compact_window("claude-opus-5-5")
        self.assertIsNone(window)
        self.assertIn("auto", source)

    def test_project_settings_from_the_session_folder(self):
        proj = Path(tempfile.mkdtemp())
        (proj / ".claude").mkdir()
        self.write(proj / ".claude" / "settings.json", {"autoCompactWindow": 1_000_000})
        self.write(self.user, {"autoCompactWindow": 400_000})
        self.assertEqual(cs.auto_compact_window("claude-opus-5-5", proj)[0], 1_000_000)
        self.assertEqual(cs.auto_compact_window("claude-opus-5-5")[0], 400_000)

    def test_sources_name_no_paths(self):
        self.write(self.user, {"autoCompactWindow": 500_000})
        source = cs.auto_compact_window("claude-opus-5-5")[1]
        self.assertEqual(source, "autoCompactWindow in user settings")

    def test_compacts_below_the_window(self):
        self.write(self.user, {"autoCompactWindow": 1_000_000})
        self.assertEqual(cs.compacts_at("claude-opus-5-5")[0], 967_000)

    def test_models_without_1m_are_left_out(self):
        for mid in ("claude-opus-4-6", "claude-haiku-4-5-20251001", "opus", None):
            self.assertIsNone(cs.compacts_at(mid)[0], mid)
        for mid in ("claude-fable-5-2", "claude-sonnet-5", "claude-haiku-5-5", "claude-opus-4-7"):
            self.assertTrue(cs.has_1m(mid), mid)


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
