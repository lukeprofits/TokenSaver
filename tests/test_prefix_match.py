"""A prepared trim still applies after Claude Code moves its cache markers or sends an old
user message as a plain string; a real change to the old part still refuses it."""

from __future__ import annotations

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import copy
import unittest
from unittest import mock

from tokensaver import background as bg, proxy

CC = {"type": "ephemeral", "ttl": "1h"}


def _history():
    """Shaped like the stored case: short turns, then one huge message as the newest."""
    out = []
    for i in range(6):
        out.append({"role": "user", "content": f"step {i}: please look at module_{i}.py"})
        out.append({"role": "assistant", "content": [
            {"type": "thinking", "thinking": f"t{i}", "signature": f"sig{i}"},
            {"type": "text", "text": f"done {i}: changed parse_{i}"}]})
    return out


def _as_sent_first(msgs, cut):
    """The request the trim was prepared from: markers on the last old messages, and the
    last old user message as one text block (as Claude Code sends its newest messages)."""
    m = copy.deepcopy(msgs)
    m[cut - 1]["content"][-1]["cache_control"] = CC
    m[cut - 2]["content"] = [{"type": "text", "text": m[cut - 2]["content"], "cache_control": CC}]
    return m


def _prepared(old):
    return {"cut": len(old), "prefix_fp": bg.fingerprint(old),
            "prefix_fp_content": bg.content_fingerprint(old), "text": "SUMMARY", "carry_tools": True}


NEXT = [{"role": "user", "content": [{"type": "text", "text": "big paste " + "x" * 50}]},
        {"role": "assistant", "content": [{"type": "text", "text": "reply"}]},
        {"role": "user", "content": [{"type": "text", "text": "newest", "cache_control": CC}]}]


class PrefixMatchTest(unittest.TestCase):
    def setUp(self):
        self.plain = _history()
        self.cut = len(self.plain)
        self.first = _as_sent_first(self.plain, self.cut)

    def test_moved_markers_and_string_form_still_apply(self):
        prep = _prepared(self.first)
        later = copy.deepcopy(self.plain) + copy.deepcopy(NEXT)     # markers moved on, string back
        out = bg.apply(later, prep)
        self.assertIsNotNone(out, "the trim was refused for a moved marker")
        self.assertEqual(out, bg.apply(self.first + copy.deepcopy(NEXT), prep),
                         "what is sent doesn't depend on where the old part's markers were")

    def test_a_real_change_is_still_refused(self):
        prep = _prepared(self.first)
        edited = copy.deepcopy(self.plain)
        edited[3]["content"][1]["text"] += "!"
        self.assertIsNone(bg.apply(edited + copy.deepcopy(NEXT), prep))
        thinking = copy.deepcopy(self.plain)
        thinking[3]["content"][0]["signature"] = "other"
        self.assertIsNone(bg.apply(thinking + copy.deepcopy(NEXT), prep))
        shorter = copy.deepcopy(self.plain[:4] + self.plain[6:])
        self.assertIsNone(bg.apply(shorter + copy.deepcopy(NEXT), dict(prep, cut=self.cut)))

    def test_a_trim_prepared_before_matches_on_bytes_only(self):
        prep = _prepared(self.first)
        del prep["prefix_fp_content"]
        self.assertIsNotNone(bg.apply(self.first + copy.deepcopy(NEXT), prep))
        self.assertIsNone(bg.apply(copy.deepcopy(self.plain) + copy.deepcopy(NEXT), prep))

    def test_extract_stores_both(self):
        r, _ = bg._extract(self.first + copy.deepcopy(NEXT), self.cut)
        self.assertEqual(r["prefix_fp"], bg.fingerprint(self.first))
        self.assertEqual(r["prefix_fp_content"], bg.content_fingerprint(self.plain))

    def test_stale_check_keeps_a_content_match(self):
        with mock.patch.object(proxy.vault, "record"):
            st = {"pending": _prepared(self.first)}
            later = copy.deepcopy(self.plain) + copy.deepcopy(NEXT)
            self.assertFalse(proxy._drop_stale_pending(st, later))
            self.assertIsNotNone(st["pending"])
            edited = copy.deepcopy(later)
            edited[1]["content"][1]["text"] = "rewritten"
            st2 = {"pending": _prepared(self.first)}
            self.assertTrue(proxy._drop_stale_pending(st2, edited))

    def test_one_canonical_form(self):
        self.assertIs(proxy._canon, bg.canonical)


if __name__ == "__main__":
    unittest.main()
