"""A trim keeps the tools Claude Code added (or withdrew) mid-conversation."""

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import copy
import json
import unittest

from tokensaver import audit, background as bg, benchmark


def _placement_ok(messages: list) -> bool:
    """The documented rules for a system message with content: not first; right after a
    user turn; followed by an assistant turn or the end (consecutive ones are one section)."""
    for i, m in enumerate(messages):
        if m.get("role") != "system":
            continue
        if i == 0:
            return False
        j = i - 1
        while j >= 0 and messages[j].get("role") == "system":
            j -= 1
        if j < 0 or messages[j].get("role") != "user":
            return False
        k = i + 1
        while k < len(messages) and messages[k].get("role") == "system":
            k += 1
        if k < len(messages) and messages[k].get("role") != "assistant":
            return False
    return True


BY_VALUE = {"type": "tool_addition", "cache_control": {"type": "ephemeral"},
            "tool": {"type": "tool_definition",
                     "definition": {"name": "jira_search", "input_schema": {"type": "object"},
                                    "description": "Search issues", "cache_control": {"type": "ephemeral"}}}}
BY_REF = {"type": "tool_addition", "tool": {"type": "tool_reference", "name": "WebFetch"}}
REMOVED = {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "WebFetch"}}


def _history(next_role="assistant"):
    u = lambda t: {"role": "user", "content": [{"type": "text", "text": t}]}
    a = lambda t: {"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "signature": "s"},
                                                     {"type": "text", "text": t}]}
    old = [u("start"), {"role": "system", "content": [{"type": "text", "text": "MCP connected"}, BY_VALUE]},
           a("one"), u("two"), {"role": "system", "content": [BY_REF]}, a("three"), u("four"),
           {"role": "system", "content": [REMOVED]}, a("five")]
    tail = [u("newest"), {"role": next_role, "content": [{"type": "text", "text": "reply"}]}]
    return old, tail


def _prepared(old, **kw):
    return dict({"cut": len(old), "prefix_fp": bg.fingerprint(old), "text": "SUMMARY", "carry_tools": True}, **kw)


class CarryTest(unittest.TestCase):
    def test_carried_in_order_without_cache_control_and_placed_validly(self):
        old, tail = _history()
        out = bg.apply(old + tail, _prepared(old))
        self.assertEqual(out[1]["role"], "system")
        want = copy.deepcopy([BY_VALUE, BY_REF, REMOVED])
        del want[0]["cache_control"], want[0]["tool"]["definition"]["cache_control"]
        self.assertEqual(out[1]["content"], want)
        self.assertTrue(_placement_ok(out))
        self.assertEqual(out[2]["content"][0]["text"], "reply")
        self.assertIn("cache_control", BY_VALUE, "the caller's history is not changed")

    def test_no_tool_changes_is_todays_output(self):
        u = lambda t: {"role": "user", "content": [{"type": "text", "text": t}]}
        old = [u("a"), {"role": "assistant", "content": [{"type": "text", "text": "b"}]}]
        tail = [u("c")]
        self.assertEqual(bg.apply(old + tail, _prepared(old)),
                         bg.apply(old + tail, _prepared(old, carry_tools=False)))
        self.assertEqual(len(bg.apply(old + tail, _prepared(old))), 1)

    def test_a_trim_applied_before_keeps_its_bytes(self):
        old, tail = _history()
        prep = _prepared(old)
        del prep["carry_tools"]
        out = bg.apply(old + tail, prep)
        self.assertNotIn("system", [m["role"] for m in out])

    def test_no_valid_place_means_no_trim(self):
        old, tail = _history(next_role="user")
        self.assertIsNone(bg.apply(old + tail, _prepared(old)))

    def test_thinking_strip_still_hits_the_tail(self):
        old, tail = _history()
        tail[1]["content"].insert(0, {"type": "thinking", "thinking": "t", "signature": "s"})
        out = bg.apply(old + tail, _prepared(old, tail_end=len(old) + 2))
        self.assertEqual([b["type"] for b in out[2]["content"]], ["text"], "old reply's thinking stripped")
        self.assertEqual(out[1]["content"][0]["type"], "tool_addition")

    def test_turn_scoped_messages_are_not_carried(self):
        old, tail = _history()
        old[4] = dict(old[4], clear_at="next_user_message")
        out = bg.apply(old + tail, _prepared(old))
        self.assertNotIn(BY_REF, out[1]["content"])

    def test_extract_marks_the_trim_and_counts_the_carried_size(self):
        old, tail = _history()
        r, _ = bg._extract(old + tail, len(old))
        self.assertTrue(r["carry_tools"])
        plain = len(r["text"]) // bg.CHARS_PER_TOKEN
        self.assertGreater(r["new_tokens"], plain)


class BenchmarkTest(unittest.TestCase):
    def test_betas_a_stored_body_needs(self):
        old, _ = _history()
        self.assertEqual(audit.body_betas({"messages": old}), [audit.INLINE_TOOLS_BETA])
        mcp = [{"role": "system", "content": [{"type": "tool_addition", "tool": {
            "type": "mcp_tool_reference", "server_name": "s", "name": "n"}}]}]
        self.assertEqual(audit.body_betas({"messages": mcp}), [audit.INLINE_TOOLS_BETA, audit.MCP_CLIENT_BETA])
        self.assertEqual(audit.body_betas({"messages": []}), [])

    def test_thinking_count_sends_the_beta(self):
        old, tail = _history()
        seen = []

        class C:
            def count_body(self, body, beta=None, budget=None):
                seen.append(beta)
                return None, "stub"
        benchmark._measure_sent({"messages": old + tail, "thinking": {"type": "adaptive"}}, 10, C())
        self.assertTrue(seen and all(audit.INLINE_TOOLS_BETA in (b or "") for b in seen), seen)

    def test_parts_name_images_and_tool_changes(self):
        old, _ = _history()
        msgs = old + [{"role": "user", "content": [{"type": "image", "source": {"data": "x" * 50}}]}]
        p = benchmark._parts(msgs)
        self.assertIn("images and files", p)
        self.assertIn("tool changes (kept)", p)
        self.assertNotIn("other", p)


if __name__ == "__main__":
    unittest.main()
