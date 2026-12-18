"""Count bodies keep tool changes consistent with the tools they keep (2026-12-18: a coworker's
live count was refused on every request, "tool_addition/tool_removal references unknown tool
'advisor'"), and the headline says how much of it the proxy counted."""

from __future__ import annotations

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import json
import unittest

from tokensaver import audit, benchmark

READ = {"name": "Read", "input_schema": {"type": "object"}}
ADVISOR = {"type": "advisor_20261201", "name": "advisor"}
ref = lambda kind, name: {"type": kind, "tool": {"type": "tool_reference", "name": name}}  # noqa: E731
JIRA = {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
    "name": "jira_search", "input_schema": {"type": "object"}, "description": "Search issues"}}}
JIRA_GONE = {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "jira_search"}}


def _body(extra_turns=()):
    return {"model": "claude-sonnet-5-5", "tools": [READ, ADVISOR], "messages": [
        {"role": "user", "content": "start"},
        {"role": "system", "content": [ref("tool_removal", "advisor")]},
        {"role": "system", "content": [{"type": "text", "text": "MCP connected"}, JIRA, ref("tool_addition", "Read")]},
        {"role": "assistant", "content": "ok"},
        *extra_turns,
        {"role": "system", "content": [JIRA_GONE, ref("tool_removal", "nowhere")]},
        {"role": "user", "content": "next"}]}


class PayloadTest(unittest.TestCase):
    def test_changes_to_tools_left_out_are_left_out(self):
        got = audit.payload(json.dumps(_body()).encode())
        self.assertEqual([t["name"] for t in got["tools"]], ["Read"])
        sys_msgs = [m["content"] for m in got["messages"] if m["role"] == "system"]
        self.assertEqual(len(sys_msgs), 2, "the advisor-only system message is gone")
        self.assertEqual([x.get("text") or x["type"] for x in sys_msgs[0]],
                         ["MCP connected", "tool_addition", "tool_addition"])
        self.assertEqual(sys_msgs[1], [JIRA_GONE], "a removal of a tool added by value stays; 'nowhere' goes")
        self.assertNotIn("advisor", json.dumps(got["messages"]))

    def test_a_pair_keeps_its_exact_difference(self):
        """The original and the trimmed body carry the same tool changes: the count difference is
        what the trim removed, nothing from the changes."""
        count = lambda b: len(json.dumps(b["messages"]))                 # noqa: E731
        big = [{"role": "user", "content": "x" * 5_000}, {"role": "assistant", "content": "done"}]
        orig = audit.payload(json.dumps(_body(big)).encode(), no_thinking=True)
        sent = audit.payload(json.dumps(_body()).encode(), no_thinking=True)
        plain = count({"messages": _body(big)["messages"]}) - count({"messages": _body()["messages"]})
        self.assertEqual(count(orig) - count(sent), plain)

    def test_no_tool_changes_nothing_changes(self):
        body = {"model": "m", "messages": [{"role": "user", "content": "a"},
                                           {"role": "system", "content": [], "output_config": {"effort": "low"}},
                                           {"role": "assistant", "content": "b"}]}
        self.assertEqual(audit.payload(json.dumps(body).encode())["messages"], body["messages"])


class HeadlineShareTest(unittest.TestCase):
    def _row(self, how):
        return {"through_tokensaver": True, "plain_cost": 10.0, "ours_cost": 9.0, "actual_source": "billed",
                "live": {"requests": 1_000}, "plain_how": how}

    def test_counted(self):
        line = benchmark.measured_line([self._row({"counted": 300, "between counts": 650, "bytes": 50})])
        self.assertIn("priced from the proxy's own token counts)", line[0])
        self.assertFalse(any("estimate" in x for x in line[1:]), line)

    def test_partly(self):
        line = benchmark.measured_line([self._row({"counted": 200, "between counts": 400, "bytes": 400})])
        self.assertIn("60% of requests priced from the proxy's token counts, the rest estimated from request bytes",
                      line[0])
        self.assertFalse(any("mostly an estimate" in x for x in line), line)

    def test_not_counted(self):
        line = benchmark.measured_line([self._row({"bytes": 1_620})])
        self.assertIn("0% of requests priced from the proxy's token counts", line[0])
        self.assertIn("mostly an estimate", line[-1])


if __name__ == "__main__":
    unittest.main()
