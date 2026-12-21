"""One saving per session: one side is what was billed, the other that bill with only the
difference priced; the benchmark, the live bill and `proxy --stats` agree. The replay is
checked where it can be: its plain Claude Code size against the one the proxy measured."""

from __future__ import annotations

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import json
import sqlite3
import tempfile
import time as _t
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tokensaver import benchmark, bill, pricing, vault

MODEL = "claude-opus-5-5"
FIXED = 20_000          # system prompt and tools, outside the counted messages
COUNT = lambda model, msgs, **k: 1000 + len(json.dumps(msgs)) // 4      # noqa: E731
OUTPUT = "".join(f"build line {j}: compiled module {j} ok\n" for j in range(110))   # ~4.4K chars


def at(stamp, rid):
    """The vault row's time: the session's own (`record` stamps the time it runs)."""
    conn = sqlite3.connect(vault.DB_PATH)
    conn.execute("UPDATE events SET ts=? WHERE id=?", (stamp, rid))
    conn.commit()
    conn.close()


def _session(steps=70, break_at=50, live_cut=20_000, extra_after=None, record=True, compact_at=None,
             notes_from=None):
    """A session through TokenSaver. Each step: the developer asks, Claude reads a file (a
    tool call and its ~4K-char output), then answers: two billed requests. A 2-hour break
    before step `break_at` (the cache expires; the replay trims the old tool output there).

    Live, the proxy had its own trim in force after the break: `live_cut` tokens fewer sent
    than Claude Code's own size (the audit counts both), recorded with a `bg_cut` that is a
    message index in the PROXY's numbering, which the transcript does not share (here an odd
    number: in the transcript, an assistant message). That is what real sessions look like
    (2026-12-17: the replay of live's trims from that index applied none of them).
    `extra_after`: from that step on, the billed size is 10K above what the messages count:
    an error the replay check must show.
    `compact_at`: Claude Code compacts there (a new history starts with that step), and from
    then on sends a restored file view as a system message its transcript doesn't keep (30K
    characters, 7,500 tokens, the way Claude Code 2026-12 does). `notes_from`: such notes start
    at that step instead, mid-history."""
    sid = str(uuid.uuid4())
    d = Path(tempfile.mkdtemp())
    t = _t.mktime((2026, 12, 1, 9, 0, 0, 0, 0, -1))
    rows, msgs, prev_sent, n = [], [], 0, 0

    def billed(i, mid, content):
        nonlocal prev_sent, n, t
        gap = 7200 if (i == break_at and content[0]["type"] == "tool_use") else 60
        t += gap
        stamp = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(t))
        notes = notes_from if notes_from is not None else compact_at
        ctx = (COUNT(MODEL, msgs) + FIXED + (10_000 if extra_after is not None and i >= extra_after else 0)
               + (7_500 if notes is not None and i >= notes else 0))
        trimmed = live_cut if i >= break_at else 0
        sent = ctx - trimmed
        rd = 0 if gap > 3600 or not prev_sent else min(prev_sent, sent)
        w = sent - rd - 2
        rows.append({"type": "assistant", "timestamp": stamp, "uuid": str(uuid.uuid4()), "message": {
            "id": mid, "role": "assistant", "model": MODEL, "content": content,
            "usage": {"input_tokens": 2, "cache_read_input_tokens": rd, "output_tokens": 5,
                      "cache_creation_input_tokens": w, "cache_creation": {"ephemeral_1h_input_tokens": w}}}})
        msgs.append({"role": "assistant", "content": content})
        if record:
            bi, bo = 4 * ctx, 4 * sent
            rw = {"bytes_in": bi, "bytes_out": bo}
            if trimmed:
                rw.update(bg_cut=2 * break_at + 1, bg_made=1.0)
            at(stamp, vault.record("api_request", tool="proxy", session_id=sid, index=False, meta={
                "status": 200, "path": "/v1/messages", "model": MODEL, "request_class": "main",
                "rewrite": rw,
                "usage": {"input_tokens": 2, "cache_read_input_tokens": rd, "output_tokens": 5,
                          "cache_creation_input_tokens": w,
                          "cache_creation": {"ephemeral_1h_input_tokens": w}}}))
            if n % 4 == 0:
                at(stamp, vault.record("token_audit", tool="proxy", session_id=sid, index=False, meta={
                    "method": "no_thinking", "bytes_in": bi, "bytes_out": bo,
                    "tokens_original": ctx, "tokens_sent": sent}))
        prev_sent, n = sent, n + 1
        return stamp

    for i in range(steps):
        if i == compact_at:
            rows.append({"type": "system", "subtype": "compact_boundary", "uuid": str(uuid.uuid4()),
                         "timestamp": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(t))})
            msgs = []
        ask = [{"type": "text", "text": f"step {i}: check module {i} " + "and say what changed. " * 10}]
        rows.append({"type": "user", "timestamp": "", "uuid": str(uuid.uuid4()),
                     "message": {"role": "user", "content": ask}})
        msgs.append({"role": "user", "content": ask})
        call = [{"type": "tool_use", "id": f"toolu_{i:04d}", "name": "Read",
                 "input": {"file_path": f"/src/module_{i}.py"}}]
        rows[-1]["timestamp"] = billed(i, f"a{i}", call)
        result = [{"type": "tool_result", "tool_use_id": f"toolu_{i:04d}", "content": OUTPUT}]
        rows.append({"type": "user", "timestamp": rows[-1]["timestamp"], "uuid": str(uuid.uuid4()),
                     "message": {"role": "user", "content": result}})
        msgs.append({"role": "user", "content": result})
        billed(i, f"b{i}", [{"type": "text", "text": f"module {i} is fine"}])
    path = d / f"{sid}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    sess = SimpleNamespace(path=path, primary_model=MODEL)
    return SimpleNamespace(session=sess, price=pricing.price_for(MODEL), stem=sid, through_ts=True), sid


def _replay(d):
    with mock.patch("tokensaver.keepalive.idle_compact_at", return_value=None):
        return benchmark.replay(d, COUNT, 4, 900, 70, 0.13)


class OneNumberTest(unittest.TestCase):
    def test_the_benchmark_and_the_live_bill_agree(self):
        d, sid = _session()
        row = _replay(d)
        b = bill.compute(session_prefix=sid)
        self.assertEqual(row["actual_source"], "billed")
        self.assertAlmostEqual(row["ours_cost"], b.real, places=4)
        self.assertAlmostEqual(row["plain_cost"], b.plain, places=4)
        self.assertAlmostEqual(row["ours_cost"], row["real_cost"], places=4, msg="TokenSaver's side is the bill")
        self.assertGreater(row["plain_cost"], row["ours_cost"], "live sent 20,000 fewer tokens after the break")

    def test_a_plain_session_is_its_bill(self):
        d, _ = _session(record=False, live_cut=0)
        d.through_ts = False
        row = _replay(d)
        self.assertEqual(row["actual_source"], "plain")
        self.assertAlmostEqual(row["plain_cost"], row["real_cost"], places=4)

    def test_the_replay_is_checked_against_the_measured_plain_size(self):
        d, _ = _session()
        row = _replay(d)
        good = row["replay_check"]
        # Live's cut index is meaningless for the transcript: the check does not use it.
        self.assertLess(abs(good["bias"]), 0.01, good)
        self.assertGreater(row["compactions"], 0, "the replay trims at the break")
        self.assertLess(row["today_cost"], row["plain_cost"], "today's trim makes it cheaper than plain")
        line = benchmark.measured_line([dict(row, live={"requests": 10_000})])[1]
        self.assertIn("replay checked", line)
        d, _ = _session(extra_after=20)
        bad = _replay(d)["replay_check"]
        # the floor (measured before the break) absorbs the error on most requests; the rest
        # still show it, past what the replay may miss by
        self.assertGreater(abs(bad["bias"]), benchmark.REPLAY_OK, bad)
        line = benchmark.measured_line([dict(_replay(d), live={"requests": 10_000})])[1]
        self.assertIn("not shown", line)

    def test_each_claude_code_history_has_its_own_floor(self):
        """Claude Code's notes at the start of each history (the file views it restores after a
        compaction) aren't in its transcript: each history's floor takes them in (2026-12-18:
        one floor from the session's start, and the check missed by -22% on two sessions)."""
        d, _ = _session(compact_at=30)
        row = _replay(d)
        self.assertEqual((row["histories"], row["floored_histories"]), (2, 2))
        self.assertLess(abs(row["replay_check"]["bias"]), 0.01, row["replay_check"])
        # Negative control: the same notes starting after the history's first break, where no
        # floor can see them.
        d, _ = _session(compact_at=30, notes_from=55)
        bad = _replay(d)
        self.assertGreater(abs(bad["replay_check"]["bias"]), benchmark.REPLAY_OK, bad["replay_check"])
        lines = benchmark.measured_line([dict(bad, live={"requests": 10_000})])
        self.assertIn("not shown", lines[1])
        self.assertIn("Claude Code's own notes", lines[2])

    def test_a_history_with_no_samples_uses_the_one_before(self):
        d, _ = _session(compact_at=49)
        with mock.patch("tokensaver.keepalive.idle_compact_at", return_value=None):
            row = benchmark.replay(d, COUNT, 200, 900, 70, 0.13)
        self.assertEqual((row["histories"], row["floored_histories"]), (2, 1))
        self.assertGreater(row["replay_plain_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
