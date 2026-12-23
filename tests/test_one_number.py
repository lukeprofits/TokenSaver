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
             notes_from=None, agent_notes=False, stripped=None, store_chars=True, old_audit=False):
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
    at that step instead, mid-history.
    `agent_notes`: before each step's tool call, another Claude session's message (2K
    characters), sent as a system message and kept in the transcript as a `rendered` note.
    `stripped`: after the break, live's trim stripped that many signature characters of thinking,
    which plain Claude Code pays for at the true rate (0.13 here) but the audit credits back at
    the lowest one measured (0.082), as the real audit does. `store_chars`: False for an audit
    from before 2026-12-22, which stored the tokens only. `old_audit`: an audit from before
    2026-11-05, which added no stripped thinking back and has no `thinking_removed` field."""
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
                th = {}
                if stripped and trimmed and old_audit:
                    # before 2026-11-05: no thinking credited back at all, a trim in force
                    th = {"bg_cut": 2 * break_at + 1, "tokens_original_nt": ctx, "tokens_sent_nt": sent,
                          "thinking_removed": 0}        # (dropped below: only sets tokens_original)
                elif stripped and trimmed:
                    low = round(0.082 * stripped)
                    th = {"thinking_removed": low, "model": MODEL,
                          **({"thinking_chars_removed": stripped} if store_chars else {})}
                at(stamp, vault.record("token_audit", tool="proxy", session_id=sid, index=False, meta=dict({
                    "method": "no_thinking", "bytes_in": bi, "bytes_out": bo,
                    "tokens_original": ctx - (round(0.13 * stripped) - th["thinking_removed"] if th else 0),
                    "tokens_sent": sent}, **{k: v for k, v in th.items() if not (old_audit and k == "thinking_removed")})))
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
        asked = rows[-1]
        if agent_notes:
            text = f"Another Claude session sent a message while you were working: step {i} " + "x" * 2_000
            rows.append({"type": "attachment", "attachment": {"type": "queued_command", "commandMode": "prompt"},
                         "renderedRole": "system", "timestamp": "",
                         "rendered": [{"content": f"<system-reminder>\n{text}\n</system-reminder>"}]})
            msgs.append({"role": "system", "content": [{"type": "text", "text": text}]})
        call = [{"type": "tool_use", "id": f"toolu_{i:04d}", "name": "Read",
                 "input": {"file_path": f"/src/module_{i}.py"}}]
        asked["timestamp"] = billed(i, f"a{i}", call)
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
    def test_claude_code_notes_are_counted_in_the_replay(self):
        """Notes Claude Code sends mid-history (here an agent message every step) are in the
        billed size; the replay counts them from the transcript's `rendered` text. Without
        them (the loader before 2026-12-21) it misses."""
        d, _ = _session(agent_notes=True)
        row = _replay(d)
        self.assertLess(abs(row["replay_check"]["bias"]), 0.01, row["replay_check"])
        self.assertEqual(row["claude_code_notes"], {"queued_command": 70})
        from tokensaver import transcripts
        with mock.patch.object(transcripts, "NOTE_TYPES", set()):
            blind = _replay(d)
        self.assertGreater(abs(blind["replay_check"]["bias"]), benchmark.REPLAY_OK, blind["replay_check"])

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

    def test_stripped_thinking_is_priced_at_the_replays_rate_in_the_check(self):
        """The audit credits stripped thinking at the lowest rate measured (live claims err low);
        the replay prices it at its own. The check compares like with like (2026-12-22: the gap
        was +1.3% to +2.6% a session)."""
        def check(**k):
            d, _ = _session(compact_at=30, stripped=100_000, **k)
            return _replay(d)["replay_check"]
        good = check()
        self.assertLess(abs(good["bias"]), 0.01, good)
        self.assertEqual(good["unpriced"], 0)
        n = sum(h["measured_tokens"] for h in good["by_history"])
        self.assertEqual(len(good["by_history"]), 2)
        self.assertAlmostEqual(sum(h["bias"] * h["measured_tokens"] for h in good["by_history"]) / n,
                               good["bias"], places=3)
        # An audit from before the characters were stored: rebuilt with the low rate then in force.
        at("2026-11-13T21:11:40Z", vault.record("thinking_factor", tool="proxy", index=False,
                                                 meta={"model": MODEL, "factor": 0.082}))
        rebuilt = check(store_chars=False)
        self.assertLess(abs(rebuilt["bias"]), 0.01, rebuilt)
        # Negative control: the rate taken as the replay's own, so nothing is repriced.
        at("2026-11-14T00:00:00Z", vault.record("thinking_factor", tool="proxy", index=False,
                                                 meta={"model": MODEL, "factor": 0.20}))
        with mock.patch("tokensaver.audit.low_rate_at", return_value=0.13):
            blind = check(store_chars=False)
        self.assertGreater(blind["bias"], benchmark.REPLAY_OK, blind)

    def test_stripped_thinking_of_unknown_rate_is_left_out_of_the_check(self):
        conn = sqlite3.connect(vault.DB_PATH)
        conn.execute("DELETE FROM events WHERE kind='thinking_factor'")     # no rate measured yet
        conn.commit()
        conn.close()
        d, _ = _session(stripped=100_000, store_chars=False)
        chk = _replay(d)["replay_check"]
        self.assertGreater(chk["unpriced"], 0)
        self.assertLess(abs(chk["bias"]), 0.01, chk)

    def test_old_audits_that_cant_say_what_thinking_a_trim_stripped_are_left_out(self):
        """Before 2026-11-05 the audit added no stripped thinking back. Taken as 0, a 909-request
        history here read +10.5% (2026-12-22); with a trim in force it is unknown."""
        d, _ = _session(compact_at=30, stripped=300_000, old_audit=True)
        chk = _replay(d)["replay_check"]
        self.assertGreater(chk["unpriced"], 0)
        self.assertGreater(chk["samples"], 0, "old audits without a trim still count")
        self.assertLess(abs(chk["bias"]), 0.01, chk)
        # Negative control: the v33 rule (a missing field read as nothing stripped).
        real = bill.compute

        def as_v33(*a, **k):
            b = real(*a, **k)
            for s in b.sessions.values():
                for r in s.get("main") or []:
                    if r.get("thinking") == (0, None):
                        r["thinking"] = (0, 0)
            return b
        with mock.patch.object(bill, "compute", as_v33):
            blind = _replay(d)["replay_check"]
        self.assertGreater(blind["bias"], benchmark.REPLAY_OK, blind)

    def test_a_history_with_no_samples_uses_the_one_before(self):
        d, _ = _session(compact_at=49)
        # Each history's first request is always counted: here every count of the second is lost.
        lossy = lambda model, msgs, **k: None if "step 49:" in json.dumps(msgs[:1]) else COUNT(model, msgs)  # noqa: E731
        with mock.patch("tokensaver.keepalive.idle_compact_at", return_value=None):
            row = benchmark.replay(d, lossy, 200, 900, 70, 0.13)
        self.assertEqual((row["histories"], row["floored_histories"]), (2, 1))
        self.assertGreater(row["replay_plain_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
