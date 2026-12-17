"""One saving per session: one side is what was billed, the other that bill with only the
difference priced; the benchmark, the live bill and `proxy --stats` agree."""

from __future__ import annotations

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import json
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


def _session(n=40, extra_after=None, record=True, saved=3_000):
    """A session through TokenSaver: each request billed at the counted size plus FIXED, minus
    `saved` tokens TokenSaver took off (the audit's count says so). `extra_after`: from that
    request on, the billed size is 10K above what the messages count (an error the replay of
    what ran must show)."""
    sid = str(uuid.uuid4())
    d = Path(tempfile.mkdtemp())
    t = _t.mktime((2026, 12, 1, 9, 0, 0, 0, 0, -1))
    rows, msgs, prev_ctx = [], [], 0
    for i in range(n):
        t += 60
        stamp = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(t))
        user = {"role": "user", "content": [{"type": "text", "text": f"step {i} " + "x" * 800}]}
        msgs.append(user)
        ctx = COUNT(MODEL, msgs) + FIXED + (10_000 if extra_after is not None and i >= extra_after else 0)
        rd = min(prev_ctx, ctx) if i else 0
        w = ctx - rd - 2
        reply = [{"type": "text", "text": f"done {i}"}]
        rows.append({"type": "user", "timestamp": stamp, "message": {"role": "user", "content": user["content"]}})
        rows.append({"type": "assistant", "timestamp": stamp, "message": {
            "id": f"m{i}", "role": "assistant", "model": MODEL, "content": reply,
            "usage": {"input_tokens": 2, "cache_read_input_tokens": rd, "output_tokens": 5,
                      "cache_creation_input_tokens": w, "cache_creation": {"ephemeral_1h_input_tokens": w}}}})
        msgs.append({"role": "assistant", "content": reply})
        if record:
            bi, bo = 4 * (ctx + saved), 4 * ctx
            vault.record("api_request", tool="proxy", session_id=sid, index=False, meta={
                "status": 200, "path": "/v1/messages", "model": MODEL, "request_class": "main",
                "rewrite": {"bytes_in": bi, "bytes_out": bo},
                "usage": {"input_tokens": 2, "cache_read_input_tokens": rd, "output_tokens": 5,
                          "cache_creation_input_tokens": w,
                          "cache_creation": {"ephemeral_1h_input_tokens": w}}})
            if i % 4 == 0:
                vault.record("token_audit", tool="proxy", session_id=sid, index=False, meta={
                    "method": "no_thinking", "bytes_in": bi, "bytes_out": bo,
                    "tokens_original": ctx + saved, "tokens_sent": ctx})
        prev_ctx = ctx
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
        self.assertGreater(row["plain_cost"], row["ours_cost"], "plain reads 3,000 more tokens each time")

    def test_a_plain_session_is_its_bill(self):
        d, _ = _session(record=False)
        d.through_ts = False
        row = _replay(d)
        self.assertEqual(row["actual_source"], "plain")
        self.assertAlmostEqual(row["plain_cost"], row["real_cost"], places=4)

    def test_the_replay_of_what_ran_is_checked(self):
        d, _ = _session()
        good = _replay(d)["replay_check"]
        self.assertLess(abs(good["bias"]), 0.01, good)
        d, _ = _session(extra_after=20)
        bad = _replay(d)["replay_check"]
        # 10K off on half the requests (here the fixed part, measured over all of them, absorbs
        # it and the first half comes out high): far outside what the replay may miss by
        self.assertGreater(abs(bad["bias"]), 0.05, bad)
        line = benchmark.measured_line([dict(_replay(d), live={"requests": 10_000})])[1]
        self.assertIn("not shown", line)


if __name__ == "__main__":
    unittest.main()
