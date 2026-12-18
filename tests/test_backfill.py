"""Requests the live audit missed are counted later, from the stored original rebuilt to exactly
what was sent (2026-12-18: a coworker had 0 of 1,620 requests counted); and a trim carries the
net tool changes of its old part, only from now on."""

from __future__ import annotations

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import json
import time
import unittest
import uuid
from unittest import mock

from tokensaver import audit, background as bg, backfill, bill, passes, vault

MODEL = "claude-opus-5-5"
DUMP = lambda r: json.dumps(r, ensure_ascii=False, separators=(",", ":")).encode()   # noqa: E731
COUNT = lambda path, headers, body: (len(json.dumps(body["messages"])) // 4, 200, {})  # noqa: E731
USAGE = {"input_tokens": 2, "cache_read_input_tokens": 9_000, "cache_creation_input_tokens": 100,
         "output_tokens": 5, "cache_creation": {"ephemeral_1h_input_tokens": 100}}
LIVE = {"t": 0, "headers": {"authorization": "Bearer x"}, "ok": True}


def _history(n=0):
    out = json.dumps([{"id": i, "name": f"item {i}", "tags": ["a", "b"]} for i in range(60 + n)], indent=2)
    return [{"role": "user", "content": f"start {n}"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "x"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": out}]}]


def _request(sid, messages, sent_messages=None, bg_meta=None, aliases="off", bytes_out=None):
    """An api_request row as the proxy records it: the original body, and what was sent."""
    req = {"model": MODEL, "messages": messages, "max_tokens": 100}
    body = DUMP(req)
    sent = DUMP(dict(req, messages=passes.rewrite_messages(sent_messages or messages, aliases="off")))
    rw = dict({"bytes_in": len(body), "bytes_out": bytes_out or len(sent), "aliases": aliases}, **(bg_meta or {}))
    rid = vault.record("api_request", tool="proxy", session_id=sid, index=False, content=body.decode(),
                       meta={"status": 200, "path": "/v1/messages", "model": MODEL, "request_class": "main",
                             "usage": USAGE, "rewrite": rw})
    return rid, body, sent


def _fresh():
    backfill._ids, backfill._loaded = [], 0.0


class RebuildTest(unittest.TestCase):
    def setUp(self):
        _fresh()

    def test_an_untrimmed_request_is_rebuilt_and_counted(self):
        sid = str(uuid.uuid4())
        rid, body, sent = _request(sid, _history())
        self.assertNotEqual(body, sent, "the fixture must be a request TokenSaver changed")
        job = backfill.next_job()
        self.assertIsNotNone(job)
        self.assertEqual((job["backfill"], job["sent"]), (rid, sent))
        job["headers"] = {}
        with mock.patch("tokensaver.audit._count", side_effect=COUNT):
            audit._run(job)
        self.assertTrue(job["ok"])
        b = bill.compute(session_prefix=sid)
        self.assertEqual(b.audited, 1, "the bill prices it from the count, not from bytes")
        self.assertNotIn(rid, backfill.candidates(), "counted once")

    def test_a_rebuild_of_another_length_is_skipped_once(self):
        sid = str(uuid.uuid4())
        rid, _, sent = _request(sid, _history(1), bytes_out=1)
        self.assertIsNone(backfill.next_job())
        backfill._tried.clear()
        self.assertNotIn(rid, backfill.candidates(), "recorded as skipped, never retried")

    def test_a_trimmed_request_rebuilds_from_the_stored_trim(self):
        sid = str(uuid.uuid4())
        old, tail = _history(2), _history(3)
        tail[0]["content"] = "next turn"
        msgs = old + tail
        applied = {"cut": len(old), "prefix_fp": bg.fingerprint(old), "text": "SUMMARY", "carry_tools": bg.NET,
                   "tail_end": len(msgs), "made": 123.0, "old_tokens": 900, "new_tokens": 10}
        trimmed = bg.apply(msgs, applied)
        self.assertIsNotNone(trimmed)
        rid, _, sent = _request(sid, msgs, sent_messages=trimmed, bg_meta={"bg_cut": len(old), "bg_made": 123.0})
        job, why = backfill.rebuild(rid)
        self.assertIsNone(job)
        self.assertIn("trim not stored", why)
        vault.record(backfill.TRIM_KIND, tool="proxy", session_id=sid, index=False,
                     content=json.dumps(dict(applied, alias_plan="off")), meta={"cut": len(old), "made": 123.0})
        job, why = backfill.rebuild(rid)
        self.assertEqual(why, "")
        self.assertEqual(job["sent"], sent)


class CommitTest(unittest.TestCase):
    def test_a_committed_trim_is_on_the_record(self):
        from tokensaver import proxy
        sid = str(uuid.uuid4())
        old = _history(4)
        pending = {"cut": len(old), "prefix_fp": bg.fingerprint(old), "text": "SUMMARY", "made": 7.0,
                   "old_tokens": 900, "new_tokens": 10}
        st = {"aliases": {"mode": "off"}}
        with proxy._STATE_LOCK:
            proxy._commit(sid, st, pending, old + [{"role": "user", "content": "n"}],
                          {"mode": "plan", "plan": {"p": "/x"}})
        got = backfill._applied(sid, len(old), 7.0)
        self.assertEqual((got["text"], got["carry_tools"], got["tail_end"], got["alias_plan"]),
                         ("SUMMARY", bg.NET, len(old) + 1, {"p": "/x"}))


class GateTest(unittest.TestCase):
    def setUp(self):
        _fresh()
        audit._state.update(disabled=None, pause_until=0.0, pause_why=None, calls_today=0, day=audit._day(),
                            limit=None, remaining=None)

    def _calls(self, live, **state):
        audit._state.update(state)
        with mock.patch("tokensaver.backfill.next_job", return_value=None) as nj:
            audit._backfill(live)
        return nj.call_count

    def test_runs_after_a_counted_live_job(self):
        self.assertEqual(self._calls(dict(LIVE)), 1)

    def test_not_after_a_live_job_that_failed(self):
        self.assertEqual(self._calls(dict(LIVE, ok=False)), 0)

    def test_not_on_a_refused_login(self):
        live = dict(LIVE)
        audit._bad_auth.add(audit._auth_key(live["headers"]))
        try:
            self.assertEqual(self._calls(live), 0)
        finally:
            audit._bad_auth.clear()

    def test_not_past_the_daily_cap_or_without_rate_limit_headroom(self):
        self.assertEqual(self._calls(dict(LIVE), calls_today=10 ** 9), 0)
        self.assertEqual(self._calls(dict(LIVE), calls_today=0, limit=100, remaining=10), 0)

    def test_an_old_body_refused_does_not_pause_the_live_audit(self):
        job = {"t": time.time(), "path": "/v1/messages", "session": "s", "headers": {}, "usage": USAGE,
               "body": DUMP({"model": MODEL, "messages": _history()}), "rstats": {}, "base": None,
               "sent": DUMP({"model": MODEL, "messages": _history()}), "why": "backfill", "backfill": 999_999}
        with mock.patch("tokensaver.audit._count", return_value=(None, 400, {})):
            audit._run(job)
        self.assertEqual(audit.paused(), {})
        self.assertFalse(job.get("ok"))


ADD = lambda name: {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {   # noqa: E731
    "name": name, "input_schema": {"type": "object"}, "description": "x" * 2_000}}}
REF_ADD = lambda name: {"type": "tool_addition", "tool": {"type": "tool_reference", "name": name}}  # noqa: E731
REMOVE = lambda name: {"type": "tool_removal", "tool": {"type": "tool_reference", "name": name}}   # noqa: E731


class NetToolChangesTest(unittest.TestCase):
    def _old(self, *blocks):
        return [{"role": "user", "content": "go"},
                *[{"role": "system", "content": [b]} for b in blocks],
                {"role": "assistant", "content": "ok"}]

    def test_added_by_value_then_removed_carries_nothing(self):
        self.assertEqual(bg.tool_changes(self._old(ADD("jira"), REMOVE("jira"))), [])

    def test_a_duplicate_addition_carries_once(self):
        self.assertEqual(bg.tool_changes(self._old(ADD("jira"), ADD("jira"), REF_ADD("Read"), REF_ADD("Read"))),
                         [ADD("jira"), REF_ADD("Read")])

    def test_a_declared_tool_removed_stays_removed(self):
        self.assertEqual(bg.tool_changes(self._old(REF_ADD("WebFetch"), REMOVE("WebFetch"), REMOVE("advisor"))),
                         [REF_ADD("WebFetch"), REMOVE("WebFetch"), REMOVE("advisor")])

    def test_removed_then_added_again_keeps_the_latest(self):
        self.assertEqual(bg.tool_changes(self._old(ADD("jira"), REMOVE("jira"), ADD("jira"))), [ADD("jira")])

    def test_a_trim_in_force_keeps_its_bytes(self):
        """Trims applied before this change carry every block (`carry_tools` True): a changed
        carry would change what they send, and the cache would be written again."""
        old = self._old(ADD("jira"), REMOVE("jira"))
        msgs = old + [{"role": "user", "content": "next"}, {"role": "assistant", "content": "done"}]
        prep = {"cut": len(old), "prefix_fp": bg.fingerprint(old), "text": "S"}
        before = bg.apply(msgs, dict(prep, carry_tools=True))
        self.assertEqual(before[1]["content"], [ADD("jira"), REMOVE("jira")])
        now = bg.apply(msgs, dict(prep, carry_tools=bg.NET))
        self.assertEqual([m["role"] for m in now], ["user", "assistant"], "nothing to carry")


if __name__ == "__main__":
    unittest.main()
