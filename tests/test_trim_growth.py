"""A trim must not grow the request it replaces (2026-12-16: one did, by ~31K tokens a request
for 102 requests): the decision counts what it can, the estimate prices images by pixels, the
index carries no base64, and the bill shows a growth as a cost."""

from __future__ import annotations

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import json
import unittest
import uuid
from unittest import mock

from tokensaver import audit, background as bg, bill, proxy, vault

SIG = "EqQBCkYIBxgCKkA3RbBThXaeVvLjizaJ4Wpc0NQ2OM4iAtwYj4qhGEAlZr3WeGSlzAqu" * 30
IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                     "data": "iVBORw0KGgoAAAANSUhEUgAAB4AAAAQ4CAYAAADo08FDAAAAAXNSR0IArs4c6QAAIABJREFUeF7s" * 2_700}}


def _turn(i, extra=None):
    """A developer turn, Claude's thinking and a tool call, its result, Claude's answer."""
    return [
        {"role": "user", "content": [{"type": "text", "text": f"look at EventingKafkaITBase.java step {i}\nMR {i}"}]
         + ([extra] if extra else [])},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": f"check bg_cut in module_{i}", "signature": SIG},
            {"type": "tool_use", "id": f"toolu_01AbCdEfGh{i:04d}", "name": "Read",
             "input": {"file_path": f"/src/module_{i}.py", "id": "JIRA-4242"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"toolu_01AbCdEfGh{i:04d}",
                                      "content": "commit b9c0c2d0 ok\n" * 400}]},
        {"role": "assistant", "content": [{"type": "text", "text": f"module_{i} is fine"}]},
    ]


class IndexTest(unittest.TestCase):
    def test_no_base64_signatures_or_glued_words(self):
        old = _turn(1, IMAGE) + _turn(2)
        idx = bg.index(old, [])
        ids = set(idx.split(", "))
        for good in ("EventingKafkaITBase.java", "bg_cut", "module_1", "/src/module_2.py", "b9c0c2d0", "JIRA"):
            self.assertTrue(any(good in x for x in ids), (good, idx[:500]))
        self.assertNotIn("nMR", ids, "a newline glued to the next word")
        for bad in ("RbBThXaeVvLjizaJ4Wpc0NQ2OM4iAtwYj4qhGEAlZr3WeGSlzAqu", "iVBORw0KGgo", "toolu_01AbCdEfGh0001"):
            self.assertFalse(any(bad in x for x in ids), (bad, idx[:500]))
        self.assertLess(len(idx), 400, idx)


class SizeTest(unittest.TestCase):
    def test_an_image_is_priced_by_pixels_not_characters(self):
        with_img = bg.size_tokens([{"role": "user", "content": [{"type": "text", "text": "hi"}, IMAGE]}])
        without = bg.size_tokens([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
        self.assertGreater(len(IMAGE["source"]["data"]), 200_000)
        self.assertAlmostEqual(with_img - without, bg.IMAGE_TOKENS, delta=50)

    def test_an_image_inside_a_tool_result_too(self):
        msg = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [IMAGE]}]}
        self.assertLess(bg.size_tokens([msg]), bg.IMAGE_TOKENS + 100)


class CountCopyTest(unittest.TestCase):
    def test_an_effort_only_system_message_is_left_out(self):
        body = {"model": "claude-opus-5-5", "messages": [
            {"role": "user", "content": "hi"},
            {"role": "system", "content": [], "output_config": {"effort": "medium"}},
            {"role": "system", "content": [{"type": "text", "text": "a task finished"}]},
            {"role": "assistant", "content": "ok"}]}
        got = audit.count_copy(body)["messages"]
        self.assertEqual([m["role"] for m in got], ["user", "system", "assistant"])
        self.assertEqual(got[1]["content"][0]["text"], "a task finished")


class DecideTest(unittest.TestCase):
    def test_no_count_of_now_uses_the_last_billed_size(self):
        """"now" refused, the trimmed body counted bigger than the session was last billed at:
        not applied, even though the estimate says it repays (before: applied on the estimate)."""
        session = str(uuid.uuid4())
        messages = [m for i in range(30) for m in _turn(i)] + [{"role": "user", "content": "next"}]
        pending = bg.prepare(messages)
        self.assertIsNotNone(pending)
        proxy._bg_save(session, {"pending": dict(pending, payback_requests=10)})
        proxy._LIVE[session] = {"sent_tokens": 40_000}
        request = {"model": "claude-opus-5-5", "max_tokens": 100, "messages": messages}

        def counts(bodies, headers, path):
            proxy._COUNT_WHY.update({"now": "400 messages.1: system content must contain at least one block"})
            return {"off": 50_000}
        try:
            with mock.patch.object(proxy, "_count_all", counts):
                d = proxy._decide(session, request, messages, False, {}, "/v1/messages")
        finally:
            proxy._LIVE.pop(session, None)
        self.assertFalse(d["apply"], d)
        self.assertIn("50,000 tokens with it vs 40,000 without", d["info"]["bg_why"])
        self.assertEqual(d["info"]["bg_counts"], {"off": 50_000}, "what was really counted")


class BillTest(unittest.TestCase):
    def test_a_trim_that_sends_more_is_a_cost(self):
        sid = str(uuid.uuid4())
        for _ in range(3):
            u = {"input_tokens": 2, "cache_read_input_tokens": 100_000, "output_tokens": 5,
                 "cache_creation_input_tokens": 1_000, "cache_creation": {"ephemeral_1h_input_tokens": 1_000}}
            vault.record("api_request", tool="proxy", session_id=sid, index=False, meta={
                "status": 200, "path": "/v1/messages", "model": "claude-opus-5-5", "request_class": "main",
                "rewrite": {"bytes_in": 500_000, "bytes_out": 400_000, "bg_cut": 24, "bg_made": 1.0}, "usage": u})
        vault.record("token_audit", tool="proxy", session_id=sid, index=False, meta={
            "method": "no_thinking", "bytes_in": 500_000, "bytes_out": 400_000,
            "tokens_original": 70_000, "tokens_sent": 101_002})
        b = bill.compute(session_prefix=sid)
        self.assertLess(b.plain, b.real, "plain Claude Code would have sent 31,002 fewer tokens")
        self.assertTrue(all(r["plain"] < r["sent"] for r in b.sessions[sid]["main"]))


if __name__ == "__main__":
    unittest.main()
