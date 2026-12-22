"""Rebuilding the API history from a transcript: parallel tool calls stay one reply."""

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import json
import tempfile
import unittest
from pathlib import Path

from tokensaver import transcripts


def rec(role, content, mid=None, usage=False):
    msg = {"role": role, "content": content}
    if mid:
        msg["id"] = mid
    if usage:
        msg["usage"] = {"input_tokens": 3, "cache_read_input_tokens": 100, "output_tokens": 5}
        msg["model"] = "claude-opus-5-5"
    return {"type": role, "message": msg, "timestamp": "2026-10-27T10:00:00Z"}


def call(i):
    return [{"type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {"command": f"echo {i}"}}]


def result(i):
    return [{"type": "tool_result", "tool_use_id": f"t{i}", "content": str(i)}]


class ParallelToolsTest(unittest.TestCase):
    def history(self, records):
        p = Path(tempfile.mkdtemp()) / "s.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in records))
        return transcripts.api_history(p)

    def test_results_written_mid_reply_follow_the_whole_reply(self):
        # Claude Code's file order for one reply with three tool calls (measured):
        # call 1, call 2, result 1, call 3, result 2, result 3.
        msgs, entries = self.history([
            rec("user", "run three things"),
            rec("assistant", call(1), "msg_a", usage=True), rec("assistant", call(2), "msg_a"),
            rec("user", result(1)), rec("assistant", call(3), "msg_a"),
            rec("user", result(2)), rec("user", result(3)),
            rec("assistant", [{"type": "text", "text": "done"}], "msg_b", usage=True),
        ])
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user", "assistant"])
        self.assertEqual([b["id"] for b in msgs[1]["content"]], ["t1", "t2", "t3"])
        self.assertEqual([b["tool_use_id"] for b in msgs[2]["content"]], ["t1", "t2", "t3"])
        self.assertEqual([e[0] for e in entries], [1, 3], "each request still sends what came before it")
        self.assertTrue(all(set(m) == {"role", "content"} for m in msgs), "no bookkeeping field may reach the API")

    def test_a_new_reply_after_results_is_not_merged_back(self):
        msgs, _ = self.history([
            rec("user", "go"), rec("assistant", call(1), "msg_a", usage=True), rec("user", result(1)),
            rec("assistant", call(2), "msg_b", usage=True), rec("user", result(2)),
        ])
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user", "assistant", "user"])

    def test_user_text_between_keeps_the_old_order(self):
        msgs, _ = self.history([
            rec("user", "go"), rec("assistant", call(1), "msg_a", usage=True),
            rec("user", [{"type": "text", "text": "wait"}]), rec("assistant", call(2), "msg_a"),
        ])
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user", "assistant"])


def note(typ, *parts, role="system", **attachment):
    """A Claude Code note as its transcript keeps it (2.1.287): the text it sent, `rendered`."""
    return {"type": "attachment", "attachment": dict(type=typ, **attachment), "renderedRole": role,
            "rendered": [{"content": f"<system-reminder>\n{p}\n</system-reminder>"} for p in parts],
            "timestamp": "2026-10-27T10:00:00Z"}


class NotesTest(unittest.TestCase):
    """Claude Code sends its own notes (agent messages, restored file views, dates) as system
    messages its transcript keeps as `rendered` attachments (2026-12-21: the replay missed up to
    360K characters of them in one session)."""

    history = ParallelToolsTest.history

    def test_a_note_is_sent_after_the_user_turn_before_the_reply(self):
        msgs, entries = self.history([
            rec("user", "go"), note("date", "Today's date is 2026-12-21."),
            rec("assistant", [{"type": "text", "text": "ok"}], mid="a1", usage=True)])
        self.assertEqual([m["role"] for m in msgs], ["user", "system", "assistant"])
        self.assertEqual(msgs[1]["content"], [{"type": "text", "text": "Today's date is 2026-12-21."}])
        self.assertEqual(transcripts.request_messages(msgs, entries[0])[-1]["role"], "system",
                         "the request counts the note sent with it")

    def test_a_note_during_a_tool_call_goes_after_its_result(self):
        msgs, _ = self.history([
            rec("user", "go"), rec("assistant", call(1), mid="a1", usage=True),
            note("queued_command", "Another Claude session sent a message", commandMode="prompt"),
            rec("user", result(1)), rec("assistant", [{"type": "text", "text": "done"}], mid="a2", usage=True)])
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user", "system", "assistant"])
        self.assertEqual(msgs[2]["content"], result(1), "the tool result still leads its turn")

    def test_a_file_view_unwraps_each_part_and_a_user_note_keeps_its_wrapper(self):
        msgs, _ = self.history([
            rec("user", "go"), note("file", "Called the Read tool", "Result of calling the Read tool"),
            note("instructions", "Codebase and user instructions", role="user"),
            rec("assistant", [{"type": "text", "text": "ok"}], mid="a1", usage=True)])
        self.assertEqual(msgs[1]["content"], [{"type": "text", "text": "Called the Read tool\nResult of calling the Read tool"}])
        self.assertEqual(msgs[0]["content"][-1]["text"],
                         "<system-reminder>\nCodebase and user instructions\n</system-reminder>")

    def test_unmeasured_and_unsent_notes_stay_out(self):
        msgs, _ = self.history([
            rec("user", "go"), note("total_tokens_reminder", "15000000 tokens left"),
            note("queued_command", "background task done", commandMode="task-notification"),
            rec("assistant", [{"type": "text", "text": "ok"}], mid="a1", usage=True)])
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])

    def test_notes_before_a_compaction_belong_to_the_old_history(self):
        msgs, entries = self.history([
            rec("user", "go"), rec("assistant", [{"type": "text", "text": "ok"}], mid="a1", usage=True),
            note("date", "old"), {"type": "system", "subtype": "compact_boundary"},
            rec("user", "summary"), note("file", "restored view"),
            rec("assistant", [{"type": "text", "text": "next"}], mid="a2", usage=True)])
        new = transcripts.request_messages(msgs, entries[1])
        self.assertEqual([m["role"] for m in new], ["user", "system"])
        self.assertNotIn("old", json.dumps(msgs))

    def test_exit_plan_mode_is_counted_as_sent(self):
        plan = {"type": "tool_use", "id": "p1", "name": "ExitPlanMode",
                "input": {"plan": "x" * 5000, "planFilePath": "/p.md"}}
        older = dict(plan, id="p2", input={"plan": "the plan was the input"})
        msgs, _ = self.history([rec("user", "go"), rec("assistant", [plan], mid="a1", usage=True),
                                rec("user", [{"type": "tool_result", "tool_use_id": "p1", "content": "ok"}]),
                                rec("assistant", [older], mid="a2", usage=True)])
        self.assertEqual(msgs[1]["content"][0]["input"], {})
        self.assertEqual(msgs[3]["content"][0]["input"], {"plan": "the plan was the input"})


class NotesCountableTest(unittest.TestCase):
    def test_a_placed_note_is_counted_as_a_system_message_and_a_misplaced_one_as_text(self):
        from tokensaver import benchmark
        good = [{"role": "user", "content": "go"}, {"role": "system", "content": [{"type": "text", "text": "n"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}]
        out, rep = benchmark.countable(good)
        self.assertEqual([m["role"] for m in out], ["user", "system", "assistant"])
        self.assertNotIn("notes_as_text", rep)
        bad = [good[0], good[2], good[1], {"role": "user", "content": "again"}]
        out, rep = benchmark.countable(bad)
        self.assertEqual([m["role"] for m in out], ["user", "assistant", "user"])
        self.assertEqual(rep["notes_as_text"], 1)

    def test_a_note_before_an_interrupted_reply_is_placed_after_the_repairs(self):
        # 2026-12-21: the reply held only thinking; the repair dropped it and left the note before
        # the next user turn, and every later count in that history was refused.
        from tokensaver import benchmark
        msgs = [{"role": "assistant", "content": call(1)}, {"role": "user", "content": result(1)},
                {"role": "system", "content": [{"type": "text", "text": "agent message"}]},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": "s"}]},
                {"role": "user", "content": "go on"}]
        out, rep = benchmark.countable([{"role": "user", "content": "go"}] + msgs)
        self.assertEqual([m["role"] for m in out], ["user", "assistant", "user"])
        self.assertEqual(rep["notes_as_text"], 1)
        self.assertEqual(out[2]["content"][0]["type"], "tool_result", "the tool result still leads")
        self.assertIn("agent message", json.dumps(out[2]))

    def test_a_model_without_system_messages_gets_each_note_as_wrapped_user_text(self):
        from tokensaver import benchmark
        good = [{"role": "user", "content": "go"}, {"role": "system", "content": [{"type": "text", "text": "n"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}]
        out, _ = benchmark.countable(good, system_ok=False)
        self.assertEqual([m["role"] for m in out], ["user", "assistant"])
        self.assertEqual(out[0]["content"][-1]["text"], "<system-reminder>\nn\n</system-reminder>")


class NotesCounterTest(unittest.TestCase):
    """The counter learns from Anthropic's own refusals; no list of model names."""

    def counter(self, refuse):
        from tokensaver import benchmark
        c = benchmark.Counter({"x-api-key": "k"}, rate_per_s=1000, sleep=lambda s: None)
        sent = []

        def count_body(body, beta=None, budget=None):
            sent.append(body["messages"])
            why = refuse(body)
            return (None, why) if why else (10, "")
        c.count_body = count_body
        return c, sent

    msgs = [{"role": "user", "content": "go"}, {"role": "system", "content": [{"type": "text", "text": "n"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}]

    def test_a_model_that_refuses_system_messages_is_remembered(self):
        has = lambda ms: any(m["role"] == "system" for m in ms)                   # noqa: E731
        c, sent = self.counter(lambda b: "400 role 'system' is not supported on this model"
                               if "haiku" in b["model"] and has(b["messages"]) else "")
        self.assertEqual(c("claude-haiku-4-5-20251001", self.msgs), 10)
        self.assertEqual(c("claude-haiku-4-5-20251001", self.msgs), 10)
        self.assertEqual((len(sent), c.failed), (3, 0), "one refusal, then none")
        self.assertEqual(c("claude-opus-5-5", self.msgs), 10)
        self.assertTrue(has(sent[-1]), "other models keep their system messages")

    def test_a_refused_note_is_retried_as_text(self):
        msg = "400 messages.1: role 'system' must precede an 'assistant' message or end the array"
        c, sent = self.counter(lambda b: msg if any(m["role"] == "system" for m in b["messages"]) else "")
        self.assertEqual(c("claude-opus-5-5", self.msgs), 10)
        self.assertEqual(c.failed, 0)
        self.assertEqual([m["role"] for m in sent[-1]], ["user", "assistant"])


if __name__ == "__main__":
    unittest.main()
