"""A few lost token counts stay a few. 2026-12-23: a laptop closed for 12 minutes lost two counts,
the benchmark then skipped 470 samples in two minutes, guessed their sizes (0 for whole
histories) and its replay check judged the guesses (-5.2%)."""

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import io
import json
import unittest
import urllib.error
from unittest import mock

from tests.test_one_number import COUNT, MODEL, _session
from tokensaver import benchmark

MSG = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]


class Reply(io.BytesIO):
    headers: dict = {}


class Clock:
    """The wall clock and the monotonic one: only the wall clock runs while the machine sleeps."""
    def __init__(self):
        self.wall, self.mono = 1_000_000.0, 500.0

    def run(self, s):
        self.wall += s
        self.mono += s

    def sleep_machine(self, s):
        self.wall += s

    def patched(self):
        return mock.patch.multiple(benchmark.time, time=lambda: self.wall, monotonic=lambda: self.mono)


def counter(clock=None):
    return benchmark.Counter({"x-api-key": "k"}, rate_per_s=1000, sleep=clock.run if clock else lambda s: None)


class BudgetTest(unittest.TestCase):
    def count(self, first):
        """One count whose first try runs `first(clock)` and loses its connection."""
        clock, tries = Clock(), []

        def urlopen(req, timeout=None):
            tries.append(1)
            if len(tries) == 1:
                first(clock)
                raise urllib.error.URLError("connection lost")
            return Reply(b'{"input_tokens": 7}')
        with clock.patched(), mock.patch.object(benchmark.urllib.request, "urlopen", urlopen):
            c = counter(clock)
            return c(MODEL, MSG), c, len(tries)

    def test_a_closed_laptop_is_not_waiting(self):
        n, c, tries = self.count(lambda clock: clock.sleep_machine(745))
        self.assertEqual((n, c.rate_limited, c.gave_up, tries), (7, 0, {}, 2))

    def test_a_hung_first_try_still_gets_one_retry(self):
        n, c, tries = self.count(lambda clock: clock.run(90))          # over the sample's 60 s
        self.assertEqual((n, c.rate_limited, tries), (7, 0, 2))

    def test_a_dead_network_gives_up_and_says_network(self):
        clock = Clock()
        with clock.patched(), mock.patch.object(benchmark.urllib.request, "urlopen",
                                                side_effect=urllib.error.URLError("down")):
            c = counter(clock)
            self.assertIsNone(c(MODEL, MSG))
        self.assertEqual((c.failed, c.rate_limited, c.gave_up), (0, 1, {"network": 1}))
        text = "\n".join(benchmark.rate_limit_warning(c))
        self.assertIn("the network connection failed", text)
        self.assertNotIn("rate limit", text)

    def test_a_rate_limit_is_still_called_one(self):
        c = counter()
        c.count_body = lambda *a, **k: (None, "rate limited (429)")
        c(MODEL, MSG)
        text = "\n".join(benchmark.rate_limit_warning(c))
        self.assertIn("Anthropic's rate limit was busy", text)
        self.assertIn("shared by everyone", text)


class EaseTest(unittest.TestCase):
    def skips(self, c):
        n = 0
        while c.skip_optional():
            n += 1
        return n

    def test_skips_are_counted_and_double_while_counts_keep_failing(self):
        c = counter()
        ok = [False]
        c.count_body = lambda *a, **k: (7, "") if ok[0] else (None, "rate limited (429)")
        self.assertFalse(c.skip_optional())
        got = []
        for _ in range(5):
            benchmark._pair(lambda m: c(MODEL, m), MSG, MSG)             # a pair gives up once
            got.append(self.skips(c))
        self.assertEqual(got, [3, 6, 12, 24, 24])
        ok[0] = True
        c(MODEL, MSG)
        ok[0] = False
        c(MODEL, MSG)
        self.assertEqual(self.skips(c), 3, "a count that worked starts it over")


class Sent:
    """The real counter over a local count; the pair of calls at `lose` gets no answer."""
    def __init__(self, lose=()):
        self.c, self.n = counter(), 0
        self.c.count_body = self.body
        self.lose = set(lose)

    def body(self, body, beta=None, budget=None):
        with self.c.lock:
            self.n += 1
            n = self.n
        return (None, "rate limited (network: URLError)") if n in self.lose else (COUNT(MODEL, body["messages"]), "")


def replay(d, count):
    with mock.patch("tokensaver.keepalive.idle_compact_at", return_value=None):
        return benchmark.replay(d, count, 4, 900, 70, 0.13)


def line(row):
    return "\n".join(benchmark.measured_line([dict(row, live={"requests": 10_000})]))


class LostCountsTest(unittest.TestCase):
    def test_a_normal_run_leaves_nothing_out(self):
        d, _ = _session(compact_at=30)
        chk = replay(d, Sent().c)["replay_check"]
        self.assertEqual((chk["uncounted"], chk["uncounted_tokens"]), (0, 0))
        self.assertLess(abs(chk["bias"]), 0.01, chk)

    def test_one_blip_skips_three_samples_not_the_session(self):
        d, _ = _session(compact_at=30)
        s = Sent(lose=(9, 10))
        row = replay(d, s.c)
        self.assertEqual((s.c.rate_limited, s.c.skipped_busy), (2, 3))
        chk = row["replay_check"]
        self.assertGreater(chk["uncounted"], 0, "the requests between the lost counts are left out")
        self.assertLess(abs(chk["bias"]), 0.01, chk)
        # Negative control: skipping by the clock, which ran through the rest of the session.
        s = Sent(lose=(9, 10))
        s.c.skip_optional = lambda: s.c.rate_limited > 0
        lost = replay(d, s.c)
        self.assertGreater(s.c.skipped_busy, 20)
        text = line(lost)
        self.assertIn("too few token counts", text)
        self.assertIn("run the benchmark again", text)
        self.assertNotIn("Claude Code's own notes", text)

    def test_missing_sizes_follow_the_history(self):
        d, _ = _session(compact_at=30)
        true = replay(d, Sent().c)["replay_plain_tokens"]
        s = Sent(lose=(9, 10))
        s.c.skip_optional = lambda: s.c.rate_limited > 0          # only the needed counts from there
        guessed = replay(d, s.c)["replay_plain_tokens"]
        self.assertLess(abs(guessed / true - 1), 0.03)

    def test_a_history_with_no_count_is_never_zero(self):
        d, _ = _session(compact_at=30, break_at=65)
        true = replay(d, Sent().c)
        lost = Sent()
        real = lost.body

        def second_history_lost(body, beta=None, budget=None):
            first = json.dumps(body["messages"][0])
            return (None, "rate limited (network: URLError)") if "step 30:" in first else real(body)
        lost.c.count_body = second_history_lost
        row = replay(d, lost.c)
        self.assertEqual((row["histories"], row["floored_histories"]), (2, 1))
        # Loose on purpose: COUNT adds 1,000 tokens to every count, which skews a ratio learned
        # from a short history. Read as 0, the second history would be off by more than half.
        self.assertLess(abs(row["replay_plain_tokens"] / true["replay_plain_tokens"] - 1), 0.10)
        self.assertIn("too few token counts", line(row))


if __name__ == "__main__":
    unittest.main()
