"""The benchmark says where its time goes: rate-limit waits are counted and reported, and the
estimate includes the counts that trims and short breaks make."""

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import threading
import time
import unittest
from types import SimpleNamespace

from tokensaver import benchmark


class WaitTest(unittest.TestCase):
    def counter(self):
        slept, said = [], []
        c = benchmark.Counter({"x-api-key": "k"}, sleep=lambda s: slept.append(s))
        c.say = lambda *a, **k: said.append(a[0])
        return c, slept, said

    def test_waits_are_counted_and_said_now_and_then(self):
        c, slept, said = self.counter()
        real = time.time
        clock = [1000.0]
        benchmark.time.time = lambda: clock[0]
        try:
            def sleep(s):
                clock[0] += s
            c.sleep = sleep
            for _ in range(5):
                c._wait(30)
        finally:
            benchmark.time.time = real
        self.assertAlmostEqual(c.waited_s, 150)
        self.assertEqual(len(said), 2, "said after each minute unreported, not on every wait")
        self.assertIn("results are unaffected", said[0])

    def test_parallel_waits_count_wall_time_once(self):
        c = benchmark.Counter({"x-api-key": "k"}, sleep=time.sleep)
        c.say = lambda *a, **k: None
        ts = [threading.Thread(target=c._wait, args=(0.3,)) for _ in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertLess(c.waited_s, 0.5, "two counts waiting side by side are one wait")
        self.assertGreater(c.waited_s, 0.25)


def _data(gaps_min):
    t0 = 2_000_000_000
    reqs, t = [], t0
    for g in [0] + gaps_min:
        t += g * 60
        reqs.append(SimpleNamespace(timestamp=time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(t))))
    return [SimpleNamespace(requests=reqs)]


class EstimateTest(unittest.TestCase):
    def test_counts_trim_decisions_and_short_breaks(self):
        # 8 requests: gaps of 1 min (none), 10 min (short break), 30 min (trim decision).
        data = _data([1, 10, 30, 1, 1, 1, 1])
        samples = 8 * 2 // 8 + 50
        self.assertEqual(benchmark.estimate_calls(data, 8, 15 * 60), samples + 2 + 2)

    def test_no_breaks_is_samples_only(self):
        data = _data([1] * 15)
        self.assertEqual(benchmark.estimate_calls(data, 8, 15 * 60), 16 * 2 // 8 + 50)


class BusyCounter:
    """The diagnostics tests' counter, with a rate limit that is (or is not) busy."""
    def __init__(self, busy):
        from tests.test_trim_diagnostics import COUNT
        self.count, self._busy, self.patient, self.skipped_busy = COUNT, busy, [], 0

    def __call__(self, model, msgs, patient=False, **k):
        self.patient.append(patient)
        return self.count(model, msgs)

    def skip_optional(self):
        return self._busy


class ShortBreakTest(unittest.TestCase):
    def setUp(self):
        from unittest import mock
        from tokensaver import keepalive as ka
        p = mock.patch.object(ka, "idle_compact_at", return_value=None)
        p.start()
        self.addCleanup(p.stop)

    def run_with(self, counter, gaps):
        from tests.test_trim_diagnostics import _session
        return benchmark.replay(_session(gaps, ttl="5m"), counter, 8, 900, 70, 0.264)

    def test_skipped_while_busy_and_said(self):
        r = self.run_with(BusyCounter(True), {30: 8, 32: 8})
        self.assertEqual(r["short_trims"], [])
        self.assertEqual(r["short_skipped"], 2)
        self.assertIn("2 more not priced", "\n".join(benchmark.trims_lines([r], 70, 15)))

    def test_short_breaks_never_wait_the_long_budget(self):
        c = BusyCounter(False)
        r = self.run_with(c, {30: 8, 32: 8})
        self.assertEqual(len(r["short_trims"]), 2)
        self.assertNotIn(True, c.patient, "short-break pricing decides nothing: sample budget")

    def test_trim_decisions_still_wait_the_long_budget(self):
        c = BusyCounter(False)
        self.run_with(c, {30: 20})
        self.assertIn(True, c.patient)

    def test_the_result_does_not_move(self):
        from tests.test_trim_diagnostics import COUNT
        a = self.run_with(COUNT, {30: 8, 45: 90})
        b = self.run_with(BusyCounter(False), {30: 8, 45: 90})
        self.assertEqual((a["plain_cost"], a["ours_cost"]), (b["plain_cost"], b["ours_cost"]))


if __name__ == "__main__":
    unittest.main()
