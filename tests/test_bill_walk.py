"""bill.walk: the other side is the real bill with only the difference priced."""

from __future__ import annotations

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import unittest

from tokensaver import bill
from tokensaver.pricing import price_for

P = price_for("claude-opus-5-5")


def step(t, rd, w, other=None, inp=2, out=100, **kw):
    size = inp + rd + w
    return bill.Step(P, inp, rd, w, out, float(t), "1h", size if other is None else other, **kw)


def cost(rd, w, inp=2, out=100):
    return (inp * P.inp + rd * P.read + w * P.write_1h + out * P.out) / 1e6


class WalkTest(unittest.TestCase):
    def test_equal_sizes_give_the_bill_exactly(self):
        # warm turns, a Claude Code miss, an expired gap, a read above the previous size
        st = [step(0, 0, 100_000), step(30, 100_000, 2_000), step(60, 25_000, 80_000),
              step(5000, 25_000, 85_000), step(5030, 111_000, 1_500)]
        real, other = bill.walk(st)
        self.assertAlmostEqual(real, other, places=9)

    def test_plain_reads_the_difference_where_the_real_request_read(self):
        # TokenSaver sent 40K less on a warm turn: plain reads 40K more
        st = [step(0, 0, 100_000, other=140_000), step(30, 100_000, 2_000, other=142_000)]
        real, other = bill.walk(st)
        # turn 1 writes 39,998 more (140,000 vs 100,002 sent); turn 2 reads those 39,998 more
        self.assertAlmostEqual(other - real, 39_998 * (P.write_1h + P.read) / 1e6, places=9)

    def test_a_trim_rewrite_is_a_read_for_plain(self):
        # turn 2: TokenSaver's trim rewrote 60K; plain would have read its cache (warm)
        st = [step(0, 0, 200_000), step(30, 25_000, 35_000, other=202_000, anchor_rebuild=True)]
        real, other = bill.walk(st)
        # plain reads everything turn 1 cached (200,002) and writes only its own growth
        self.assertAlmostEqual(other, cost(0, 200_000) + cost(200_002, 202_000 - 200_002 - 2), places=9)
        self.assertLess(other, real + cost(200_002, 0))

    def test_a_bumped_break_is_a_miss_for_plain_only(self):
        st = [step(0, 0, 100_000), step(5000, 100_000, 500, anchor_bumped=True)]
        real, other = bill.walk(st)
        misses = [0]          # no shared-prefix read observed: plain rewrites it all
        self.assertAlmostEqual(other, cost(0, 100_000) + cost(misses[0], 100_500), places=6)
        unbumped = [step(0, 0, 100_000), step(5000, 100_000, 500)]
        self.assertAlmostEqual(*bill.walk(unbumped), places=9)

    def test_the_other_sides_own_trim_reads_only_the_shared_part(self):
        st = [step(0, 25_000, 175_000), step(30, 200_000, 1_000, other=120_000, other_rebuild=True)]
        _, other = bill.walk(st)
        self.assertAlmostEqual(other, cost(25_000, 175_000) + cost(25_000, 120_000 - 25_000 - 2), places=6)


if __name__ == "__main__":
    unittest.main()
