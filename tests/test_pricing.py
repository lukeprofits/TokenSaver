"""Price rows and name resolution."""

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import unittest

from tokensaver import pricing


class ResolveTest(unittest.TestCase):
    def test_fable_5_2_has_its_own_row(self):
        r = pricing.resolve("claude-fable-5-2")
        self.assertEqual((r.model_id, r.price.read, r.assumed), ("claude-fable-5-2", 0.20, False))

    def test_version_suffix_is_not_a_date(self):
        # A short numeric tail is a version, not a dated snapshot of the model before it.
        r = pricing.resolve("claude-opus-5-6")
        self.assertTrue(r.assumed)
        self.assertNotEqual(r.model_id, "claude-opus-5")

    def test_dated_snapshot(self):
        r = pricing.resolve("claude-haiku-4-5-20251001")
        self.assertEqual((r.model_id, r.assumed), ("claude-haiku-4-5", False))

    def test_haiku_5_5_priced_at_upper_tier_and_says_so(self):
        for name in ("claude-haiku-5-5", "claude-haiku-5-5-20261007"):
            r = pricing.resolve(name)
            self.assertEqual(r.price.inp, 0.50, name)
            self.assertTrue(r.assumed, name)
            self.assertIn("100K", r.reason)

    def test_unknown_family_member_overstates(self):
        r = pricing.resolve("claude-fable-6")
        self.assertTrue(r.assumed)
        self.assertEqual((r.price.inp, r.price.read), (10.0, 1.00), "the dearest read too")

    def test_known_rows_unchanged_by_the_tie_break(self):
        for name in ("claude-opus-5-5", "claude-fable-5-1", "claude-sonnet-5-5", "claude-haiku-4-5"):
            self.assertEqual(pricing.resolve(name).price, pricing.PRICES[name])


if __name__ == "__main__":
    unittest.main()
