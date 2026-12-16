"""The live audit never turns itself off: a refused login is skipped, refusals pause and end."""

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import json
import time
import unittest

from tokensaver import audit, config, vault


def job(cred="Bearer a", session="s"):
    return {"session": session, "headers": {"authorization": cred}, "t": time.time()}


class RefusalTest(unittest.TestCase):
    def setUp(self):
        self.saved = dict(audit._state)
        audit._state.update(disabled=None, pause_until=0.0, backoff=0.0, refused_run=0, pause_why=None)
        audit._bad_auth.clear()
        config.set_value("audit", "on")

    def tearDown(self):
        config.unset("audit", "user")
        audit._state.clear()
        audit._state.update(self.saved)
        audit._bad_auth.clear()

    def test_a_401_skips_that_login_and_a_new_one_counts(self):
        audit._on_error(401, {}, job("Bearer old"))
        self.assertTrue(audit.enabled())
        self.assertTrue(audit._stale_auth(job("Bearer old")), "jobs still holding the refused login")
        self.assertFalse(audit._stale_auth(job("Bearer refreshed")), "Claude Code's new login counts")
        self.assertEqual(audit.paused(), {})

    def test_the_same_login_refused_twice_counts_once(self):
        for _ in range(5):
            audit._on_error(401, {}, job("Bearer old"))
        self.assertEqual(audit.paused(), {}, "one refused login is not three")

    def test_three_different_refused_logins_pause_then_recover(self):
        for i in range(audit.AUTH_REFUSED_RUN):
            audit._on_error(401, {}, job(f"Bearer {i}"))
        p = audit.paused()
        self.assertTrue(p, "repeated refusals pause")
        self.assertAlmostEqual(p["until"] - time.time(), audit.BACKOFF[0], delta=5)
        self.assertTrue(audit.enabled(), "paused, never off")
        audit._state["pause_until"] = time.time() - 1
        self.assertEqual(audit.paused(), {}, "and the pause ends")

    def test_400_and_403_pause_longer_and_end(self):
        for code in (400, 403):
            audit._state.update(pause_until=0.0, backoff=0.0)
            audit._on_error(code, {}, job())
            self.assertAlmostEqual(audit.paused()["until"] - time.time(), audit.BACKOFF_REFUSED[0], delta=5)
            self.assertIsNone(audit._state["disabled"])

    def test_pauses_double_up_to_a_day(self):
        for _ in range(12):
            audit._on_error(403, {}, job())
        self.assertLessEqual(audit._state["backoff"], audit.BACKOFF_REFUSED[1])
        self.assertEqual(audit._state["backoff"], audit.BACKOFF_REFUSED[1])

    def test_the_credential_is_never_written(self):
        secret = "Bearer sk-ant-SECRET-never-on-disk"
        for i in range(audit.AUTH_REFUSED_RUN):
            audit._on_error(401, {}, job(secret + str(i)))
        blob = json.dumps(audit._state, default=str) + json.dumps(config.load(), default=str)
        try:
            import sqlite3
            c = sqlite3.connect(vault.DB_PATH)
            blob += json.dumps(c.execute("select summary, meta from events where kind='token_audit_error'")
                               .fetchall())
            c.close()
        except Exception:
            pass
        self.assertNotIn("SECRET", blob)

    def test_describe(self):
        self.assertEqual(audit.describe({"on": True}), "on")
        self.assertIn("off (your setting", audit.describe({"on": False}))
        line = audit.describe({"on": True, "paused": {"until": time.time() + 600, "why": "count_tokens returned 403"}})
        self.assertIn("paused (count_tokens returned 403)", line)
        self.assertIn("10 min", line)
        self.assertIn("restarts", audit.describe({"on": True, "disabled": "count_tokens returned 401"}))


if __name__ == "__main__":
    unittest.main()
