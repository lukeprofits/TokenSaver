"""The benchmark says how much of its result came from requests past Claude Code's newer
auto-compaction size (2.1.334+: ~367K on 1M-context models)."""

import tests  # noqa: F401  isolation first (tests/__init__.py): fake HOME, guarded commands

import json
import tempfile
import time as _t
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from tokensaver import benchmark, pricing

COUNT = lambda model, msgs, **k: 1000 + len(json.dumps(msgs)) // 4


def _session(reads, model="claude-opus-5-5"):
    d = Path(tempfile.mkdtemp())
    t, rows = _t.mktime((2026, 10, 20, 9, 0, 0, 0, 0, -1)), []
    for i, read in enumerate(reads):
        t += 60
        stamp = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(t))
        rows.append({"type": "user", "timestamp": stamp, "message": {"role": "user", "content": f"step {i}"}})
        rows.append({"type": "assistant", "timestamp": stamp, "message": {
            "id": f"m{i}", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": f"done {i}"}],
            "usage": {"input_tokens": 2, "cache_read_input_tokens": read, "output_tokens": 10,
                      "cache_creation_input_tokens": 100,
                      "cache_creation": {"ephemeral_1h_input_tokens": 100}}}})
    path = d / "s.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return NS(session=NS(path=path, primary_model=model), price=pricing.price_for(model), stem="s")


class AutoCompactLineTest(unittest.TestCase):
    def setUp(self):
        from tokensaver import keepalive as ka
        p = mock.patch.object(ka, "idle_compact_at", return_value=None)
        p.start()
        self.addCleanup(p.stop)

    def test_big_requests_are_split_out(self):
        row = benchmark.replay(_session([200_000] * 10 + [500_000] * 10), COUNT, 8, 900, 70, 0.264)
        over = row["over_auto_compact"]
        self.assertEqual(over["requests"], 10)
        self.assertGreater(over["plain_cost"], 0)
        self.assertLess(over["plain_cost"], row["plain_cost"])
        line = benchmark.auto_compact_line([row])
        self.assertIn("367K", line)
        self.assertIn("10 (", line)

    def test_small_sessions_say_none(self):
        row = benchmark.replay(_session([200_000] * 10), COUNT, 8, 900, 70, 0.264)
        self.assertEqual(row["over_auto_compact"]["requests"], 0)
        self.assertIn("none", benchmark.auto_compact_line([row]))


if __name__ == "__main__":
    unittest.main()
