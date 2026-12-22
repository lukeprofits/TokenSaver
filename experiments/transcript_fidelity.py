"""How faithfully the transcript rebuilds what Claude Code sent: the benchmark replays a
session from its transcript (`transcripts.api_history`), so a history that differs from the
real request is replay error.

The proxy stores each request's original body for `vault_keep_days`. Each stored main request
is matched to its transcript request by usage (as the benchmark does), and the rebuilt
history's size is compared with the body's messages, in characters. Shown with Claude Code's
notes and the ExitPlanMode fix (today) and without them (before 2026-12-21).

Pass: median 99-101%, p5 >= 95%, p95 <= 105% (fixed before the first run). Exit 1 if not.

Local, free. Usage: python3 experiments/transcript_fidelity.py [per_session]
"""
import json
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokensaver import transcripts, vault  # noqa: E402

DUMP = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"))   # noqa: E731


def _rows(session: str) -> list:
    conn = vault._connect()
    try:
        return conn.execute(
            "SELECT id, json_extract(meta, '$.usage.cache_read_input_tokens'), "
            "json_extract(meta, '$.usage.cache_creation_input_tokens'), "
            "json_extract(meta, '$.usage.output_tokens'), inline FROM events "
            "WHERE kind='api_request' AND session_id=? AND json_extract(meta, '$.status')=200 "
            "AND json_extract(meta, '$.request_class')='main' ORDER BY id", (session,)).fetchall()
    finally:
        conn.close()


def _sessions() -> list:
    conn = vault._connect()
    try:
        return [s for (s,) in conn.execute(
            "SELECT DISTINCT session_id FROM events WHERE kind='api_request' "
            "AND (inline IS NULL OR inline != ?) AND json_extract(meta, '$.request_class')='main'",
            (vault.PRUNED,)) if s]
    finally:
        conn.close()


def ratios(path: Path, rows: list, per_session: int) -> list:
    """(rebuilt chars / sent chars) for up to `per_session` stored requests, evenly spaced."""
    messages, entries = transcripts.api_history(path, {})
    by_usage: dict = {}
    for rid, rd, w, out, inline in rows:
        by_usage.setdefault((int(rd or 0), int(w or 0), int(out or 0)), []).append((rid, inline))
    pairs = []
    for e in entries:
        r = e[1]
        hits = by_usage.get((r.read, r.write, r.out))
        if hits:
            rid, inline = hits.pop(0)
            if inline != vault.PRUNED:
                pairs.append((rid, e))
    step = max(1, len(pairs) // per_session)
    out = []
    for rid, e in pairs[::step]:
        got = vault.read(rid)
        if not got or got[1] == vault.PRUNED:
            continue
        sent = [m for m in json.loads(got[1]).get("messages") or []
                if not (m.get("role") == "system" and not m.get("content"))]   # the effort-only one
        n = len(DUMP(sent))
        if n:
            out.append(len(DUMP(transcripts.request_messages(messages, e))) / n)
    return out


def _pct(xs: list, q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main() -> int:
    per = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    now, before = [], []
    for sid in _sessions():
        path = next(transcripts.DEFAULT_ROOT.glob(f"*/{sid}.jsonl"), None)
        if path is None:
            continue
        rows = _rows(sid)
        a = ratios(path, rows, per)
        with mock.patch.object(transcripts, "NOTE_TYPES", set()), \
                mock.patch.object(transcripts, "_as_sent", lambda b: b):
            b = ratios(path, rows, per)
        if a:
            print(f"  {sid[:8]}  {len(a):3} requests  today median {_pct(a, 0.5):6.1%}   "
                  f"before {_pct(b, 0.5):6.1%}")
        now += a
        before += b
    if not now:
        print("no stored requests to compare")
        return 0
    for name, xs in (("before", before), ("today", now)):
        print(f"{name:7} {len(xs):5} requests: median {_pct(xs, 0.5):.1%}, p5 {_pct(xs, 0.05):.1%}, "
              f"p95 {_pct(xs, 0.95):.1%}")
    ok = 0.99 <= _pct(now, 0.5) <= 1.01 and _pct(now, 0.05) >= 0.95 and _pct(now, 0.95) <= 1.05
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
