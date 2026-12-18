"""Counting the requests the live audit missed (2026-12-18).

The live audit counts each changed request while its login is in flight. Where it could not
(a refusal that kept a coworker's audit off for weeks: 0 of 1,620 requests counted; a full
queue; a pause), the bill priced those requests from bytes, which overstates the saving
(signatures are many bytes and few tokens). The vault still holds each request's original body
for `vault_keep_days`, and what TokenSaver sent is a deterministic function of that body and of
what the request's record says was in force: the passes left off and, for a trimmed request,
the trim with its alias plan (stored at commit since 2026-12-18, `TRIM_KIND`). So it can be
built again and counted.

A rebuild counts only if it comes out exactly as long as what was sent (`bytes_out`), the key
the bill matches counts on, so a wrong rebuild can never be paired with another request.
Anything else is skipped and recorded once (`SKIP_KIND`), never retried. Measured here before
building it: 803 of 870 untrimmed requests rebuilt exactly; the other 67 were 1 byte off (the
ledger replayed bytes an older pass made), and are skipped.

The audit worker runs these right after a live job, on that job's login (still in flight;
nothing is stored), only with spare budget: no live job waiting, rate-limit headroom, the
daily cap shared, `MAX_PER_JOB` per live job. Newest first: old bodies are pruned first.
"""

from __future__ import annotations

import json
import time

from . import background, passes, vault

MAX_PER_JOB = 2
REFRESH_S = 3600            # candidates are listed again at most hourly (one vault scan)
TRIM_KIND = "bg_trim_applied"
SKIP_KIND = "backfill_skipped"

_ids: list[int] = []        # candidate event ids, newest last (popped from the end)
_loaded = 0.0
_tried: set[int] = set()    # tried by this process (a pruned or failed one is not listed again)


def _query(sql: str, args: tuple = ()) -> list:
    conn = vault._connect()
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def candidates() -> list[int]:
    """Main requests TokenSaver changed, body still stored, with no count and not skipped
    before. Oldest first."""
    audited = {(s, bi, bo) for s, bi, bo in _query(
        "SELECT session_id, json_extract(meta, '$.bytes_in'), json_extract(meta, '$.bytes_out') "
        "FROM events WHERE kind='token_audit'")}
    skipped = {i for (i,) in _query(
        "SELECT json_extract(meta, '$.event_id') FROM events WHERE kind=?", (SKIP_KIND,))}
    rows = _query(
        "SELECT id, session_id, json_extract(meta, '$.rewrite.bytes_in'), "
        "json_extract(meta, '$.rewrite.bytes_out'), json_extract(meta, '$.path') FROM events "
        "WHERE kind='api_request' AND (inline IS NULL OR inline != ?) "
        "AND json_extract(meta, '$.status') = 200 AND json_extract(meta, '$.request_class') = 'main' "
        "AND json_extract(meta, '$.rewrite.bytes_in') != json_extract(meta, '$.rewrite.bytes_out') "
        "ORDER BY id", (vault.PRUNED,))
    return [i for i, s, bi, bo, path in rows
            if (s, bi, bo) not in audited and i not in skipped and i not in _tried
            and (path or "").split("?")[0] == "/v1/messages"]


def _applied(session: str, cut, made) -> dict | None:
    """The trim in force for a request (`TRIM_KIND`, recorded at commit), or None."""
    for rid, in _query("SELECT id FROM events WHERE kind=? AND session_id=? ORDER BY id DESC",
                       (TRIM_KIND, session)):
        m = vault.read_meta(rid)
        if m.get("cut") == cut and m.get("made") == made:
            got = vault.read(rid)
            try:
                return json.loads(got[1]) if got else None
            except ValueError:
                return None
    return None


def _raw_until(session: str, rid: int, rw: dict) -> int:
    """How many leading messages this request sent raw: the furthest a request of the same
    session and trim epoch, up to this one, adopted (`replayed` + `adopted`)."""
    n = 0
    for cut, made, replayed, adopted in _query(
            "SELECT json_extract(meta, '$.rewrite.bg_cut'), json_extract(meta, '$.rewrite.bg_made'), "
            "json_extract(meta, '$.rewrite.replayed'), json_extract(meta, '$.rewrite.adopted') FROM events "
            "WHERE kind='api_request' AND session_id=? AND id<=? "
            "AND json_extract(meta, '$.rewrite.adopted') IS NOT NULL", (session, rid)):
        if (cut, made) == (rw.get("bg_cut"), rw.get("bg_made")):
            n = max(n, int(replayed or 0) + int(adopted or 0))
    return n


def rebuild(rid: int) -> tuple[dict | None, str]:
    """(an audit job for this request, "") or (None, why it can't be counted)."""
    m = vault.read_meta(rid)
    rw = m.get("rewrite") if isinstance(m.get("rewrite"), dict) else {}
    got = vault.read(rid)
    if not got or got[1] == vault.PRUNED:
        return None, "body pruned"
    ev, text = got
    body = text.encode("utf-8")
    if len(body) != rw.get("bytes_in"):
        return None, "stored body differs from what Claude Code sent"
    req = json.loads(body)
    msgs = req.get("messages")
    if not isinstance(msgs, list):
        return None, "no messages"
    aliases = "off"
    if rw.get("bg_cut") is not None:
        applied = _applied(ev.session_id, rw.get("bg_cut"), rw.get("bg_made"))
        if not applied:
            return None, "trim not stored (applied before 2026-12-18)"
        out = background.apply(msgs, applied)
        if out is None:
            return None, "trim does not apply"
        tools = background.undefer(req.get("tools"), background.loaded_tools(msgs[:int(applied["cut"])]))
        if tools is not None:
            req["tools"] = tools
        msgs = out
        if rw.get("aliases") == "plan":
            aliases = applied.get("alias_plan")
    elif rw.get("aliases") == "plan":
        aliases = None
    if not aliases:
        return None, "alias plan not stored"
    out = passes.rewrite_messages(msgs, aliases=aliases, exclude=tuple(rw.get("passes_off") or ()))
    # A session the proxy first saw with history already cached sent that history as Claude
    # Code did (`proxy._adopt_reason`), and the ledger replays it so for the rest of the epoch.
    for i in range(min(_raw_until(ev.session_id, rid, rw), len(out))):
        out[i] = msgs[i]
    req["messages"] = out
    sent = json.dumps(req, ensure_ascii=False, separators=(",", ":")).encode()
    if len(sent) != rw.get("bytes_out"):
        return None, f"rebuilt {len(sent) - int(rw.get('bytes_out') or 0):+,} bytes from what was sent"
    return {"t": time.time(), "path": m.get("path") or "/v1/messages", "session": ev.session_id,
            "body": body, "sent": sent, "usage": m.get("usage"), "why": "backfill",
            "rstats": rw, "base": None, "backfill": rid}, ""


def skip(rid: int, why: str) -> None:
    vault.record(SKIP_KIND, tool="proxy", index=False, summary=f"not counted later: {why}",
                 meta={"event_id": rid, "why": why})


def next_job() -> dict | None:
    """The newest candidate that rebuilds exactly, as an audit job (headers not set), or None.
    Never raises."""
    global _ids, _loaded
    try:
        if time.time() - _loaded > REFRESH_S:
            _ids, _loaded = candidates(), time.time()
        while _ids:
            rid = _ids.pop()
            _tried.add(rid)
            try:
                job, why = rebuild(rid)
            except Exception as exc:
                job, why = None, f"{type(exc).__name__}"
            if job is not None:
                return job
            skip(rid, why)
    except Exception:
        pass
    return None
