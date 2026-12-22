"""What proxied sessions really cost, against what plain Claude Code would have.

Token percentages hide the thing that decides the bill: the prompt cache. The
first real trial saved 15.5% of tokens and still cost 37% MORE, because six
side requests and two re-applied compactions rebuilt 0.25-0.56M-token caches.
So the TokenSaver side is the bill itself, priced from each request's usage
(plus keep-alive bumps), and plain Claude Code is that same bill with only the
difference modelled (`walk`):

- size: each request's original size minus its sent size, from the audit's
  count_tokens of both (interpolated between audits of the same trim, or from
  the bytes where there is none);
- caching: plain Claude Code reads and misses where the real request did; it
  differs only where one side rewrites and the other would not (a trim, a
  break keep-alive kept warm).

So the model's own errors (Claude Code's rewrites, TTL edges, misses nobody
explained) appear on both sides and cancel. Measured 2026-12-17: a cost model
pricing both sides from sizes predicted 11% fewer cache writes than were billed
here (9% and 17% on two coworkers' machines), and three methods gave three
different savings for the same sessions.

Every warm cache write over MISS_TOKENS is listed with a cause. Misses with no
known cause are charged to TokenSaver (plain Claude assumed to hit), which
can only understate the saving.

Local: vault reads only, no API calls.
"""

from __future__ import annotations

import calendar
import json
import sqlite3
import time
from dataclasses import dataclass, field

from . import cachettl, vault
from .pricing import price_for

MISS_TOKENS = 50_000
OLD_TRIM_TOKENS = 20_000    # an old audit cutting more content than this had a trim in force
BYTES_TO_TOKENS = 0.70      # measured: tokens saved per byte saved, 272 audited requests


@dataclass
class Miss:
    ts: str
    session: str
    request_class: str
    tokens: int
    dollars: float
    cause: str
    ours: bool


@dataclass
class Bill:
    requests: int = 0
    real: float = 0.0
    plain: float = 0.0
    audited: int = 0
    interpolated: int = 0      # requests whose size difference was interpolated between audits
    bumps: float = 0.0         # keep-alive bumps (on TokenSaver's side)
    write_5m: int = 0          # tokens written at the 5-minute price (none since 2026-10-22)
    misses: list = field(default_factory=list)
    sessions: dict = field(default_factory=dict)   # session -> {"requests", "real", "plain"}

    @property
    def saved(self) -> float:
        return self.plain - self.real


def _t(ts: str) -> float:
    # UTC, exactly (keep-alive bump times are compared with it; mktime would apply DST).
    return float(calendar.timegm(time.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")))


def _cost(p, inp: float, read: float, write: float, out: float, write_5m: float = 0.0) -> float:
    """`write` at the 1h price, `write_5m` of it at the 5-minute price."""
    w5 = min(write_5m, write)
    return (inp * p.inp + read * p.read + (write - w5) * p.write_1h + w5 * p.write_5m
            + out * p.out) / 1e6


@dataclass
class Step:
    """One main request as it was billed (the anchor), and the other side's size there.

    The other side is the counterfactual: plain Claude Code for a session that went through
    TokenSaver, TokenSaver for one that did not. Only where the two sides differ is anything
    modelled; everything else (Claude Code's own cache misses, an expired cache, the TTL's
    edges) is what really happened, on both sides."""
    p: object
    inp: int
    rd: int
    w: int
    out: int
    t: float
    ttl: str | None
    other: int                    # the other side's prompt size here
    w5: int = 0
    anchor_rebuild: bool = False  # the anchor rewrote its cache because of its own side (a trim)
    other_rebuild: bool = False   # the other side rewrites its cache here (its trim)
    anchor_bumped: bool = False   # the anchor's keep-alive bumped its cache during this break
    other_warm: bool = False      # the other side kept its cache warm through this break (bumps)
    other_ttl: str | None = None  # the other side's cache lifetime, when it differs (None: the same)

    @property
    def size(self) -> int:
        return self.inp + self.rd + self.w


def walk(steps: list, only: set | None = None) -> tuple[float, float]:
    """(anchor cost, other cost) of one session's main requests, in order (`only`: the indexes
    to count; the cache walk still sees every request).

    The anchor is priced from its usage, exactly. The other side reads what the anchor read,
    plus or minus the size difference, except where only one side rewrites:
    - the anchor rewrote because of its own side (a trim applied or dropped): the other side
      would have read its cache;
    - the other side rewrites (its own trim): it reads only what survives a rewrite;
    - a break the anchor's keep-alive bumped and that came back warm: the other side's cache had
      expired (and the reverse with `other_warm`). A warm return without a bump was refreshed
      by something both sides send.
    After a rewrite, either side still reads the part shared across sessions (Claude Code's
    system prompt and tools): this session's median read where the anchor missed."""
    from . import cachettl
    misses = [s.rd for k, s in enumerate(steps)
              if (k == 0 or s.t - steps[k - 1].t > cachettl.seconds(steps[k - 1].ttl)) and s.rd < 0.5 * s.size]
    shared = sorted(misses)[len(misses) // 2] if misses else 0
    real = other = 0.0
    prev = None
    for k, s in enumerate(steps):
        counted = only is None or k in only
        if counted:
            real += _cost(s.p, s.inp, s.rd, s.w, s.out, s.w5)
        if prev is None:
            r_o = min(s.rd, s.other)
        else:
            gap = s.t - prev.t
            exp_a = gap > cachettl.seconds(prev.ttl)                       # the anchor's lifetime
            exp_o = gap > cachettl.seconds(prev.other_ttl or prev.ttl) and not s.other_warm
            a_hit = s.rd >= 0.5 * prev.size
            if s.other_rebuild:
                r_o = min(shared, s.other)
            elif s.anchor_rebuild:
                r_o = min(prev.other, s.other) if not exp_o else min(shared, s.other)
            elif a_hit:
                if exp_o and (s.anchor_bumped or not exp_a):
                    r_o = min(shared, s.other)    # the anchor's keep-alive (or longer lifetime) kept it
                else:
                    # What the anchor read, plus or minus the size difference of what was cached.
                    # (A read can exceed the previous main request: side requests in between
                    # cache a little more, and plain Claude Code sends them too. So can an
                    # expired gap that still read: something both sides send refreshed it.)
                    r_o = max(min(s.rd + prev.other - prev.size, s.other), 0)
            elif exp_a and not exp_o:
                r_o = min(prev.other, s.other)    # only the anchor's cache had expired
            else:
                r_o = min(s.rd, s.other)          # a miss both sides share
        w_o = max(s.other - r_o - s.inp, 0)
        if s.other_ttl and s.other_ttl != s.ttl:
            w5_o = w_o if s.other_ttl == "5m" else 0
        else:
            # Written at the anchor's own 5-minute/1-hour split (equal sizes give the bill exactly).
            w5_o = round(w_o * s.w5 / s.w) if s.w else (w_o if s.ttl == "5m" else 0)
        if counted:
            other += _cost(s.p, s.inp, r_o, w_o, s.out, w5_o)
        prev = s
    return real, other


def _starts_differently(rid, main_rid) -> bool:
    """For side requests recorded before the proxy said why it left them alone: does the
    stored body begin differently from the session's main request? (Bodies are kept 7 days;
    without them this cannot be told, and the miss stays charged to TokenSaver.)"""
    import json
    if rid is None or main_rid is None:
        return False
    try:
        a = json.loads(vault.read(rid)[1])["messages"][0]
        b = json.loads(vault.read(main_rid)[1])["messages"][0]
    except Exception:
        return False
    from .proxy import _canon
    return _canon(a) != _canon(b)


def _deltas(rows: list, d_by: dict) -> tuple[list, int, int]:
    """Each request's size difference, original minus sent (tokens): the audit's exact count
    where there is one; between audits of the same session and trim (the difference changes
    only at a trim, apart from the small every-message passes), interpolated; a request sent
    unchanged, 0; otherwise the bytes difference scaled by BYTES_TO_TOKENS."""
    out: list = [None] * len(rows)
    audited = interpolated = 0
    groups: dict = {}
    for i, r in enumerate(rows):
        rw = r["rw"]
        if r["key"] in d_by:
            out[i] = d_by[r["key"]]
            audited += 1
            r["how"] = "counted"
        elif rw.get("bytes_in") and rw.get("bytes_in") == rw.get("bytes_out"):
            out[i] = 0
            r["how"] = "unchanged"
        groups.setdefault((r["session"], r["cls"] == "main", rw.get("bg_cut"), rw.get("bg_made")), []).append(i)
    for idx in groups.values():
        known = [i for i in idx if out[i] is not None and rows[i]["key"] in d_by]
        for i in idx:
            if out[i] is not None:
                continue
            before = [j for j in known if j < i]
            after = [j for j in known if j > i]
            rw = rows[i]["rw"]
            if before and after:
                a, b = before[-1], after[0]
                out[i] = round(out[a] + (out[b] - out[a]) * (i - a) / (b - a))
                interpolated += 1
                rows[i]["how"] = "between counts"
            elif before or after:
                out[i] = out[before[-1] if before else after[0]]
                interpolated += 1
                rows[i]["how"] = "between counts"
            elif rw.get("bytes_in") and rw.get("bytes_out"):
                out[i] = max(round(rows[i]["sent"] * (rw["bytes_in"] / rw["bytes_out"] - 1) * BYTES_TO_TOKENS), 0)
                rows[i]["how"] = "bytes"
            else:
                out[i] = 0
                rows[i]["how"] = "unknown"
    return out, audited, interpolated


def compute(session_prefix: str = "", since: str = "") -> Bill:
    """The real bill of the proxied requests, against plain Claude Code on the same requests
    (`walk`): measured, apart from the size difference and the rewrites only one side has."""
    conn = sqlite3.connect(vault.DB_PATH)
    q = "SELECT id, ts, session_id FROM events WHERE kind=? AND session_id LIKE ? AND ts >= ? ORDER BY id"
    raw = conn.execute(q, ("api_request", session_prefix + "%", since)).fetchall()
    audits = conn.execute(q, ("token_audit", session_prefix + "%", since)).fetchall()
    bumps = conn.execute(q, ("cache_bump", session_prefix + "%", since)).fetchall()
    conn.close()
    d_by: dict = {}
    # The thinking each audit credited back (`thinking_removed`, priced at the low rate then) and
    # its characters, so the benchmark's check can price it at its own rate. Older audits store
    # tokens only: characters rebuilt with the rate in force then (`audit.low_rate_at`), None
    # when that rate isn't known.
    th_by: dict = {}
    from . import audit
    conn = sqlite3.connect(vault.DB_PATH)
    rates = [(ts, json.loads(m or "{}")) for ts, m in
             conn.execute("SELECT ts, meta FROM events WHERE kind='thinking_factor' ORDER BY id")]
    conn.close()
    for rid, ts, session in audits:
        m = vault.read_meta(rid)
        # Only thinking-fair counts (audit.py, 2026-10-22); `tokens_original` already holds the
        # thinking TokenSaver removed, priced at the rate in use then. Not clamped at 0: a
        # trim that sends more than plain Claude Code is a cost (2026-12-16: one did, by ~31K
        # tokens a request for 102 requests, and the clamp showed them as break-even).
        if m.get("tokens_sent") and m.get("method") == "no_thinking":
            key = (session, m.get("bytes_in"), m.get("bytes_out"))
            d_by.setdefault(key, int(m["tokens_original"]) - int(m["tokens_sent"]))
            tok = int(m.get("thinking_removed") or 0)
            chars = m.get("thinking_chars_removed")
            if "thinking_removed" not in m:
                # Before 2026-11-05 the audit didn't add stripped thinking back at all. With a
                # trim in force it did strip some (amount unknown: a 909-request history here
                # read +10.5% when this was taken as 0); without one, nothing strips thinking.
                trimmed = m.get("bg_cut") is not None or \
                    int(m.get("tokens_original_nt") or 0) - int(m.get("tokens_sent_nt") or 0) > OLD_TRIM_TOKENS
                th_by.setdefault(key, (0, None if trimmed else 0))
                continue
            if chars is None and tok:
                rate = audit.low_rate_at(m.get("model"), ts, rates)
                chars = round(tok / rate) if rate else None
            th_by.setdefault(key, (tok, 0 if chars is None and not tok else chars))
    rows = []
    for rid, ts, session in raw:
        m = vault.read_meta(rid)
        u = m.get("usage") or {}
        if m.get("status") != 200 or not u or (m.get("path") or "").split("?")[0] != "/v1/messages":
            continue
        p = price_for(m.get("model") or "")
        if p is None:
            continue
        rw = m.get("rewrite") if isinstance(m.get("rewrite"), dict) else {}
        inp = int(u.get("input_tokens") or 0)
        rd = int(u.get("cache_read_input_tokens") or 0)
        w = int(u.get("cache_creation_input_tokens") or 0)
        cc = u.get("cache_creation") or {}
        rows.append({"id": rid, "ts": ts, "session": session, "cls": m.get("request_class") or "main",
                     "rw": rw, "p": p, "inp": inp, "rd": rd, "w": w, "out": int(u.get("output_tokens") or 0),
                     "w5": int(cc.get("ephemeral_5m_input_tokens") or 0),
                     "w1": int(cc.get("ephemeral_1h_input_tokens") or 0), "sent": inp + rd + w,
                     "key": (session, rw.get("bytes_in"), rw.get("bytes_out"))})
    deltas, audited, interpolated = _deltas(rows, d_by)

    b = Bill(audited=audited, interpolated=interpolated)
    steps: dict = {}           # session -> its main requests as `Step`s
    last: dict = {}            # session -> (time, sent size) of its last main request
    ttl_of: dict = {}          # session -> cache lifetime of its last main request (`cachettl`)
    last_main_id: dict = {}
    same_prev: dict = {}       # session -> its last main request went out unchanged
    same = lambda rw: bool(rw.get("bytes_in")) and rw.get("bytes_in") == rw.get("bytes_out")
    for r, d in zip(rows, deltas):
        session, cls, rw, p = r["session"], r["cls"], r["rw"], r["p"]
        inp, rd, w, out, w5, sent = r["inp"], r["rd"], r["w"], r["out"], r["w5"], r["sent"]
        plain_size = sent + d
        b.write_5m += w5
        b.requests += 1
        s = b.sessions.setdefault(session or "", {"requests": 0, "real": 0.0, "plain": 0.0})
        s["requests"] += 1
        t = _t(r["ts"])
        prev = last.get(session)
        ttl = ("1h" if r["w1"] >= w5 else "5m") if (r["w1"] or w5) else ttl_of.get(session)
        warm = prev is not None and t - prev[0] < cachettl.seconds(ttl_of.get(session) or ttl)
        cause = None
        if warm and w > MISS_TOKENS:
            if cls not in ("main", "auxiliary", "compaction"):
                # A subagent's own conversation: plain Claude Code writes that cache too.
                cause = "Claude Code's separate conversation (subagent)"
            elif cls != "main" and not rw and _starts_differently(r["id"], last_main_id.get(session)):
                cause = "Claude Code's separate conversation (a side request that starts differently)"
            elif cls != "main" and rw.get("aux_unmatched") == "separate":
                cause = "Claude Code's separate conversation (a side request that starts differently)"
            elif cls != "main":
                cause = ("side request sent unrewritten (did not match the main history)"
                         if not rw or rw.get("aux_unmatched") == "same" else "side request rewritten but missed")
            elif rw.get("bg_applied"):
                cause = "compaction applied on a warm cache"
            elif rw.get("bg_dropped"):
                cause = "compaction dropped (Claude Code changed its history): the full history written"
            elif prev and sent < 0.5 * prev[1]:
                cause = "Claude Code replaced the history (/compact)"
            elif same(rw) and same_prev.get(session):
                # This request and the one before went out exactly as Claude Code sent them
                # (passes only shrink, so equal sizes mean unchanged bytes): plain Claude Code
                # sends the same and misses the same. Seen on a first evening after install
                # (2026-11-16: 1 of 21 requests changed, 2 misses charged as ours).
                cause = "Claude Code's own miss (TokenSaver sent its bytes unchanged)"
            else:
                cause = "unknown (possibly Anthropic-side)"
        ours = cause is not None and not cause.startswith("Claude Code")
        if cause:
            extra = w * (cachettl.write_price(p, ttl) - p.read) / 1e6
            b.misses.append(Miss(r["ts"], session or "", cls, w, extra, cause, ours))
        if cls == "main":
            # Misses with no known cause stay charged to TokenSaver (plain assumed to read its
            # cache there), which can only understate the saving.
            rebuild = bool(rw.get("bg_applied") or rw.get("bg_dropped") or ours)
            steps.setdefault(session, []).append(Step(
                p, inp, rd, w, out, t, ttl, plain_size, w5=w5, anchor_rebuild=rebuild))
            # For the benchmark: each main request, matched to its transcript by its usage.
            s.setdefault("main", []).append({"usage": (rd, w, out), "sent": sent, "plain": plain_size,
                                             "rebuild": rebuild, "audited": r["key"] in d_by,
                                             **({"thinking": th_by[r["key"]]} if r["key"] in th_by else {}),
                                             "how": r.get("how")})
            last[session] = (t, sent)
            ttl_of[session] = ttl
            last_main_id[session] = r["id"]
            same_prev[session] = same(rw)
            continue
        real = _cost(p, inp, rd, w, out, w5)
        if (rw.get("aux_unmatched") == "separate" or cls not in ("auxiliary", "compaction")
                or (cause or "").startswith("Claude Code's separate")):
            plain = real          # a separate conversation TokenSaver never touched
        elif rd >= 0.5 * sent and not ours:
            plain = real + d * p.read / 1e6                    # read from the main cache, as it was
        else:
            # It missed: on TokenSaver's account (unmatched or ours), plain Claude Code would
            # have read the main cache; otherwise it would have written its larger size too.
            plain = (real + d * p.read / 1e6 - w * (cachettl.write_price(p, ttl) - p.read) / 1e6
                     if ours else real + d * cachettl.write_price(p, ttl) / 1e6)
        b.real += real
        b.plain += plain
        s["real"] += real
        s["plain"] += plain
    # Keep-alive bumps are TokenSaver's spending: they count on its side, and plain Claude Code
    # has none (a break they kept warm is a miss for plain, in `walk`).
    bumped: dict = {}          # session -> times of its bumps that read the cache
    for rid, _, session in bumps:
        m = vault.read_meta(rid)
        if m.get("status") == 200 and isinstance(m.get("cost"), (int, float)):
            b.real += m["cost"]
            b.bumps += m["cost"]
            s = b.sessions.setdefault(session or "", {"requests": 0, "real": 0.0, "plain": 0.0})
            s["real"] += m["cost"]
            s["bumps"] = s.get("bumps", 0.0) + m["cost"]
            if m.get("hit") and isinstance(m.get("t"), (int, float)):
                bumped.setdefault(session, []).append(float(m["t"]))
                s.setdefault("bump_times", []).append(float(m["t"]))
    for session, st in steps.items():
        times = bumped.get(session) or []
        for k in range(1, len(st)):
            st[k].anchor_bumped = any(st[k - 1].t < x < st[k].t for x in times)
        real, plain = walk(st)
        b.real += real
        b.plain += plain
        x = b.sessions[session or ""]
        x["real"] += real
        x["plain"] += plain
        x["main_real"], x["main_plain"] = real, plain
    return b


def lines(session_prefix: str = "", since: str = "", top: int = 8) -> list[str]:
    try:
        b = compute(session_prefix, since)
    except Exception as exc:
        return [f"Bill: could not compute ({type(exc).__name__}: {exc})", ""]
    if not b.requests:
        return []
    pct = 100 * b.saved / b.plain if b.plain else 0.0
    out = [f"Bill: ${b.real:,.2f} real vs ~${b.plain:,.2f} for plain Claude "
           f"({'saved' if b.saved >= 0 else 'COST'} ${abs(b.saved):,.2f}, {pct:+.1f}%) over {b.requests} requests "
           f"({b.audited} with audited token ratios)"]
    if b.write_5m:
        out.append(f"  written at the 5-minute price by cache_tail_5m (removed 2026-10-22; the next request "
                   f"wrote it again at 1h): {b.write_5m:,} tokens")
    ours = [m for m in b.misses if m.ours]
    if ours:
        by: dict = {}
        for m in ours:
            n, d = by.get(m.cause, (0, 0.0))
            by[m.cause] = (n + 1, d + m.dollars)
        out.append(f"  warm cache rebuilds charged to TokenSaver: {len(ours)}, ${sum(m.dollars for m in ours):,.2f}")
        for cause, (n, d) in sorted(by.items(), key=lambda kv: -kv[1][1])[:top]:
            out.append(f"    {n:3d}  ${d:6.2f}  {cause}")
    n_main = b.requests
    out.append(f"  plain Claude Code's sizes: counted for {b.audited:,} of {n_main:,} requests, "
               f"{b.interpolated:,} between counts, the rest from bytes; keep-alive bumps "
               f"${b.bumps:,.2f} (included)")
    out.append("")
    return out
