"""Real token counts for what the rewrite saved, on real traffic.

Every saving this project reports was measured in characters on old
transcripts. Tokens are what is billed, and the two do not move together:
paths, JSON and code tokenize differently from prose. So for a sample of real
requests the proxy asks Anthropic's count_tokens endpoint for both the original
body and the one it actually sent, and records the pair.

Why this is safe to leave on (Anthropic's docs, platform.claude.com/docs/en/
build-with-claude/token-counting): "Token counting is free to use", and "Token
counting and message creation have separate and independent rate limits. Usage
of one does not count against the limits of the other." The count is an
estimate, but both bodies go through the same estimator, so their difference
is what we want.

Rules, each because the alternative could make a real turn worse:

* Nothing happens in the request path. `offer` runs after the response has
  been flushed to the client and only queues a job. One worker thread, a small
  bounded queue, and a rate limit of one pair per minute and a daily cap.
* The pair is always counted together: two calls, no offset arithmetic
  between count_tokens and billed usage, which are different meters.
* Only allowlisted body fields and headers are sent. Server tools are dropped
  (count_tokens rejects them); they are the same in both bodies, so the
  difference is unaffected. No `x-claude-code-*` header goes out, so the call
  is never mistaken for a turn.
* Auth headers live only in memory, only for the job's life (at most 10 min).
  The vault row holds counts, never credentials.
* Thinking is removed from every body counted (2026-10-22). Opus 5.5 binds
  each thinking block to the exact bytes before it, and our edits were made
  before Claude thought, so the ORIGINAL body is the mismatched history: its
  thinking is dropped by the count, which made plain Claude look ~19K tokens
  cheaper than it was. With thinking removed from both bodies (valid per the
  docs), the difference is the content saving alone; plain = what was really
  billed + that saving.
* On 429/5xx it backs off; on 400/401/403 it turns itself off for the life of
  the process and records why. It never raises.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.error
import urllib.request

from . import config, vault

BODY_FIELDS = ("model", "messages", "system", "tools", "tool_choice", "thinking")
HEADER_FIELDS = ("authorization", "x-api-key", "anthropic-version", "anthropic-beta", "user-agent")
MIN_GAP_S = None                 # None: config `audit_min_gap_s` (default 1 s); tests set a number
JOB_MAX_AGE_S = 600              # drop jobs (and their auth headers) after this
SETTLE_S = 2                     # let the turn that just ended finish first
BACKOFF = (300, 6 * 3600)
QUEUE_MAX = 32                   # absorbs a burst of tool-loop requests

_q: queue.PriorityQueue = queue.PriorityQueue(maxsize=QUEUE_MAX)
_lock = threading.Lock()
# The newest real count per session, for the status line (`proxy.estimate`):
# {"orig": plain tokens, "sent": real tokens, "bytes_in", "bytes_out", "t"}.
LATEST: dict[str, dict] = {}


def _remember(session: str | None, orig: int, sent: int, bytes_in, bytes_out) -> None:
    if not session or not orig:
        return
    LATEST[session] = {"orig": int(orig), "sent": int(sent), "bytes_in": bytes_in, "bytes_out": bytes_out,
                       "t": time.time()}
    if len(LATEST) > 50:
        LATEST.pop(next(iter(LATEST)))
_state = {"started": False, "disabled": None, "pause_until": 0.0, "backoff": 0.0,
          "last_call": 0.0, "day": "", "calls_today": 0, "dropped": 0, "seq": 0,
          "limit": None, "remaining": None, "reset_at": None}
_per_session: dict[str, int] = {}
UPSTREAM = None                  # set by the proxy; None means config's upstream


def enabled() -> bool:
    return config.get("audit") == "on" and not _state["disabled"]


def status() -> dict:
    return {"on": config.get("audit") == "on", "disabled": _state["disabled"], "paused": paused(),
            "dropped": _state["dropped"], "calls_today": _state["calls_today"],
            "limit": _state["limit"], "remaining": _state["remaining"]}


def _reason(session: str | None, rstats: dict, changed: bool) -> tuple[int, str] | None:
    """Sampling priority (lower first) and why, or None to skip.

    Every Nth request is sampled whether or not anything was rewritten, so
    the overall saving is not biased upward by looking only where the rewrite
    acted. The first *changed* request per session is sampled too: that is
    what shows the rewrite working (a session's first request is usually
    empty, with nothing to save)."""
    key = session or ""
    st = _per_session.setdefault(key, {"n": 0, "changed_seen": False})
    st["n"] += 1
    if rstats.get("bg_applied"):
        return 0, "compaction_applied"
    if changed and not st["changed_seen"]:
        st["changed_seen"] = True
        return 1, "first_changed"
    if st["n"] % max(int(config.get("audit_every")), 1) == 0:
        return 2, "every_n"
    return None


def offer(*, path: str, request_class: str | None, session: str | None, headers: dict,
          body: bytes | None, sent: bytes | None, rstats: dict, status: int,
          usage: dict | None = None, base: tuple | None = None) -> None:
    """Queue a count for this request if it is sampled. O(1); never raises."""
    try:
        if not enabled() or not body or not sent:
            return
        if path.split("?")[0] != "/v1/messages" or (request_class or "main") != "main" or status != 200:
            return
        changed = sent is not body and sent != body
        picked = _reason(session, rstats or {}, changed)
        if picked is None:
            return
        prio, why = picked
        if not changed:
            # Nothing was rewritten: the billed usage is the exact count of
            # both, so no API call. Recorded so totals include 0% requests.
            u = usage or {}
            n = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens",
                                                  "cache_creation_input_tokens"))
            if n:
                _remember(session, n, n, len(body), len(sent))
                vault.record("token_audit", tool="proxy", session_id=session, index=False,
                             summary=f"tokens {n:,} -> {n:,} (unchanged), {why}",
                             meta={"reason": why, "tokens_original": n, "tokens_sent": n,
                                   "unchanged": True, "source": "usage",
                                   "bytes_in": len(body), "bytes_out": len(sent)})
            return
        hdrs = {k.lower(): v for k, v in headers.items() if k.lower() in HEADER_FIELDS}
        with _lock:
            _state["seq"] += 1
            job = (prio, _state["seq"], {"t": time.time(), "path": path, "session": session,
                                         "headers": hdrs, "body": body, "sent": sent,
                                         "usage": dict(usage or {}),
                                         "why": why, "rstats": dict(rstats or {}), "base": base})
            if _q.full():
                # A higher-priority job evicts the lowest one; otherwise drop this one.
                items = []
                while not _q.empty():
                    items.append(_q.get_nowait())
                items.append(job)
                items.sort(key=lambda j: (j[0], j[1]))
                _state["dropped"] += len(items) - QUEUE_MAX
                for it in items[:QUEUE_MAX]:
                    _q.put_nowait(it)
            else:
                _q.put_nowait(job)
            if not _state["started"]:
                _state["started"] = True
                threading.Thread(target=_worker, daemon=True).start()
    except Exception:
        pass


def payload(raw: bytes, no_thinking: bool = False) -> dict | None:
    """The count_tokens body for one request: allowlisted fields only, and no
    server tools (the endpoint rejects them). `no_thinking`: thinking blocks
    removed from the messages (see the module notes)."""
    try:
        req = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(req, dict) or not isinstance(req.get("messages"), list):
        return None
    out = {k: req[k] for k in BODY_FIELDS if k in req}
    if no_thinking:
        from .background import strip_thinking
        out["messages"] = [strip_thinking(m) if isinstance(m, dict) else m for m in out["messages"]]
        # And thinking off: with it on, the API can want the current tool loop's assistant turn
        # to open with a thinking block, which was just removed. Likely cause (unconfirmed) of a
        # coworker's Sonnet 5.5 audit turning off on its first count ("returned 400") while the
        # benchmark, which sends no thinking setting, counted the same history fine. Both bodies
        # of a pair get the same, so their difference is unchanged.
        out.pop("thinking", None)
    if isinstance(out.get("tools"), list):
        out["tools"] = [t for t in out["tools"]
                        if isinstance(t, dict) and t.get("type") in (None, "custom")]
        if not out["tools"]:
            out.pop("tools")
    out["messages"] = _known_tool_changes(out["messages"], {t.get("name") for t in out.get("tools") or []})
    return out


def _known_tool_changes(messages: list, known: set) -> list:
    """The messages with only the tool changes that fit the tools kept above. A
    `tool_reference` names a tool in `tools`; once that tool is left out (not custom), the
    API refuses the reference: a coworker's audit was off for weeks on "tool_addition/
    tool_removal references unknown tool 'advisor'" (2026-12-18). A change by value of a
    non-custom tool goes the way that tool would. A system message left empty goes too.
    Both bodies of a pair hold the same changes, so their difference is unchanged."""
    known = set(known)
    out = []
    for m in messages:
        if not (isinstance(m, dict) and m.get("role") == "system" and isinstance(m.get("content"), list)):
            out.append(m)
            continue
        kept = []
        for x in m["content"]:
            if not (isinstance(x, dict) and x.get("type") in ("tool_addition", "tool_removal")):
                kept.append(x)
                continue
            tool = x.get("tool") if isinstance(x.get("tool"), dict) else {}
            if tool.get("type") == "tool_reference":
                name = tool.get("name")
                if name not in known:
                    continue
                if x["type"] == "tool_removal":
                    known.discard(name)
            elif tool.get("type") == "tool_definition":
                d = tool.get("definition") if isinstance(tool.get("definition"), dict) else {}
                if d.get("type") not in (None, "custom"):
                    continue
                if x["type"] == "tool_addition":
                    known.add(d.get("name"))
                else:
                    known.discard(d.get("name"))
            kept.append(x)
        if kept or not m["content"]:
            out.append(dict(m, content=kept))
    return out


def _parse_reset(value: str | None) -> float | None:
    """`anthropic-ratelimit-requests-reset` is an RFC 3339 time."""
    if not value:
        return None
    try:
        import calendar
        v = value.strip().replace("Z", "+00:00")
        main, _, tz = v.partition("+")
        main = main.split(".")[0]
        return float(calendar.timegm(time.strptime(main, "%Y-%m-%dT%H:%M:%S")))
    except (ValueError, TypeError):
        return None


def _note_limits(headers: dict) -> None:
    """Remember the request limit Anthropic reports on every response, so the
    pace below follows the real limit instead of a guess."""
    h = {k.lower(): v for k, v in (headers or {}).items()}
    try:
        if "anthropic-ratelimit-requests-remaining" in h:
            _state["remaining"] = int(h["anthropic-ratelimit-requests-remaining"])
            _state["limit"] = int(h.get("anthropic-ratelimit-requests-limit") or 0) or None
            _state["reset_at"] = _parse_reset(h.get("anthropic-ratelimit-requests-reset"))
    except ValueError:
        pass


def pace_gap(now: float | None = None) -> float:
    """Seconds to wait between calls: the configured floor, or longer when
    Anthropic's own headers say the window would run out first. The requests
    left are spread evenly until the window resets, with a job's worth
    spare, so the audit stays under the limit rather than finding it with a
    429. A job is up to CALLS_PER_JOB calls made back to back (original, sent,
    alias attribution), so the budget is in jobs."""
    now = time.time() if now is None else now
    floor = MIN_GAP_S if MIN_GAP_S is not None else float(config.get("audit_min_gap_s"))
    rem, reset = _state.get("remaining"), _state.get("reset_at")
    if rem is None or reset is None or reset <= now:
        return floor
    jobs_left = rem // CALLS_PER_JOB - 1
    if jobs_left < 1:
        return max(floor, reset - now + 1)        # out of room: wait for the window
    return max(floor, (reset - now) / jobs_left)


def _count(path: str, headers: dict, body: dict) -> tuple[int | None, int, dict]:
    """(input_tokens or None, HTTP status, response headers)."""
    base = (UPSTREAM or config.get("upstream")).rstrip("/")
    query = ("?" + path.split("?", 1)[1]) if "?" in path else ""
    req = urllib.request.Request(base + "/v1/messages/count_tokens" + query,
                                 data=json.dumps(body).encode(), method="POST",
                                 headers=dict(headers, **{"content-type": "application/json",
                                                         "accept-encoding": "identity"}))
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            _note_limits(dict(resp.headers))
            return int(json.loads(resp.read()).get("input_tokens")), resp.status, dict(resp.headers)
    except urllib.error.HTTPError as exc:
        _note_limits(dict(exc.headers or {}))
        try:                           # the reason, for the thinking measurement's record
            _state["last_error"] = (json.loads(exc.read()).get("error") or {}).get("message", "")[:120]
        except Exception:
            pass
        return None, exc.code, dict(exc.headers or {})
    except Exception:
        return None, 0, {}


# Every forward pass is priced on every counted request, by counting the
# request once more with that one pass toggled (off if it was on, on if it was
# off). A pass that changed nothing in a request costs no call. The proxy
# switches a pass off for new free points when it measures as a net cost.
ATTRIBUTE = ("heredocs", "repeat_runs", "format", "json_compact", "path_aliases")
CALLS_PER_JOB = 2 + len(ATTRIBUTE)


# ---- the thinking rate --------------------------------------------------------
#
# Claude's earlier reasoning travels in the request as thinking blocks with a long
# signature, and is billed as input. How many tokens per signature character is
# measured on requests as TokenSaver sent them: on Opus 5.5+ thinking counts only
# on the exact bytes first sent. The worker keeps a small sample of such requests
# (`thinking.store`) and once a week measures what it kept (`thinking.measure_due`),
# on the current job's in-flight credentials. Each measurement counts the request
# with its thinking, under the binding check set to "error" (the API refuses
# rather than silently ignore thinking that is not valid for the bytes), and
# without it. A refused count is recorded with its reason and never disables the
# audit.
BINDING_BETA = "thinking-binding-controls-2026-08-01"
SIG_BOUNDS = (0.02, 0.5)         # outside: a broken count, not a rate
SIG_MIN_ROWS, SIG_MIN_SESSIONS = 10, 3
SIG_WINDOW_DAYS = 60


def count_copy(body: dict) -> dict:
    """A count_tokens body count_tokens accepts: Claude Code puts fields on a message
    (seen: `output_config`) and `thinking.display: "updates"` that the Messages API
    takes and count_tokens rejects. Neither changes what is billed as input.
    A system message that carried only such a field (Claude Code sets effort mid-conversation
    as `{"role": "system", "content": [], "output_config": ...}`) is left out: count_tokens
    refuses it empty ("system content must contain at least one block"), which failed 36 of
    117 trim decisions' "now" count here (2026-12-17), and it holds no input."""
    msgs = [{k: v for k, v in m.items() if k in ("role", "content")} if isinstance(m, dict) else m
            for m in body.get("messages") or []]
    out = dict(body, messages=[m for m in msgs if not (
        isinstance(m, dict) and m.get("role") == "system" and m.get("content") in ([], "", None))])
    if isinstance(out.get("thinking"), dict):
        out["thinking"] = {k: v for k, v in out["thinking"].items() if k != "display"}
    return out


INLINE_TOOLS_BETA = "inline-tools-2026-09-15"
MCP_CLIENT_BETA = "mcp-client-2026-09-15"


def body_betas(body: dict) -> list[str]:
    """Betas a stored body needs to be counted again: Claude Code sends `tool_addition` /
    `tool_removal` blocks with their beta in the request header, which the vault does not
    keep (a coworker's benchmark, 2026-12-15: "`tool_addition` blocks require anthropic-beta:
    inline-tools-2026-09-15")."""
    changes = mcp = False
    for m in body.get("messages") or []:
        if not isinstance(m, dict) or m.get("role") != "system" or not isinstance(m.get("content"), list):
            continue
        for x in m["content"]:
            if isinstance(x, dict) and x.get("type") in ("tool_addition", "tool_removal"):
                changes = True
                mcp = mcp or str((x.get("tool") or {}).get("type", "")).startswith("mcp_")
    return ([INLINE_TOOLS_BETA] if changes else []) + ([MCP_CLIENT_BETA] if mcp else [])


def measure_thinking(body: dict, count) -> dict:
    """One measurement on a count_tokens body (from `payload`, thinking kept).
    `count(body, beta) -> (tokens | None, why)`. Returns {"factor": float | None,
    "why", "sig_chars", "with", "without"}; the caller's body is not changed."""
    from .background import _signature_chars, strip_thinking
    sig = _signature_chars(body.get("messages") or [])
    out = {"factor": None, "why": "", "sig_chars": sig, "with": None, "without": None}
    th = body.get("thinking")
    if not isinstance(th, dict) or th.get("type") in (None, "disabled"):
        out["why"] = "thinking off in that request"
        return out
    base = count_copy(body)
    checked = dict(base, thinking=dict(base["thinking"], block_binding={"prefix_mismatch_behavior": "error"}))
    stripped = dict(base, messages=[strip_thinking(m) if isinstance(m, dict) else m for m in base["messages"]])
    w, ew = count(checked, BINDING_BETA)
    wo, ewo = count(stripped, BINDING_BETA) if w else (None, "")
    out["with"], out["without"] = w, wo
    if not w or not wo:
        out["why"] = f"count refused: {(ew or ewo or 'no response')[:120]}"
    elif w <= wo:
        out["why"] = "the thinking counted as 0 tokens"
    elif not SIG_BOUNDS[0] <= (w - wo) / max(sig, 1) <= SIG_BOUNDS[1]:
        out["why"] = f"implausible value {(w - wo) / max(sig, 1):.3f}"
    else:
        out["factor"] = (w - wo) / sig
    return out


def _samples_job(job: dict) -> None:
    """Keep this job's sent request as its session's sample if it is worth
    measuring; if a week has passed, measure the samples waiting. Errors here
    never reach `_on_error`: the audit itself is not affected."""
    from . import thinking
    try:
        thinking.store(job.get("session"), payload(job["sent"]))
    except Exception:
        pass
    if not thinking.due():
        return
    headers = dict(job["headers"])

    def count(body: dict, beta: str) -> tuple[int | None, str]:
        if _state["calls_today"] + 1 > int(config.get("audit_max_per_day")):
            return None, "no response (daily cap)"
        h = dict(headers, **{"anthropic-beta": ",".join(x for x in (headers.get("anthropic-beta"), beta) if x)})
        _state.pop("last_error", None)
        n, code, _ = _count(job["path"], h, body)
        _state["last_call"] = time.time()
        _state["calls_today"] += 1
        return n, "" if n is not None else f"{code} {_state.get('last_error') or ''}".strip()

    thinking.measure_due(count)


def signature_factor(model: str | None = None) -> tuple[float, str, dict]:
    """(tokens per signature char, why, {"n", "sessions", "source"}) for `model`:
    the median of its own measurements on this machine in the last SIG_WINDOW_DAYS,
    once there are SIG_MIN_ROWS from SIG_MIN_SESSIONS sessions. Otherwise the
    default: never another model's rate (models differ, new ones keep coming)."""
    import sqlite3
    from .background import TOKENS_PER_SIGNATURE_CHAR as default
    rows = []
    if model:
        try:
            conn = sqlite3.connect(f"file:{vault.DB_PATH}?mode=ro", uri=True, timeout=5)
            try:
                since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - SIG_WINDOW_DAYS * 86400))
                rows = [(json.loads(meta or "{}"), sid) for meta, sid in conn.execute(
                    "SELECT meta, session_id FROM events WHERE kind='thinking_factor' AND ts >= ?", (since,))]
            finally:
                conn.close()
        except Exception:
            rows = []
    good = [(m, sid) for m, sid in rows if m.get("model") == model and isinstance(m.get("factor"), (int, float))]
    vals = sorted(m["factor"] for m, _ in good)
    sess = {sid for _, sid in good}
    if len(vals) >= SIG_MIN_ROWS and len(sess) >= SIG_MIN_SESSIONS:
        v = vals[len(vals) // 2]
        return v, f"measured {v:.3f} (median of {len(vals)} requests, {len(sess)} sessions)", \
            {"n": len(vals), "sessions": len(sess), "source": "measured"}
    return default, (f"default {default:.3f} ({len(vals)}/{SIG_MIN_ROWS} measured, "
                     f"{len(sess)}/{SIG_MIN_SESSIONS} sessions)"), \
        {"n": len(vals), "sessions": len(sess), "source": "default"}


_LOW_CACHE: dict = {}


def low_rate_at(model: str | None, ts: str, measured: list) -> float | None:
    """The rate `low_signature_factor` gave at time `ts` (to within its 1-hour cache), from
    `measured` [(ts, meta)] of `thinking_factor` rows: the lowest in-bounds one for the model
    in the SIG_WINDOW_DAYS before. None with none in that window: the default was in use, and
    it has changed over time (0.14 -> 0.264 on 2026-10-30, 0.130 on 2026-12-17)."""
    try:
        import calendar
        t = calendar.timegm(time.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S"))
        since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t - SIG_WINDOW_DAYS * 86400))
    except (TypeError, ValueError):
        return None
    got = [m["factor"] for at, m in measured if since <= at[:19] <= ts[:19] and m.get("model") == model
           and isinstance(m.get("factor"), (int, float)) and SIG_BOUNDS[0] <= m["factor"] <= SIG_BOUNDS[1]]
    return min(got) if got else None


def low_signature_factor(model: str | None) -> float:
    """The LOWEST rate measured for this model on this machine (else the default), for
    crediting TokenSaver with thinking it removed: a saving claim errs low. Measured
    2026-11-05: Opus 5.5 0.110-0.125 on sent requests while the default (used until 10
    measurements exist) was 0.264 then (0.130 since 2026-12-17). Cached 1 h."""
    hit = _LOW_CACHE.get(model)
    if hit and time.time() - hit[1] < 3600:
        return hit[0]
    from .background import TOKENS_PER_SIGNATURE_CHAR as default
    v = default
    try:
        import sqlite3
        conn = sqlite3.connect(f"file:{vault.DB_PATH}?mode=ro", uri=True, timeout=5)
        try:
            since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - SIG_WINDOW_DAYS * 86400))
            vals = [json.loads(m or "{}") for (m,) in conn.execute(
                "SELECT meta FROM events WHERE kind='thinking_factor' AND ts >= ?", (since,))]
        finally:
            conn.close()
        got = [m["factor"] for m in vals if m.get("model") == model and isinstance(m.get("factor"), (int, float))
               and SIG_BOUNDS[0] <= m["factor"] <= SIG_BOUNDS[1]]
        if got:
            v = min(min(got), default)
    except Exception:
        pass
    _LOW_CACHE[model] = (v, time.time())
    return v


def _toggled(orig: dict, name: str, base: tuple) -> tuple[dict | None, bool]:
    """(the request as built with pass `name` toggled, whether it was on).

    `base` is (messages, aliases, exclude) as the proxy really built the
    request: the history after any compaction, before the forward passes,
    the alias plan in force and the passes switched off for this session."""
    try:
        from . import passes
        messages, aliases, exclude = base
        exclude = tuple(exclude or ())
        if name == "path_aliases":
            was_on = isinstance(aliases, dict)
            alt = "off" if was_on else (passes.hindsight_plan(messages) or None)
            if alt is None:
                return None, was_on
            new = passes.rewrite_messages(messages, exclude=exclude, aliases=alt)
        else:
            was_on = name not in exclude
            ex = tuple(x for x in exclude if x != name) if not was_on else exclude + (name,)
            new = passes.rewrite_messages(messages, exclude=ex, aliases=aliases)
        out = dict(orig)
        out["messages"] = new
        return out, was_on
    except Exception:
        return None, False


def _day() -> str:
    return time.strftime("%Y-%m-%d")


def _worker() -> None:
    while True:
        try:
            _, _, job = _q.get()
            if _state["disabled"]:
                continue
            now = time.time()
            if now - job["t"] > JOB_MAX_AGE_S or _stale_auth(job):
                _state["dropped"] += 1     # too old, or a login count_tokens refused
                continue
            if _state["day"] != _day():
                _state.update(day=_day(), calls_today=0)
            if _state["calls_today"] + 2 > int(config.get("audit_max_per_day")):
                _state["dropped"] += 1
                continue
            # Sleep in short steps and re-check: a pause can be lifted, or the
            # audit switched off, while this job waits.
            while True:
                if _state["disabled"]:
                    break
                gap = pace_gap()
                wait = (max(_state["pause_until"], _state["last_call"] + gap, job["t"] + SETTLE_S)
                        - time.time())
                if wait <= 0:
                    break
                time.sleep(min(wait, 1.0))
            if not _state["disabled"]:
                _run(job)
                _backfill(job)
        except Exception:
            pass


BACKFILL_HEADROOM = 0.25     # of the rate limit left, below which nothing old is counted


def _backfill(live: dict) -> None:
    """Count up to `backfill.MAX_PER_JOB` past requests the audit missed, on the login of the
    live job just counted, with spare budget only (see `backfill`). Never raises."""
    try:
        from . import backfill
        for _ in range(backfill.MAX_PER_JOB):
            if (_state["disabled"] or not _q.empty() or paused() or _stale_auth(live)
                    or not live.get("ok")
                    or _state["calls_today"] + 2 > int(config.get("audit_max_per_day"))):
                return
            lim, rem = _state.get("limit"), _state.get("remaining")
            if lim and rem is not None and rem < BACKFILL_HEADROOM * lim:
                return
            job = backfill.next_job()
            if job is None:
                return
            # Betas the body needs that the live request's header lacks (another session's
            # tool changes, say): the vault keeps bodies, not headers.
            hdrs = dict(live["headers"])
            have = hdrs.get("anthropic-beta") or ""
            extra = [b for b in body_betas(json.loads(job["sent"])) if b not in have]
            if extra:
                hdrs["anthropic-beta"] = ",".join(x for x in [have] + extra if x)
            job["headers"] = hdrs
            while True:
                wait = max(_state["pause_until"], _state["last_call"] + pace_gap()) - time.time()
                if wait <= 0 or _state["disabled"]:
                    break
                time.sleep(min(wait, 1.0))
            if not _q.empty() or _state["disabled"]:
                backfill._ids.append(job["backfill"])     # a live job came in: this one later
                return
            _run(job)
    except Exception:
        pass


def _stripped_chars(job: dict) -> int:
    """Signature characters of thinking in the original request that the sent one no longer
    carries."""
    try:
        from . import background
        o = json.loads(job["body"]).get("messages") or []
        s = json.loads(job["sent"]).get("messages") or []
        return max(background._signature_chars(o) - background._signature_chars(s), 0)
    except Exception:
        return 0


def _stripped_thinking(job: dict, chars: int | None = None) -> int:
    """Tokens of thinking in the original request that the sent one no longer carries."""
    try:
        chars = _stripped_chars(job) if chars is None else chars
        if chars <= 0:
            return 0
        model = json.loads(job["body"]).get("model")
        return round(chars * low_signature_factor(model))
    except Exception:
        return 0


def _run(job: dict) -> None:
    orig, sent = payload(job["body"], no_thinking=True), payload(job["sent"], no_thinking=True)
    if orig is None or sent is None:
        return
    started = time.time()
    counts, statuses = [], []
    for body in (orig, sent):
        n, code, rh = _count(job["path"], job["headers"], body)
        _state["last_call"] = time.time()
        _state["calls_today"] += 1
        statuses.append(code)
        if n is None:
            if job.get("backfill") and code == 400:
                # This old body is refused (a shape the API stopped taking, say): skipped for
                # good; the live audit isn't paused for it.
                from . import backfill
                backfill.skip(job["backfill"], f"count_tokens returned 400 ({_state.get('last_error') or ''})")
                return
            _on_error(code, rh, job)
            return
        counts.append(n)
    _state.update(backoff=0.0, refused_run=0, pause_why=None)
    u = job.get("usage") or {}
    real = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens",
                                            "cache_creation_input_tokens"))
    if not real:
        n, code, rh = _count(job["path"], job["headers"], payload(job["sent"]))
        _state["last_call"] = time.time()
        _state["calls_today"] += 1
        if n is None:
            _on_error(code, rh, job)
            return
        real = n
    content_nt = list(counts)          # (original, sent), thinking removed from both
    # Plain Claude Code also pays for earlier thinking that TokenSaver stripped at a
    # compaction (the kept tail's, by the preserved-thinking rule). The counts above are
    # thinking-free, so add it, priced at this model's measured rate. Measured 2026-11-05:
    # without this, a compaction that removed ~15K tokens of thinking and added ~9K of
    # content showed as -5% in the status line.
    thinking_chars = _stripped_chars(job)
    thinking_removed = _stripped_thinking(job, thinking_chars)
    counts = [real + (content_nt[0] - content_nt[1]) + thinking_removed, real]
    rs = job["rstats"]
    # Per-pass attribution, so each pass's token effect is measured, not
    # guessed (measured first: bytes fell 0.7% while tokens rose 1.5%; path
    # aliases were the cause). Variants start from what the proxy really
    # started from (`base`), so they price the current configuration,
    # compacted requests included. `passes[name]["saving"]`: tokens the pass saves when on (negative = it
    # costs), from one extra count with only that pass toggled. 0 with no call
    # when toggling it changes nothing in this request.
    per_pass, without = {}, {}
    base = job.get("base")
    if base:
        sent_msgs = json.dumps(sent.get("messages"), sort_keys=True)
        for name in ATTRIBUTE:
            variant, was_on = _toggled(orig, name, base)
            if variant is not None:
                variant = payload(json.dumps(variant).encode(), no_thinking=True)
            if variant is None:
                continue
            variant_msgs = json.dumps(variant["messages"], sort_keys=True)
            if variant_msgs == sent_msgs:
                per_pass[name] = {"on": was_on, "saving": 0, "changed": False}
                continue
            n, code, rh = _count(job["path"], job["headers"], variant)
            _state["last_call"] = time.time()
            _state["calls_today"] += 1
            if n is None:
                _on_error(code, rh, job)
                break
            # chars: how much toggling changed the request. A token is at least
            # one character, so a token effect beyond it is a broken count.
            per_pass[name] = {"on": was_on, "saving": (n - content_nt[1]) if was_on else (content_nt[1] - n),
                              "changed": True, "chars": abs(len(variant_msgs) - len(sent_msgs))}
            if name == "path_aliases" and was_on:
                without[name] = n
    if not job.get("backfill"):
        _remember(job["session"], counts[0], counts[1], rs.get("bytes_in"), rs.get("bytes_out"))
    vault.record("token_audit", tool="proxy", session_id=job["session"],
                 summary=f"tokens {counts[0]:,} -> {counts[1]:,} "
                         f"({100 * (1 - counts[1] / max(counts[0], 1)):.1f}% saved), {job['why']}",
                 meta={"reason": job["why"], "tokens_original": counts[0], "tokens_sent": counts[1],
                       "bytes_in": rs.get("bytes_in"), "bytes_out": rs.get("bytes_out"),
                       "bg_applied": bool(rs.get("bg_applied")), "bg_cut": rs.get("bg_cut"),
                       "model": orig.get("model"), "seconds": round(time.time() - started, 2),
                       "without": without, "passes": per_pass, "aliases": rs.get("aliases"),
                       "attribution_base": "as_built" if base else "original",
                       "method": "no_thinking", "tokens_original_nt": content_nt[0],
                       "tokens_sent_nt": content_nt[1], "thinking_removed": thinking_removed,
                       # in characters too, so a check can price it at another rate (benchmark)
                       "thinking_chars_removed": thinking_chars,
                       **({"event_id": job["backfill"]} if job.get("backfill") else {})},
                 index=False)
    job["ok"] = True
    if job.get("backfill"):
        return
    try:
        _samples_job(job)
    except Exception:
        pass


def _auth_key(headers: dict) -> str:
    """A short hash of the job's credential, to recognise a refused one again. Memory only,
    never written anywhere."""
    import hashlib
    h = {k.lower(): v for k, v in (headers or {}).items()}
    cred = str(h.get("authorization") or h.get("x-api-key") or "")
    return hashlib.sha256(cred.encode()).hexdigest()[:16]


def _stale_auth(job: dict) -> bool:
    return _auth_key(job.get("headers") or {}) in _bad_auth


# Nothing here turns the audit off: a user who never looks at the stats would lose the live
# measurement for good (2026-12-08: one 401 switched it off for a week, until a restart). A 401
# is usually a login Claude Code has since refreshed: a queued job can hold its copy of the
# headers for up to JOB_MAX_AGE_S. So that credential's jobs are dropped and the next job, with
# Claude Code's new login, counts. Repeated refusals pause the audit, and every pause ends.
AUTH_REFUSED_RUN = 3                    # 401s on different credentials in a row: pause
BACKOFF_REFUSED = (3600, 24 * 3600)      # 400 / 403: our body, or no permission to count
_bad_auth: set[str] = set()


def _on_error(code: int, headers: dict, job: dict) -> None:
    why = f"count_tokens returned {code or 'no response'}"
    if code == 400 and _state.get("last_error"):
        why += f" ({_state['last_error']})"     # the API's reason: field names and indexes, no content
    now = time.time()
    if code == 401:
        key = _auth_key(job.get("headers") or {})
        if key not in _bad_auth:
            _state["refused_run"] = _state.get("refused_run", 0) + 1
            if len(_bad_auth) >= 20:
                _bad_auth.clear()
            _bad_auth.add(key)
        if _state["refused_run"] < AUTH_REFUSED_RUN:
            vault.record("token_audit_error", tool="proxy", session_id=job["session"], index=False,
                         summary=why + "; that login is skipped, the next one counts",
                         meta={"status": code, "paused": False})
            return
        lo, hi = BACKOFF
    elif code in (400, 403):
        lo, hi = BACKOFF_REFUSED
    else:
        lo, hi = BACKOFF
    retry = 0.0
    try:
        retry = float({k.lower(): v for k, v in headers.items()}.get("retry-after") or 0)
    except ValueError:
        pass
    _state["backoff"] = min(max(_state["backoff"] * 2, lo), hi)
    _state["pause_until"] = now + max(retry, _state["backoff"])
    _state["pause_why"] = why
    vault.record("token_audit_error", tool="proxy", session_id=job["session"], index=False,
                 summary=why + f"; pausing {(_state['pause_until'] - now) / 60:.0f} min",
                 meta={"status": code, "paused": True, "until": _state["pause_until"]})


def describe(st: dict | None) -> str:
    """The audit's state in words, from `status()` (here or from the proxy's health)."""
    st = st or {}
    if not st.get("on"):
        return "off (your setting: `tokensaver config set audit on` to measure)"
    p = st.get("paused") or {}
    if p.get("until"):
        left = max(0.0, float(p["until"]) - time.time())
        when = "within a minute" if left < 60 else (f"in {left / 60:.0f} min" if left < 5400
                                                     else f"in {left / 3600:.0f} h")
        return f"paused ({p.get('why')}); measuring again {when}"
    if st.get("disabled"):                  # a proxy from before 2026-12-16
        return f"OFF until the proxy restarts ({st['disabled']}): `tokensaver restart`"
    return "on"


def paused() -> dict:
    """{"until", "why"} while the audit waits out a refusal or a limit, else {}."""
    if _state["pause_until"] > time.time() and _state.get("pause_why"):
        return {"until": _state["pause_until"], "why": _state["pause_why"]}
    return {}
