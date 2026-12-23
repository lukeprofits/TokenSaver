"""What TokenSaver WOULD have saved on this machine's own Claude Code history.

Runs on a plain clone: it reads Claude Code's transcripts
(~/.claude/projects), changes nothing, and needs no proxy, setup or vault.
Every real session (test forks, sessions the proxy already rewrote and
non-Claude sessions left out) is replayed request by request through today's
code, the way the proxy would have handled it:

- the forward passes (`passes.rewrite_messages`, aliases off);
- background compaction (`background.build`, deterministic) at a quiet gap
  over `bg_after_min`, decided like `proxy._decide`: on counted tokens; cold
  cache, apply if smaller; warm, only within `bg_warm_payback_max` requests.
  The kept tail's thinking is stripped from then on, as the proxy does.

Defaults only: the user's own tuned settings are not used, so two people's
numbers are comparable.

Sizes. Plain is the real billed prompt of each request (input + cache read +
cache write, from the transcript: system and tools included). TokenSaver is
plain minus what it removes, counted on every STEP-th request and every
decision with Anthropic's count_tokens endpoint (free; separate rate limit):

    count(original messages, thinking removed) - count(ours, thinking removed)
    + F x (thinking signature characters removed)

F (thinking tokens per signature character) is measured on this machine's
own requests where possible (counted with and without thinking), per model:
first on exact sent requests, then on rebuilt ones; otherwise the fallback
`DEFAULT_SIG_FACTOR` is used, the report says so, and it shows how far a 30%
error in it would move the result. Between counted requests the removal is interpolated within
the same compaction epoch.

Cost, the same model for both: a request reads the previous one's size from
cache unless the gap was over 1h or a compaction was just applied; the rest is
written at 1h; output tokens are the real ones; each request at its own
model's price. The plain side is printed next to the real bill as a check.

Cache keep-alive is replayed with the proxy's own rule (`keepalive.replay_bumps`),
once proven on the machine: kept-warm breaks are priced as reads, every bump is
paid for (also after a session's last request), and trims follow the warm-return
rule. Off when the user turned keep-alive off.

Not modelled (each would move the result a little): re-reads of cut content
(0 measured in a real trial). Fast mode (the default) also leaves out local AI
(about 0.5-1% more where a machine runs it); `full` runs it on each compaction
the replay applies, through the proxy's own code (`proxy.prune_offline`), and
counts every request: hours instead of minutes.

The count calls send the transcripts' messages to Anthropic (who processed
them originally), with the user's own Claude Code login or ANTHROPIC_API_KEY.
Credentials are read in this process and never printed or stored. The result
file holds numbers only: no paths, prompts or content.
"""

from __future__ import annotations

import bisect
import collections
import hashlib
import json
import os
import platform
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import claude_settings, names
from . import __version__, audit, background as bg, cachettl, compress, config, passes, paste, pricing, sim, transcripts

# Tokens per signature char when this machine can't measure (see thinking_factors):
# the one default, kept with its history in background.TOKENS_PER_SIGNATURE_CHAR.
DEFAULT_SIG_FACTOR = bg.TOKENS_PER_SIGNATURE_CHAR
# Claude Code 2.1.334 (2026-12-01): 'auto' auto-compaction is ~400K on 1M-context models and
# compacts at about this size (code.claude.com model-config; rolling out).
AUTO_COMPACT_AT = 367_000
COUNT_URL = "https://api.anthropic.com/v1/messages/count_tokens"
OUT_DIR = names.home() / "benchmark"


# ---- credentials and counting -----------------------------------------------

def credentials() -> tuple[dict, str] | None:
    """(auth headers, where they came from), or None. Never printed."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return {"x-api-key": key}, "ANTHROPIC_API_KEY"
    raw = None
    if platform.system() == "Darwin":
        try:
            raw = subprocess.run(["security", "find-generic-password", "-s", "Claude Code-credentials", "-w"],
                                 capture_output=True, text=True, timeout=20).stdout
        except Exception:
            raw = None
    if not raw:
        p = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")) / ".credentials.json"
        try:
            raw = p.read_text()
        except OSError:
            raw = None
    try:
        token = json.loads(raw)["claudeAiOauth"]["accessToken"] if raw else None
    except (ValueError, KeyError, TypeError):
        token = None
    if not token:
        return None
    return {"authorization": f"Bearer {token}", "anthropic-beta": "oauth-2025-04-20"}, "Claude Code login"


# ---- making a rebuilt history countable ------------------------------------------
#
# count_tokens checks a request the way the API does, but the benchmark sends no tool
# list (the transcripts do not keep it). Two things in real histories then fail, measured
# on a coworker's run (1,102 of 1,544 counts, 2026-11-04), and one failure repeats for
# every later request of that session, since each one carries the same message:
# - server-tool blocks (web search/fetch, MCP connector, code execution, ...: a
#   `server_tool_use` and its `*_tool_result`): rejected without their tool and beta;
# - a tool call without its result at the start of the next message: when Claude calls a
#   server tool and a client tool in one turn, the server result arrives in the next
#   assistant message, after the client result, and an Esc-interrupted call has none.
# So every count goes through `countable`, which applies the same rules to both sides
# (plain and TokenSaver), keeping the measured difference exact: unsupported blocks become
# text holding their JSON, and every tool call gets its result right after it (moved from
# later in the history, or a one-line placeholder when none was recorded).

COUNTABLE_TYPES = {"text", "image", "document", "search_result", "tool_use", "tool_result",
                   "thinking", "redacted_thinking"}
PLACEHOLDER = "[no result recorded]"


def _as_text(block: dict) -> dict:
    body = {k: v for k, v in block.items() if k != "cache_control"}
    return {"type": "text", "text": f"[{block.get('type')}] "
            + json.dumps(body, ensure_ascii=False, separators=(",", ":"))}


def _convert(block, rep: dict, strict: bool = False):
    """One block made countable; nested tool_result content too."""
    if not isinstance(block, dict):
        return block
    t = block.get("type")
    if t == "tool_reference":
        rep["converted"] = rep.get("converted", 0) + 1
        return {"type": "text", "text": f"[tool {block.get('tool_name') or block.get('name') or ''}]"}
    if t not in COUNTABLE_TYPES or (strict and t not in ("text", "tool_use", "tool_result")):
        rep["converted"] = rep.get("converted", 0) + 1
        return _as_text(block)
    if strict:
        # Only the basic fields: whatever extra field the counter refused goes into the text.
        keep = {"text": ("type", "text"), "tool_use": ("type", "id", "name", "input"),
                "tool_result": ("type", "tool_use_id", "content", "is_error")}[t]
        extra = {k: v for k, v in block.items() if k not in keep and k != "cache_control"}
        base = {k: block[k] for k in keep if k in block}
        if t == "tool_result":
            c = base.get("content")
            if isinstance(c, list):
                base["content"] = [x if isinstance(x, dict) and x.get("type") == "text" and set(x) <= {"type", "text"}
                                   else _as_text(x) for x in c]
        if extra:
            rep["converted"] = rep.get("converted", 0) + 1
            if t == "text":
                base["text"] = base.get("text", "") + " " + json.dumps(extra, ensure_ascii=False, separators=(",", ":"))
        return base
    if t == "tool_result" and isinstance(block.get("content"), list):
        return dict(block, content=[_convert(b, rep, strict) for b in block["content"]])
    return dict(block)


def _items(m: dict) -> list:
    c = m.get("content")
    return list(c) if isinstance(c, list) else [{"type": "text", "text": c if isinstance(c, str) else ""}]


def countable(messages: list, strict: dict | set | None = None,
              system_ok: bool = True) -> tuple[list, dict]:
    """(a copy count_tokens accepts, {"converted", "moved", "placeholder", "stray", "duplicate",
    "empty", "merged", "trailing_thinking", "notes_as_text"}). Every rule the counter has refused a
    history for is checked here first, so a known problem never costs a refused count.
    `strict`: canonical-JSON hash of a message a 400 named -> level. 1: only basic block types
    and fields (a system message: user text); 2: every block of it as text (its tool calls too,
    so their results become text as well). A set means level 1 for each.
    `system_ok`: False for a model that takes no system messages; Claude Code sends that model
    each note as user text in `<system-reminder>` (Haiku 4.5, 2026-12-21), and so is it here."""
    rep: dict = {}
    levels = dict.fromkeys(strict, 1) if isinstance(strict, set) else (strict or {})
    out = []
    seen_calls: set = set()
    for n, m in enumerate(messages):
        lvl = levels.get(_msg_hash(m), 0) if levels else 0
        role = m.get("role")
        items = _items(m)
        if role == "system" and (lvl or not system_ok):
            rep["notes_as_text"] = rep.get("notes_as_text", 0) + 1
            role = "user"
            if not system_ok:
                items = [dict(b, text=f"<system-reminder>\n{b['text']}\n</system-reminder>")
                         if isinstance(b, dict) and b.get("type") == "text" else b for b in items]
        content = []
        for b in items:
            if lvl >= 2 and isinstance(b, dict) and b.get("type") != "text":
                rep["converted"] = rep.get("converted", 0) + 1
                b = _as_text(b)
            b = _convert(b, rep, lvl >= 1)
            if not isinstance(b, dict):
                continue
            t = b.get("type")
            if t == "text" and not str(b.get("text") or "").strip():
                rep["empty"] = rep.get("empty", 0) + 1          # "text content blocks must be non-empty"
                continue
            if t in ("thinking", "redacted_thinking") and role != "assistant":
                rep["converted"] = rep.get("converted", 0) + 1
                b = _as_text(b)
            if t == "tool_use":
                if b.get("id") in seen_calls:                  # "`tool_use` ids must be unique"
                    rep["duplicate"] = rep.get("duplicate", 0) + 1
                    continue
                seen_calls.add(b.get("id"))
            content.append(b)
        if out and out[-1]["role"] == role:                     # roles must alternate
            rep["merged"] = rep.get("merged", 0) + 1
            out[-1]["content"] += content
        else:
            out.append({"role": role, "content": content, "_src": n})
    # Pairing: the results for an assistant message's tool calls lead the next user message.
    i = 0
    while i < len(out):
        m = out[i]
        if m["role"] != "assistant":
            if m["role"] == "user":
                prev_ids = ({b.get("id") for b in out[i - 1]["content"] if isinstance(b, dict) and b.get("type") == "tool_use"}
                            if i and out[i - 1]["role"] == "assistant" else set())
                fixed = []
                for b in m["content"]:
                    if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id") not in prev_ids:
                        rep["stray"] = rep.get("stray", 0) + 1
                        b = _as_text(b)
                    fixed.append(b)
                m["content"] = fixed
            i += 1
            continue
        ids = [b.get("id") for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_use"]
        if not ids:
            i += 1
            continue
        if i + 1 >= len(out) or out[i + 1]["role"] != "user":
            out.insert(i + 1, {"role": "user", "content": [], "_src": None})
        nxt = out[i + 1]
        have = {b.get("tool_use_id"): b for b in nxt["content"]
                if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id") in ids}
        for tid in ids:
            if tid in have:
                continue
            found = None
            for j in range(i + 2, len(out)):
                for k, b in enumerate(out[j]["content"]):
                    if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id") == tid:
                        found = out[j]["content"].pop(k)
                        break
                if found:
                    break
            if found:
                rep["moved"] = rep.get("moved", 0) + 1
                have[tid] = found
            else:
                rep["placeholder"] = rep.get("placeholder", 0) + 1
                have[tid] = {"type": "tool_result", "tool_use_id": tid, "content": PLACEHOLDER}
        rest = [b for b in nxt["content"] if not (isinstance(b, dict) and b.get("type") == "tool_result"
                                                  and b.get("tool_use_id") in have)]
        nxt["content"] = [have[t] for t in ids] + rest
        i += 1
    # "The final block in an assistant message cannot be `thinking`" (a coworker's Sonnet
    # 5.5 transcript, 2026-11-25: thinking after a parallel tool call). Trailing thinking
    # is reasoning nothing follows from in this history, so it goes.
    for m in out:
        while m["role"] == "assistant" and m["content"] and isinstance(m["content"][-1], dict) \
                and m["content"][-1].get("type") in ("thinking", "redacted_thinking"):
            m["content"].pop()
            rep["trailing_thinking"] = rep.get("trailing_thinking", 0) + 1
    # A message left empty by a move is not sent empty; `_src` (where each came from) is
    # kept aside for the caller.
    kept: list = []
    for m in out:
        if not m["content"]:
            continue
        if kept and kept[-1]["role"] == m["role"]:            # an empty one between them is gone
            rep["merged"] = rep.get("merged", 0) + 1
            kept[-1]["content"] += m["content"]
        else:
            kept.append(m)
    # Claude Code's notes (`transcripts.NOTE_TYPES`) are system messages, which the API takes
    # only right after a user turn and before a reply (or last). Checked here, after every repair
    # above: a reply of thinking only (interrupted) is emptied and dropped, which left its note
    # before the next user turn, and every later count in that history refused (2026-12-21: 116
    # requests in one session, 257 in another). A misplaced note is counted as user text, after
    # that turn's tool results.
    out = []
    for i, m in enumerate(kept):
        if m["role"] == "system" and not (
                i and kept[i - 1]["role"] == "user"
                and (i == len(kept) - 1 or kept[i + 1]["role"] == "assistant")):
            rep["notes_as_text"] = rep.get("notes_as_text", 0) + 1
            m = dict(m, role="user")
        if out and out[-1]["role"] == m["role"] == "user":
            rep["merged"] = rep.get("merged", 0) + 1
            both = out[-1]["content"] + m["content"]
            out[-1]["content"] = ([b for b in both if isinstance(b, dict) and b.get("type") == "tool_result"]
                                  + [b for b in both if not (isinstance(b, dict) and b.get("type") == "tool_result")])
        else:
            out.append(m)
    rep["_origin"] = [m.pop("_src") for m in out]
    return out, rep


def _msg_hash(m: dict) -> str:
    return hashlib.sha1(json.dumps(m, sort_keys=True).encode()).hexdigest()


def _countable(x):
    """Back-compat: the countable copy only."""
    if isinstance(x, list) and all(isinstance(m, dict) and "role" in m for m in x):
        return countable(x)[0]
    return _convert(x, {}) if isinstance(x, dict) else x


BUILTIN_TOOLS = {"Bash", "BashOutput", "KillShell", "Read", "Edit", "MultiEdit", "Write", "Glob", "Grep",
                 "WebFetch", "WebSearch", "Task", "Agent", "TodoWrite", "NotebookEdit", "ExitPlanMode",
                 "EnterPlanMode", "ToolSearch", "Skill", "AskUserQuestion", "Monitor", "LSP"}


def shape(messages: list, index: int | None) -> list:
    """Roles and block types around `index`, safe to share: no text, inputs or results;
    tool names only for Claude Code's own tools ("mcp" / "other" otherwise)."""
    if index is None:
        return []
    out = []
    for j in range(max(0, index - 2), min(len(messages), index + 2)):
        m = messages[j]
        prev = messages[j - 1] if j else None
        nxt = messages[j + 1] if j + 1 < len(messages) else None
        blocks = []
        for b in _items(m):
            if not isinstance(b, dict):
                continue
            d = {"type": b.get("type")}
            name = b.get("name")
            if name:
                d["tool"] = name if name in BUILTIN_TOOLS else ("mcp" if str(name).startswith("mcp__") else "other")
            if b.get("type") == "tool_use":
                d["result_next"] = bool(nxt) and any(isinstance(x, dict) and x.get("tool_use_id") == b.get("id")
                                                     for x in _items(nxt))
            if b.get("type") == "tool_result":
                d["call_before"] = bool(prev) and any(isinstance(x, dict) and x.get("id") == b.get("tool_use_id")
                                                      for x in _items(prev))
            blocks.append(d)
        out.append({"index": j, "role": m.get("role"), "blocks": blocks})
    return out


# ---- counting -----------------------------------------------------------------

# How long one count waits for a rate limit before it is given up. A sample (one request of
# the session, the rest interpolated) waits a minute: on this machine counting every 8th request
# instead of every one moved the result by ~0.1 point, so a few skipped samples cost little,
# while waiting hours would make the benchmark useless. A count that DECIDES something (a
# compaction) waits longer, since without it the replay could not decide at all.
SAMPLE_BUDGET_S = 60
RATE_BUDGET_S = 15 * 60
# After a count gives up, this many optional samples are skipped before one is tried again,
# doubling while they keep giving up. Counted in samples, not seconds: skipping one takes
# milliseconds, so a 120-second pause skipped 470 of them (2026-12-23: two counts lost to a
# closed laptop, and most of two sessions guessed).
EASE_FIRST, EASE_MAX = 3, 24
_MSG_INDEX = re.compile(r"messages\.(\d+)")
NO_SYSTEM = "role 'system' is not supported on this model"


class Counter:
    """count_tokens, paced and patient. Rate limits (429), overload (5xx) and network errors
    are waited out: Anthropic's `retry-after` is honoured, the pace follows its
    `anthropic-ratelimit-requests-*` headers (the limit is shared by everyone on one
    account), and backoff has random jitter so many people do not retry in lockstep. Only
    a count still blocked after RATE_BUDGET_S is given up, and it is reported as rate
    limited, never mixed with a rejected request."""

    def __init__(self, auth: dict, rate_per_s: float = 5.0, sleep=time.sleep, refresh=None):
        self.headers = dict(auth, **{"anthropic-version": "2023-06-01", "content-type": "application/json"})
        # A run takes 10-20 minutes and Claude Code refreshes its login meanwhile, revoking the
        # token read at the start (2026-11-17: 1,268 of 2,404 counts "401 OAuth access token has
        # been revoked"). `refresh() -> auth headers | None` reads the login again on a 401.
        self.refresh, self.auth_lock, self.refreshed = refresh, threading.Lock(), 0
        self.gap, self.next_at, self.lock, self.sleep = 1.0 / rate_per_s, 0.0, threading.Lock(), sleep
        self.calls = self.failed = self.rate_limited = self.attempts = self.skipped_busy = 0
        self._skip = self._ease = 0              # samples still to skip; the last run of skips
        self.gave_up: dict[str, int] = {}        # why counts gave up: network, 429, overloaded
        # Time spent waiting for Anthropic's rate limit (pacing and backoff), and when that was
        # last said: one silent session took 55 minutes on 2026-12-15 and looked hung.
        self.waited_s, self._unsaid_s, self.say = 0.0, 0.0, print
        self._waiting, self._wait_start = 0, 0.0
        self.errors: dict[str, int] = {}
        self.repairs: dict[str, int] = {}
        self.repaired_sessions = 0
        self.rejections: list[dict] = []
        self.strict: dict[str, int] = {}
        self.escalated: dict[int, int] = {}      # strict level -> messages raised to it
        self.no_system: set = set()              # models whose counts refused a system message

    def __call__(self, model: str, messages: list, thinking: bool = False, patient: bool = False) -> int | None:
        self.calls += 1
        budget = RATE_BUDGET_S if patient else SAMPLE_BUDGET_S
        first = None
        for attempt in range(5):
            fixed, rep = countable(messages, self.strict, system_ok=model not in self.no_system)
            body = audit.payload(json.dumps({"model": model, "messages": fixed}).encode(),
                                 no_thinking=not thinking)
            tokens, err = self.count_body(body, budget=budget)
            if tokens is not None:
                with self.lock:
                    if not self._skip:
                        self._ease = 0           # counting works again
            if tokens is None and NO_SYSTEM in err and model not in self.no_system:
                # Haiku 4.5 (2026-12-21): Claude Code sends it no system messages, so neither
                # does any later count for this model. The counter decides, not a list of names.
                self.no_system.add(model)
                continue
            if tokens is not None:
                for k, v in rep.items():
                    if not k.startswith("_"):
                        self.repairs[k] = self.repairs.get(k, 0) + v
                if first:
                    self._reject(*first, recovered=True)   # counted, but worth fixing at the source
                return tokens
            m = _MSG_INDEX.search(err)
            if err.startswith("400") and first is None:
                # The shape as first refused (later tries are stricter and would hide the cause).
                first = (err, shape(body["messages"], int(m.group(1)) if m else None))
            if err.startswith("400") and m:
                # Make the named message stricter, for this and every later count: first only
                # basic blocks and fields, then all of it as text. Text always counts, so a
                # history shape not seen before costs a retry, not the count.
                idx = int(m.group(1))
                origin = rep.get("_origin") or []
                src = origin[idx] if idx < len(origin) else None
                h = _msg_hash(messages[src]) if src is not None else None
                if h is not None and self.strict.get(h, 0) < 2:
                    self.strict[h] = self.strict.get(h, 0) + 1
                    self.escalated[self.strict[h]] = self.escalated.get(self.strict[h], 0) + 1
                    continue
            break
        if err.startswith("rate limited"):
            self.rate_limited += 1
            why = "network" if "network" in err else "overloaded" if "overloaded" in err else "rate limit"
            with self.lock:
                self.gave_up[why] = self.gave_up.get(why, 0) + 1
                if not self._skip:               # the two counts of a pair give up together: once
                    self._ease = min(self._ease * 2 or EASE_FIRST, EASE_MAX)
                    self._skip = self._ease
        else:
            self.failed += 1
            self.errors[err] = self.errors.get(err, 0) + 1
            m = _MSG_INDEX.search(err)
            self._reject(*(first or (err, shape(body["messages"], int(m.group(1)) if m else None))))
        return None

    def _reject(self, err: str, where: list, recovered: bool = False) -> None:
        """Keep up to 5 refusals of each kind (failed / recovered by a retry), one per error."""
        kind = [r for r in self.rejections if bool(r.get("recovered")) == recovered]
        key = re.sub(r"\d+", "N", err)
        if len(kind) < 5 and not any(re.sub(r"\d+", "N", r["error"]) == key for r in kind):
            self.rejections.append(dict({"error": err, "shape": where}, **({"recovered": True} if recovered else {})))

    def _pace(self, headers) -> None:
        h = {k.lower(): v for k, v in (headers or {}).items()}
        try:
            rem = int(h.get("anthropic-ratelimit-requests-remaining"))
        except (TypeError, ValueError):
            return
        reset = audit._parse_reset(h.get("anthropic-ratelimit-requests-reset"))
        if reset is None:
            return
        left = max(reset - time.time(), 0.0)
        # Spread what is left of the window evenly; with a few left, wait for the window.
        spacing = left / rem if rem > 2 else left + 1
        with self.lock:
            self.next_at = max(self.next_at, time.time() + min(spacing, left + 1))

    SAY_AFTER_S = 60             # say so once this much waiting has gone unreported

    def _wait(self, seconds: float) -> None:
        """Sleep for the rate limit, counted, and said now and then so a run never looks hung."""
        if seconds <= 0:
            return
        # Wall-clock time with at least one count waiting (the two counts of a pair run side
        # by side, so summing each sleep would count the same minute twice).
        with self.lock:
            if not self._waiting:
                self._wait_start = time.time()
            self._waiting += 1
        try:
            self.sleep(seconds)
        finally:
            with self.lock:
                self._waiting -= 1
                if not self._waiting:
                    spent = max(time.time() - self._wait_start, 0.0)
                    self.waited_s += spent
                    self._unsaid_s += spent
                say = self._unsaid_s >= self.SAY_AFTER_S
                if say:
                    self._unsaid_s = 0.0
            if say:
                try:
                    self.say(f"    still counting: waited {self.waited_s / 60:.0f} min so far for "
                             f"Anthropic's rate limit (count_tokens); results are unaffected", flush=True)
                except Exception:
                    pass

    def skip_optional(self) -> bool:
        """Whether to skip this optional sample, because counts just gave up. Asking uses up
        one skip."""
        with self.lock:
            if not self._skip:
                return False
            self._skip -= 1
            return True

    def count_body(self, body: dict, beta: str | None = None,
                   budget: float | None = None) -> tuple[int | None, str]:
        """(input tokens, "") or (None, "<status> <message>" | "rate limited ...")."""
        def build():
            h = dict(self.headers)
            if beta:
                h["anthropic-beta"] = ",".join(x for x in (h.get("anthropic-beta"), beta) if x)
            return h
        headers = build()
        # The monotonic clock stops while the machine sleeps; the wall clock counted a closed
        # laptop's 12 minutes as waiting, and the count gave up without one retry.
        start, attempt, err, renewed = time.monotonic(), 0, "no response", False
        while True:
            with self.lock:
                wait = max(self.next_at, 0) - time.time()
                self.next_at = max(self.next_at, time.time()) + self.gap
            if wait > 0:
                self._wait(wait)
            self.attempts += 1
            req = urllib.request.Request(COUNT_URL, data=json.dumps(body).encode(), headers=headers,
                                         method="POST")
            retry_after = None
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    self._pace(r.headers)
                    return json.loads(r.read())["input_tokens"], ""
            except urllib.error.HTTPError as e:
                self._pace(e.headers)
                if e.code == 401 and not renewed and self._renew(headers):
                    renewed, headers = True, build()
                    continue
                if e.code not in (429, 500, 502, 503, 504, 529):
                    try:
                        msg = (json.loads(e.read()).get("error") or {}).get("message", "")[:200]
                    except Exception:
                        msg = ""
                    return None, f"{e.code} {msg}"
                err = f"rate limited ({e.code})" if e.code == 429 else f"rate limited (overloaded {e.code})"
                try:
                    retry_after = float(e.headers.get("retry-after"))
                except (TypeError, ValueError):
                    retry_after = None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                err = f"rate limited (network: {type(e).__name__})"
            attempt += 1
            backoff = retry_after if retry_after is not None else min(60.0, 2.0 ** attempt)
            backoff *= 1 + random.random() * 0.5               # jitter: not everyone at once
            # One retry whatever a lost connection took (a hung request alone can use the budget).
            if (attempt > 1 or not err.startswith("rate limited (network")) and \
                    time.monotonic() - start + backoff > (budget if budget is not None else RATE_BUDGET_S):
                return None, err
            self._wait(backoff)

    def _renew(self, used: dict) -> bool:
        """After a 401: the login read again, if it changed (another thread may have
        renewed it already). Whether there is a different one to retry with."""
        if not self.refresh:
            return False
        key = lambda h: (h.get("authorization"), h.get("x-api-key"))
        with self.auth_lock:
            if key(self.headers) != key(used):
                return True                       # renewed meanwhile by another count
            try:
                cred = self.refresh()
            except Exception:
                cred = None
            auth = cred[0] if isinstance(cred, tuple) else cred
            if not auth or key(auth) == key(used):
                return False
            for k in ("authorization", "x-api-key"):
                self.headers.pop(k, None)
            self.headers.update(auth)
            self.refreshed += 1
            return True


def _pair(fn, a, b, patient: bool = False):
    """fn on both, in parallel. `patient`: the counter may wait longer for a rate limit
    (the count decides something, e.g. a compaction, rather than being one sample of many)."""
    if patient and _takes_patient(fn):
        inner = fn
        fn = lambda m: inner(m, patient=True)
    out = [None, None]
    t = threading.Thread(target=lambda: out.__setitem__(1, fn(b)))
    t.start()
    out[0] = fn(a)
    t.join()
    return out


def _takes_patient(fn) -> bool:
    import inspect
    try:
        return "patient" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# ---- thinking factor ----------------------------------------------------------

# What the factor is: the tokens Anthropic bills for Claude's earlier reasoning
# ("thinking"), per character of the signature it travels with. The benchmark
# needs it for the thinking TokenSaver removes (the tail of a break-time trim);
# the plain side is the transcript's real usage and never uses it.
#
# Measured by counting a request with and without its thinking. On Opus 5.5+
# thinking counts only on the exact bytes first sent (system, tools and every
# earlier message), so requests rebuilt from transcripts read ~0. Source A uses
# the exact sent requests TokenSaver keeps (the stored request with the sent-
# bytes ledger's messages: `_rewrite` changes only `messages`), and proves each
# count included the thinking with the binding check set to "error".
BINDING_BETA = "thinking-binding-controls-2026-08-01"
MIN_SIG_CHARS = 20_000
FACTOR_BOUNDS = (0.02, 0.5)


def _sent_requests(per_model: int = 4) -> dict[str, list[tuple[dict, int]]]:
    """{model: [(count_tokens body as sent, signature chars)]} from this machine's
    TokenSaver history: first the thinking-rate samples (`thinking`, kept 30
    days), then each session's latest main request whose messages the ledger
    holds (the 7-day debug copies). Read-only; nothing leaves the machine here."""
    import sqlite3
    from . import thinking, vault
    out: dict[str, list] = {}
    seen: set = set()
    for session, e in sorted(thinking._index()["samples"].items(), key=lambda kv: -kv[1].get("stored_at", 0)):
        sample = thinking.load(session)
        model = (sample or {}).get("model") or ""
        if sample and len(out.setdefault(model, [])) < per_model:
            out[model].append((sample, e.get("sig_chars") or bg._signature_chars(sample["messages"])))
            seen.add(thinking._safe(session))
    state = vault.VAULT_DIR / "proxy_state"
    if not state.is_dir() or not vault.DB_PATH.exists():
        return out
    try:
        conn = sqlite3.connect(f"file:{vault.DB_PATH}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        return out
    try:
        for led_path in sorted(state.glob("*.bg.sent.json"), key=lambda p: -p.stat().st_mtime):
            try:
                sent = json.loads(led_path.read_text()).get("sent")
            except (OSError, ValueError):
                continue
            if not isinstance(sent, list) or bg._signature_chars(sent) < MIN_SIG_CHARS:
                continue
            session = led_path.name[:-len(".bg.sent.json")]
            if session in seen:
                continue                        # already measured from its sample
            for (eid,) in conn.execute("SELECT id FROM events WHERE kind='api_request' AND session_id=? "
                                       "ORDER BY id DESC LIMIT 5", (session,)):
                got = vault.read(eid)
                meta = vault.read_meta(eid) or {}
                if not got or meta.get("request_class") not in (None, "main") or meta.get("status") != 200:
                    continue
                rw = meta.get("rewrite") or {}
                if rw.get("fallback") or rw.get("error") or meta.get("thinking_dropped"):
                    break                       # this session's thinking is not known good
                try:
                    req = json.loads(got[1])
                except ValueError:
                    continue
                if len(req.get("messages") or []) != len(sent):
                    continue                    # not the request the ledger holds
                body = audit.payload(json.dumps(dict(req, messages=sent)).encode())
                model = req.get("model") or ""
                if body and len(out.setdefault(model, [])) < per_model:
                    out[model].append((body, bg._signature_chars(sent)))
                break
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return out


def _measure_sent(body: dict, sig: int, count: Counter) -> tuple[float | None, str]:
    """(tokens per signature char, "") on one exact sent request, or (None, why):
    the same measurement the proxy makes continuously (`audit.measure_thinking`)."""
    extra = ",".join(audit.body_betas(body))     # the vault keeps the body, not its headers

    def counted(b, beta):
        return count.count_body(b, ",".join(x for x in (beta, extra) if x))
    got = audit.measure_thinking(body, counted)
    return got["factor"], got["why"]


def thinking_factors(sessions: list, count: Counter, per_model: int = 4) -> dict[str, dict]:
    """{model: {"value", "source": "sent" | "rebuilt" | "fallback", "n", "how"}}.
    First the proxy's own continuous measurements on this machine (enough of
    them for that model), then source A (exact sent requests, measured now),
    then source B (requests rebuilt from transcripts: fine for models without
    byte binding), then the fallback."""
    out: dict[str, dict] = {}
    tried: dict[str, list[str]] = {}            # why sent requests did not measure, per model
    models = {d.session.primary_model for d in sessions} | set(_sent_requests(per_model))
    for model in models:
        try:
            v, why, info = audit.signature_factor(model)
        except Exception:
            continue
        if info["source"] == "measured":
            out[model] = {"value": v, "source": "weekly", "n": info["n"],
                          "how": f"TokenSaver's weekly measurements on this machine: {info['n']} sent requests, "
                                 f"{info['sessions']} sessions"}
    for model, items in _sent_requests(per_model).items():
        if model in out:
            continue
        results = [_measure_sent(b, s, count) for b, s in items]
        good = [r for r, _ in results if r is not None]
        tried[model] = [why for r, why in results if r is None]
        if good:
            out[model] = {"value": sorted(good)[len(good) // 2], "source": "sent", "n": len(good),
                          "how": f"measured on this machine: {len(good)} sent requests, thinking verified valid"}
    picks: dict[str, list] = {}
    for d in sessions:
        messages, reqs = transcripts.api_history(d.session.path)
        if not reqs:
            continue
        entry = reqs[len(reqs) * 2 // 3]
        hist = transcripts.request_messages(messages, entry)
        sig = bg._signature_chars(hist)
        model = entry[1].model
        if model not in out and sig > MIN_SIG_CHARS and len(picks.setdefault(model, [])) < per_model:
            picks[model].append((hist, sig))
    for model, items in picks.items():
        ratios = []
        for hist, sig in items:
            w, wo = _pair(lambda t: count(model, hist, thinking=t), True, False)
            if w and wo and w > wo:
                ratios.append((w - wo) / sig)
        good = [r for r in ratios if FACTOR_BOUNDS[0] <= r <= FACTOR_BOUNDS[1]]
        if good:
            out[model] = {"value": sorted(good)[len(good) // 2], "source": "rebuilt", "n": len(good),
                          "how": f"measured on this machine: {len(good)} rebuilt requests"}
        else:
            out[model] = {"value": DEFAULT_SIG_FACTOR, "source": "fallback", "n": 0,
                          "how": "fallback: TokenSaver's default (Opus 5.5, measured on one machine); not measurable here"}
    for model, whys in tried.items():
        if whys and out.get(model, {}).get("source") != "sent":
            fa = out.setdefault(model, {"value": DEFAULT_SIG_FACTOR, "source": "fallback", "n": 0,
                                        "how": "fallback: TokenSaver's default (Opus 5.5, measured on one machine)"})
            fa["how"] += f"; {len(whys)} sent request(s) tried: " + "; ".join(sorted(set(whys)))
    return out


# ---- one session ----------------------------------------------------------------

def _user_texts(messages: list):
    """The developer's own text blocks (no system reminders)."""
    for m in messages:
        if m.get("role") != "user":
            continue
        c = m.get("content")
        for b in [{"type": "text", "text": c}] if isinstance(c, str) else c or []:
            t = b.get("text") if isinstance(b, dict) and b.get("type") == "text" else None
            if t and not t.lstrip().startswith("<system-reminder>"):
                yield t


def _pasted(text: str) -> str:
    """The qualifying pasted regions of one text, joined ("" when none)."""
    spans, _ = paste.regions(text) if len(text) >= paste.MIN_CHARS else ([], {})
    lines = text.split("\n")
    return "\n".join("\n".join(lines[a:b]) for a, b in spans)


def _lost(old: list, kept_text: str, later: list) -> dict[str, int]:
    """Quality of a trim that cut pastes, judged on what really happened next: of the hard
    details (`compress.details`: names, paths, numbers, ids) the trim left out, how many
    did Claude or the developer use again after it. The same for the tool output the
    trim cuts today (already measured safe), as the yardstick. Counts only."""
    used: set[str] = set()
    for m in later:
        c = m.get("content")
        for b in [{"type": "text", "text": c}] if isinstance(c, str) else c or []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text" and not (b.get("text") or "").lstrip().startswith("<system-reminder>"):
                used |= compress.details(b.get("text") or "")
            elif b.get("type") == "tool_use":
                used |= compress.details(json.dumps(b.get("input"), ensure_ascii=False))
    kept = compress.details(kept_text)
    pasted = set().union(*(compress.details(_pasted(t)) for t in _user_texts(old))) if old else set()
    tool: set[str] = set()
    for m in old:
        for b in m.get("content") if isinstance(m.get("content"), list) else []:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                c = b.get("content")
                tool |= compress.details(c if isinstance(c, str) else "\n".join(
                    x.get("text") or "" for x in c or [] if isinstance(x, dict)))
    # Short details ("10", "ok") recur by chance and would read as used again; 3+ characters.
    real = lambda xs: {x for x in xs if len(x) >= 3}
    p_gone, t_gone = real(pasted - kept), real(tool - kept - pasted)
    return {"paste_cut": len(p_gone), "paste_lost": len(p_gone & used),
            "tool_cut": len(t_gone), "tool_lost": len(t_gone & used)}


def paste_scan(messages: list) -> dict:
    """Big pastes in a session's history: how many qualify for `bg_trim_pastes`, and why the
    others were left alone (counts only)."""
    out = {"qualifying": 0, "left_alone": {}}
    for t in _user_texts(messages):
        if len(t) < paste.MIN_CHARS and t.count("\n") < paste.MIN_LINES:
            continue
        spans, left = paste.regions(t)
        out["qualifying"] += len(spans)
        for k, v in left.items():
            out["left_alone"][k] = out["left_alone"].get(k, 0) + v
    return out


def _soft(fn, *args) -> list[str]:
    """A report section that must never cost the run: a failure becomes one line."""
    try:
        return fn(*args)
    except Exception as exc:
        return [f" {fn.__name__.replace('_lines', '')}: not reported ({type(exc).__name__})"]   # no text: the file is shared


def pastes_lines(rows: list[dict], with_pastes: dict, scans: dict) -> list[str]:
    """What cutting giant pasted logs in trims would change on this history, and what it
    lost (`bg_trim_pastes`, off by default): the evidence to turn it on or not."""
    q = sum(s["qualifying"] for s in scans.values())
    left: dict[str, int] = {}
    for s in scans.values():
        for k, v in s["left_alone"].items():
            left[k] = left.get(k, 0) + v
    alone = ", ".join(f"{k} x{v}" for k, v in sorted(left.items(), key=lambda kv: -kv[1]))
    if not q:
        return [f" giant pastes (200+ lines of logs or data): none here"
                + (f"; big pastes left alone: {alone}" if alone else "")]
    by = {r["session"]: r for r in rows if "skipped" not in r}
    pairs = [(by[s], v) for s, v in with_pastes.items() if s in by and "skipped" not in v]
    out = [f" giant pastes (200+ lines of logs or data): {q} in {sum(1 for x in scans.values() if x['qualifying'])} "
           f"sessions" + (f"; left alone: {alone}" if alone else "")]
    if pairs:
        # today's version with and without the setting (for a session through TokenSaver,
        # `ours_cost` is its bill, which the setting cannot change)
        today = lambda r: r.get("today_cost", r["ours_cost"])
        plain = sum(a["plain_cost"] for a, _ in pairs)
        off, on = sum(today(a) for a, _ in pairs), sum(today(b) for _, b in pairs)
        n_off, n_on = sum(a["compactions"] for a, _ in pairs), sum(b["compactions"] for _, b in pairs)
        total_plain = sum(r["plain_cost"] for r in by.values())
        total_off = sum(today(r) for r in by.values())
        out.append(f"   cutting them in trims (`bg_trim_pastes`, off by default): those sessions "
                   f"{_pct(off, plain):.1f}% -> {_pct(on, plain):.1f}% cheaper, all sessions "
                   f"{_pct(total_off, total_plain):.1f}% -> {_pct(total_off - off + on, total_plain):.1f}% "
                   f"({_usd(off - on)}); trims applied {n_off} -> {n_on}")
        lost = [t["lost"] for _, b in pairs for t in b.get("trims") or [] if t.get("lost")]
        tot = {k: sum(x[k] for x in lost) for k in ("paste_cut", "paste_lost", "tool_cut", "tool_lost")}
        share = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"
        out.append(f"   quality, on what was used after each break: of {tot['paste_cut']:,} details cut from "
                   f"pastes, {tot['paste_lost']:,} were used again ({share(tot['paste_lost'], tot['paste_cut'])}); "
                   f"tool output cut by today's trims: {tot['tool_lost']:,} of {tot['tool_cut']:,} "
                   f"({share(tot['tool_lost'], tot['tool_cut'])})")
    return out


def _parts(messages: list) -> dict[str, int]:
    """Characters of `messages` by kind: what a trim had to work with (numbers only)."""
    out: dict[str, int] = {}

    def add(kind, n):
        if n:
            out[kind] = out.get(kind, 0) + n
    for m in messages:
        content = m.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            t = b.get("type")
            if t == "text":
                text = b.get("text") or ""
                add("reminders" if text.lstrip().startswith("<system-reminder>")
                    else "user text" if m.get("role") == "user" else "assistant text", len(text))
            elif t in ("thinking", "redacted_thinking"):
                add("thinking", len(b.get("thinking") or "") + len(b.get("signature") or b.get("data") or ""))
            elif t == "tool_use":
                add("tool calls", len(json.dumps(b.get("input"), ensure_ascii=False)))
            elif t == "tool_result":
                c = b.get("content")
                add("tool output", len(c) if isinstance(c, str)
                    else sum(len(x.get("text") or "") for x in c or [] if isinstance(x, dict)))
            elif t in ("image", "document"):
                add("images and files", len(json.dumps(b, ensure_ascii=False)))
            elif t in ("tool_addition", "tool_removal"):
                add("tool changes (kept)", len(json.dumps(b, ensure_ascii=False)))
            else:
                add("other", len(json.dumps(b, ensure_ascii=False)))
    return out


def replay(d, count: Counter, step: int, after_s: float, payback: float, factor: float,
           transform=None, prune=None, keepalive_ends: dict | None = None,
           main_ttl: str | None = None, pastes: bool = False) -> dict:
    """One session. `transform(k, hist) -> messages` replaces tokensaver's
    rewrite with another tool's (experiments use it for Headroom); then no
    compaction is emulated. `prune(cand, hist) -> cand` (`--benchmark full`)
    runs the local AI stages on each compaction the replay applies; the
    decision to apply is made on the rules-only compaction, as the proxy does.
    `keepalive_ends` (the user's day ends): cache keep-alive replayed with the
    proxy's own rule (`keepalive.replay_bumps`): a break kept warm is priced as a
    cache read and its trim decided as on a warm return; every bump is paid for,
    including after a session's last request, where nobody came back.
    `main_ttl` ("1h"): the cache lifetime TokenSaver sets for the main conversation
    (`cachettl.choose`); the TokenSaver side is priced and decided with it, plain Claude Code
    keeps the lifetime each request really had.
    `pastes`: trims also cut giant pasted logs (`bg_trim_pastes`); each applied trim then
    records which details it cut that were used again after the break (`_lost`)."""
    from . import keepalive as ka
    kept_warm: set[int] = set()
    bump_events: list[tuple[int, int]] = []     # (request the bumps followed, how many)
    returned = False
    tinfo: dict = {}
    messages, entries = transcripts.api_history(d.session.path, tinfo)
    if not entries:
        return {"skipped": "no billed requests"}
    # When Claude Code compacted the history during a break (it does so by itself about 55
    # minutes in): live, keep-alive stops holding the session there (the old cache is dead).
    compacted_at = {start: sim._ts(ts) for start, ts in tinfo.get("boundaries") or [] if ts}
    reqs = [e[1] for e in entries]
    model = d.session.primary_model
    # Script shortening only where the live proxy would do it (`passes.scripts_on`).
    exclude = () if passes.scripts_on(model, config.get("script_shortening")) else ("heredocs",)
    prices = [pricing.price_for(r.model) or d.price for r in reqs]
    # Each request's cache lifetime, from what its usage says it wrote (`cachettl`): a request
    # reads the previous one's entry while the gap is within that entry's lifetime.
    ttls = cachettl.per_request(reqs)
    ours_ttls = [main_ttl] * len(reqs) if main_ttl else ttls
    expired = lambda k, gap, t=ttls: k > 0 and gap > cachettl.seconds(t[k - 1])
    removed_at: dict[int, int] = {}
    sig_at: dict[int, int] = {}    # thinking signature chars TokenSaver removed (priced by `factor`)
    epochs: list[int] = []
    applied, epoch, decisions, applied_at = None, 0, 0, []
    trims: list[dict] = []         # every priced trim decision, applied or not (numbers only)
    no_trim: dict[str, int] = {}   # breaks where no trim was priced, by reason
    failed = 0                     # counts Anthropic refused for this session

    # A session that went through TokenSaver: its usage numbers are what TokenSaver sent, so
    # plain Claude Code's size is rebuilt from the original messages (Claude Code's transcript
    # keeps them as written): Anthropic's count of them plus the session's fixed part (system
    # prompt and tools), measured where TokenSaver could not have trimmed anything but the
    # small every-message passes: before the session's first break (no compaction yet), as
    # its real size minus the count of the same messages rewritten that way.
    through = bool(getattr(d, "through_ts", False))
    # What the live proxy billed for this session (`bill.compute`, the one accounting core),
    # and per transcript request, the vault row it matches (by usage): the trim live had in
    # force there and whether live rewrote its cache.
    live_bill = None
    live_at: list = [None] * len(reqs)
    if through:
        try:
            from . import bill
            live_bill = bill.compute(session_prefix=d.session.path.stem).sessions.get(d.session.path.stem)
        except Exception:
            live_bill = None
        if live_bill:
            by_usage: dict = {}
            for row in live_bill.get("main") or []:
                by_usage.setdefault(row["usage"], []).append(row)
            for k, r in enumerate(reqs):
                hits = by_usage.get((r.read, r.write, r.out))
                if hits:
                    live_at[k] = hits.pop(0)
    plain_at: dict[int, int] = {}
    # The floor is measured per Claude Code history (each compaction it makes starts one), before
    # that history's first break. Claude Code now sends its own notes as mid-conversation system
    # messages that its transcript doesn't keep, the biggest the file views it restores after a
    # compaction (28-48K characters, 2026-12-18); one floor from the session's start missed them
    # in every later history (the replay check -22% on two sessions here).
    hist_of: list[int] = []
    for k, e in enumerate(entries):
        hist_of.append(hist_of[-1] + (e[2] != entries[k - 1][2]) if k else 0)
    hist_break: dict[int, int] = {}           # history -> its first request after a break
    for k in range(1, len(reqs)):
        if hist_of[k] == hist_of[k - 1] and hist_of[k] not in hist_break \
                and sim._ts(reqs[k].timestamp) - sim._ts(reqs[k - 1].timestamp) > after_s:
            hist_break[hist_of[k]] = k
    floor_samples: dict[int, list[int]] = {}

    def removed(hist, ours, k=None) -> tuple[int, int] | None:
        a, b = _pair(lambda m: count(model, m), hist, ours)
        if a is None or b is None:
            return None
        sig = bg._signature_chars(hist) - bg._signature_chars(ours)
        if through and k is not None:
            plain_at[k] = a + round(factor * bg._signature_chars(hist))
            if k < hist_break.get(hist_of[k], len(reqs)):
                floor_samples.setdefault(hist_of[k], []).append(
                    reqs[k].context - (b + round(factor * bg._signature_chars(ours))))
        return (a - b) + round(factor * sig), sig

    def floor_at(k: int) -> int | None:
        """The floor of request k's history; one with no samples yet uses the nearest earlier
        history that has some, then the nearest later one."""
        h = hist_of[k]
        got = (max((x for x in floor_samples if x <= h), default=None)
               if any(x <= h for x in floor_samples) else min(floor_samples, default=None))
        if got is None:
            return None
        xs = sorted(floor_samples[got])
        return max(xs[len(xs) // 2], 0)

    short: list[dict] = []          # shorter breaks priced as if trimmed (never applied)
    short_skipped = 0               # ... not priced because counts had just given up

    def price_trim(k, r, hist, applied, patient=True):
        """(cand, s_now, s_new, reps) for a trim at request k, or (None, why not). `patient`:
        the counts may wait out a rate limit (a decision); a diagnostic one does not."""
        if not bg.worth_compacting(hist):
            return None, "too little old history"
        cand = bg.build(hist, pastes=pastes)
        if not cand:
            return None, "too little to remove"
        if applied is not None and cand["cut"] <= applied["cut"]:
            return None, "nothing new since the last trim"
        cand = dict(cand, tail_end=len(hist))
        now = passes.rewrite_messages(bg.apply(hist, applied) if applied else hist, aliases="off", exclude=exclude)
        new = passes.rewrite_messages(bg.apply(hist, cand), aliases="off", exclude=exclude)
        # The lambda must take `patient` itself: `_pair` passes it only to functions that do,
        # so before 2026-12-16 every trim decision silently had the sample budget (60 s).
        n_now, n_new = _pair(lambda m, patient=False: count(model, m, patient=patient), now, new,
                             patient=patient)
        if not (n_now and n_new):
            return None, "count failed"
        n_now += round(factor * bg._signature_chars(now))
        n_new += round(factor * bg._signature_chars(new))
        # system + tools: not in the count (for a TokenSaver session, the floor
        # measured before its first break: its usage is already trimmed)
        floor = (floor_at(k) or 0) if through else max(r.context - n_now, 0)
        s_now, s_new = n_now + floor, n_new + floor
        p = prices[k]
        w = cachettl.write_price(p, ours_ttls[k])
        reps = (s_new * w - s_now * p.read) / max((s_now - s_new) * p.read, 1)
        return (cand, s_now, s_new, reps), None

    last_epoch_start = 0
    for k, entry in enumerate(entries):
        r = entry[1]
        hist = transcripts.request_messages(messages, entry)
        gap = sim._ts(r.timestamp) - sim._ts(reqs[k - 1].timestamp) if k else 0
        if entry[2] != last_epoch_start:                       # Claude Code compacted: a new history
            applied, epoch, last_epoch_start = None, epoch + 1, entry[2]
        if transform is not None:
            ours = None
            if k % step == 0 or k == len(entries) - 1:
                ours = transform(k, hist)
            else:
                transform(k, hist)                             # stateful tools must see every request
        else:
            if applied is not None and bg.apply(hist, applied) is None:
                applied, epoch = None, epoch + 1
            decided = None                     # (cand, s_now, s_new, reps) when a compaction was priced
            why_not = None
            if k and gap > after_s:
                decided, why_not = price_trim(k, r, hist, applied)
                if decided is not None or why_not == "count failed":
                    decisions += 1
                    failed += why_not == "count failed"
            elif k and SHORT_BREAK_S < gap <= after_s:
                # A shorter break, priced as if trimmed but never applied: does the minimum break
                # leave money behind (mostly where a 5-minute cache has already expired)?
                # Diagnostic only (never applied), so it waits like a sample, not a decision, and
                # is skipped right after counts gave up (measured 2026-12-15: ~500 such
                # counts, outside the estimate, on a run that waited ~50 min on one session).
                if getattr(count, "skip_optional", lambda: False)():
                    short_skipped += 1
                    shadow = None
                else:
                    shadow, _ = price_trim(k, r, hist, applied, patient=False)
                if shadow is not None:
                    short.append({"k": k, "cold": expired(k, gap, ours_ttls), "s_now": shadow[1],
                                  "s_new": shadow[2], "reps": shadow[3],
                                  "w": cachettl.write_price(prices[k], ours_ttls[k]), "read": prices[k].read})
            if why_not:
                no_trim[why_not] = no_trim.get(why_not, 0) + 1
            cold = expired(k, gap, ours_ttls)
            if keepalive_ends is not None and k and ours_ttls[k - 1] == "1h":   # live: 1-hour caches only
                # The break before this request: would keep-alive have kept the cache, and at what cost?
                big = ka.is_big(k, returned, reqs[k - 1].context)
                warm_trim = decided is not None and decided[2] < decided[1] and decided[3] <= payback
                t_prev = sim._ts(reqs[k - 1].timestamp)
                ka_gap, new_history = gap, entry[2] != entries[k - 1][2]
                if new_history and entry[2] in compacted_at:
                    ka_gap = max(compacted_at[entry[2]] - t_prev, 0)
                n, warm = ka.replay_bumps(t_prev, ka_gap, big, keepalive_ends, worth_it=not warm_trim,
                                          size=reqs[k - 1].context)
                warm = warm and not new_history     # a new history is written whatever the cache holds
                if n:
                    bump_events.append((k - 1, n))
                if warm:
                    kept_warm.add(k)
                    cold = False
            if gap > 3600:
                returned = True
            if decided is not None:
                cand, s_now, s_new, reps = decided
                rec = {"k": k, "cold": cold, "s_now": s_now, "s_new": s_new, "reps": reps,
                       "applied": False, "w": cachettl.write_price(prices[k], ours_ttls[k]),
                       "read": prices[k].read}
                if s_new < s_now and (cold or reps <= payback):
                    rec.update(applied=True, parts=_parts(hist[:cand["cut"]]), kept=len(cand["text"]))
                    if pastes:
                        rec["lost"] = _lost(hist[:cand["cut"]], cand["text"], messages[entry[0]:])
                    if prune is not None:
                        cand = prune(cand, hist)
                    applied, epoch = cand, epoch + 1
                    applied_at.append(k)
                trims.append(rec)
            ours = None
            # The first request of each history and of each stretch after a trim: every estimate
            # in the stretch builds on one.
            needed = k == 0 or k == len(entries) - 1 or epoch != epochs[-1]
            sample = k % step == 0
            if sample and not needed and getattr(count, "skip_optional", lambda: False)():
                count.skipped_busy += 1           # counts just gave up: estimate this one
                sample = False
            if sample or needed:
                ours = passes.rewrite_messages(bg.apply(hist, applied) if applied else hist, aliases="off", exclude=exclude)
        epochs.append(epoch)
        if ours is not None:
            g = removed(hist, ours, k)
            if g is not None:
                removed_at[k], sig_at[k] = g
            else:
                failed += 1

    def fill(at: dict[int, int]) -> list[int]:
        """One value per request: counted ones as is, the rest interpolated within the epoch."""
        eps = epochs
        vals = []
        for k, ep in enumerate(eps):
            if k in at:
                vals.append(at[k])
                continue
            before = [j for j in at if j < k and eps[j] == ep]
            after = [j for j in at if j > k and eps[j] == ep]
            if before and after:
                a, b = max(before), min(after)
                vals.append(round(at[a] + (at[b] - at[a]) * (k - a) / (b - a)))
            else:
                vals.append(at[max(before)] if before else at[min(after)] if after else 0)
        return vals

    def fill_plain(at: dict[int, int]) -> list[int]:
        """Plain Claude Code's size per request: counted ones as is, the rest following the
        history's own growth (its size estimated locally). By history, since a trim doesn't
        change it. Holding the last count flat read -28% on a history that kept growing, and a
        history with no count read 0 (2026-12-23)."""
        upto = [0]
        for m in messages:
            upto.append(upto[-1] + bg.size_tokens([m]))
        local = [max(upto[e[0]] - upto[e[2]], 1) for e in entries]
        by_h: dict[int, list[int]] = {}
        for j in sorted(at):
            by_h.setdefault(hist_of[j], []).append(j)
        ratio = sum(at.values()) / sum(local[j] for j in at)
        vals = []
        for k in range(len(entries)):
            js = by_h.get(hist_of[k]) or []
            i = bisect.bisect_right(js, k)
            a, b = (js[i - 1] if i else None), (js[i] if i < len(js) else None)
            if a == k:
                vals.append(at[k])
            elif a is not None and b is not None:
                grown = local[b] - local[a]
                part = (local[k] - local[a]) / grown if grown > 0 else (k - a) / (b - a)
                vals.append(round(at[a] + (at[b] - at[a]) * part))
            elif a is not None or b is not None:
                j = a if a is not None else b
                vals.append(round(at[j] * local[k] / local[j]))
            else:
                vals.append(round(local[k] * ratio))
        return vals

    def supported(k: int) -> bool:
        """Whether counts stand close enough around request k for its plain size to be checked:
        within `step` before it and after it, in its history (nothing after it: before is
        enough). Always so when no count was lost."""
        near = [j for j in range(max(k - step, 0), k + 1) if j in plain_at and hist_of[j] == hist_of[k]]
        if not near:
            return False
        after = any(j in plain_at and hist_of[j] == hist_of[k] for j in range(k, min(k + step + 1, len(reqs))))
        return after or not any(j > k and hist_of[j] == hist_of[k] for j in plain_at)

    rem, sig_rem = fill(removed_at), fill(sig_at)

    # Each warm trim decision priced on what really followed: applying it pays the rewrite now
    # and saves the trimmed tokens' read on every request until the next free point (the cache
    # expiring, Claude Code compacting, or a later trim), where the trim would be free anyway.
    # value = trimmed * read * (N - reps): the payback limit's own model, with the real N.
    # An estimate: it holds the session's later decisions fixed.
    applied_set = set(applied_at)

    def horizon(k) -> tuple[int, int]:
        """Requests after k before the next free point, and that point's index."""
        n = 0
        for j in range(k + 1, len(reqs)):
            gap_j = sim._ts(reqs[j].timestamp) - sim._ts(reqs[j - 1].timestamp)
            if entries[j][2] != entries[k][2] or (expired(j, gap_j, ours_ttls) and j not in kept_warm) \
                    or j in applied_set:
                return n, j
            n += 1
        return n, len(reqs)

    for rec in trims:
        rec["after"] = n = horizon(rec["k"])[0]
        if not rec["cold"] and rec["s_new"] < rec["s_now"]:
            rec["value"] = round((rec["s_now"] - rec["s_new"]) * rec["read"] * (n - rec["reps"]) / 1e6, 4)
    # Shorter breaks: only the first in each stretch up to the next free point (later ones
    # would trim what the first already trimmed). On an expired cache the rewrite is paid
    # anyway, so the trim also saves its write: trimmed * (write + read * N).
    short_out, ends = [], set()
    for rec in short:
        n, end = horizon(rec["k"])
        if end in ends or rec["s_new"] >= rec["s_now"]:
            continue
        ends.add(end)
        cut = rec["s_now"] - rec["s_new"]
        value = cut * (rec["w"] + rec["read"] * n) if rec["cold"] else cut * rec["read"] * (n - rec["reps"])
        short_out.append({"cold": rec["cold"], "reps": round(rec["reps"], 1), "after": n,
                          "s_now": rec["s_now"], "s_new": rec["s_new"], "value": round(value / 1e6, 4)})

    if keepalive_ends is not None and transform is None and ours_ttls[-1] == "1h" \
            and not ka.closed_by_user(d.session.path):
        # After the session's last request: bumps for someone who never came back (as it runs
        # live while the session stays open; a /clear or /exit closed it, so none then).
        last = len(reqs) - 1
        big = ka.is_big(len(reqs), returned, reqs[last].context)
        n, _ = ka.replay_bumps(sim._ts(reqs[last].timestamp), None, big, keepalive_ends,
                              size=reqs[last].context)
        if n:
            bump_events.append((last, n))

    if through:
        if not plain_at or not floor_samples:
            return {"skipped": "went through TokenSaver and could not be rebuilt (no counts)",
                    "through_tokensaver": True}
        floors = [floor_at(k) for k in range(len(reqs))]
        plain = [max(v + fl, 1) for v, fl in zip(fill_plain(plain_at), floors)]
    else:
        plain = [r.context for r in reqs]
    ours = [max(s - x, 1) for s, x in zip(plain, rem)]
    # The same result with the thinking factor 30% lower / higher (compaction
    # decisions held fixed): how much the headline leans on that one number.
    ours_lo = [max(o + round(0.3 * factor * s), 1) for o, s in zip(ours, sig_rem)]
    ours_hi = [max(o - round(0.3 * factor * s), 1) for o, s in zip(ours, sig_rem)]
    real = sum((r.inp * p.inp + r.read * p.read + (r.write - r.write_5m) * p.write_1h
                + r.write_5m * p.write_5m + r.out * p.out) / 1e6 for r, p in zip(reqs, prices))
    breaks = sum(1 for k in range(1, len(reqs)) if sim._ts(reqs[k].timestamp) - sim._ts(reqs[k - 1].timestamp) > after_s)
    rebuilt = set(applied_at)
    bump_cost = sum(n * ours[i] * prices[i].read / 1e6 for i, n in bump_events)
    # What the kept-warm returns would otherwise have paid: the cached part written again.
    kept_saved = sum(min(ours[k - 1], ours[k]) * (prices[k].write_1h - prices[k].read) / 1e6
                     for k in kept_warm if k not in rebuilt)
    # Requests past the size Claude Code 2.1.334+ compacts at (its 'auto' window on 1M models):
    # those sessions no longer grow this big, so this share of the saving may not recur.
    # The user's own window (their settings now, the session's project folder); None for a model
    # without a 1M window, which the change does not touch.
    compact_at, compact_src = claude_settings.compacts_at(model, getattr(d.session, "cwd", None),
                                                          AUTO_COMPACT_AT)
    big_k = {k for k, s in enumerate(plain) if s > compact_at} if compact_at else set()
    times = [sim._ts(r.timestamp) for r in reqs]

    def walked(other, anchor_rebuild=frozenset(), anchor_bumped=frozenset(), other_rebuild=rebuilt,
               warm=kept_warm, t_other=ours_ttls, only=None, both=False):
        """The other side's cost: the real bill of these requests with only the size difference
        and the rewrites one side has priced (`bill.walk`, the one accounting core). `both`:
        (billed, other)."""
        from . import bill
        pair = bill.walk([bill.Step(p, r.inp, r.read, r.write, r.out, times[k], ttls[k], max(other[k], 1),
                                    w5=r.write_5m, anchor_rebuild=k in anchor_rebuild,
                                    anchor_bumped=k in anchor_bumped, other_rebuild=k in other_rebuild,
                                    other_warm=k in warm, other_ttl=t_other[k] if t_other else None)
                          for k, (r, p) in enumerate(zip(reqs, prices))], only=only)
        return pair if both else pair[1]

    check = None
    plain_how = None
    if not through:
        # What was billed is plain Claude Code, exactly; TokenSaver's side is that bill with only
        # what TokenSaver changes priced (sizes, its trims' rewrites, keep-alive, its 1-hour cache).
        plain_cost, plain_tokens, ours_tokens = real, sum(plain), sum(ours)
        ours_cost = walked(ours) + bump_cost
        lo, hi = walked(ours_lo) + bump_cost, walked(ours_hi) + bump_cost
        today_cost = ours_cost
        actual_source = "plain"
    elif live_bill:
        # Through TokenSaver: what was billed is TokenSaver's side, exactly (the proxy's record of
        # this session, keep-alive and side requests included); plain Claude Code from the live
        # audit's counts (`bill.compute`). Requests the proxy never saw went out as Claude Code
        # sent them, so they count the same on both sides.
        unseen = [k for k in range(len(reqs)) if live_at[k] is None]
        unseen_real = sum(bill_cost(reqs[k], prices[k]) for k in unseen)
        plain_cost = live_bill["plain"] + unseen_real
        ours_cost = live_bill["real"] + unseen_real
        rows_main = live_bill.get("main") or []
        plain_tokens = sum(x["plain"] for x in rows_main) + sum(reqs[k].context for k in unseen)
        ours_tokens = sum(x["sent"] for x in rows_main) + sum(reqs[k].context for k in unseen)
        actual_source = "billed"
        # How each request's plain size was known (`bill._deltas`): counted, between counts or
        # sent unchanged are measured; from bytes (or nothing) is an estimate. The headline says so.
        plain_how = dict(collections.Counter(x.get("how") or "unknown" for x in rows_main))
        # The check that says how far the replay can be trusted: its plain Claude Code size (the
        # transcript counted, plus the floor) against the one the proxy measured (billed size +
        # the audit's exact difference), on the requests with an audit. That size is the only
        # modelled part of today's figure: today's TokenSaver is the measured plain size minus
        # what today's code removes from it (a count difference, no floor in it).
        # Before 2026-12-17 the replay rebuilt live's own trims from their cut index instead,
        # but that index numbers the proxy's request messages, not the transcript's: no trim
        # applied, and the check measured plain against sent (+34.7% on this machine).
        measured = [live_at[k]["plain"] if live_at[k] else reqs[k].context for k in range(len(reqs))]
        audited = [k for k in range(len(reqs)) if live_at[k] and live_at[k].get("audited")]
        # The live plain size credits thinking TokenSaver stripped at the LOWEST rate measured
        # here (`audit.low_signature_factor`: live claims err low); the replay prices it at
        # `factor`. For the check only, the measured side's stripped thinking is priced at
        # `factor` too, or the check tests that rate gap (2026-12-22: +1.3% to +2.6% a session,
        # all of the +2.5% on one). Where its characters aren't known, the request is left out.
        # A request with no count near it (counts lost on the way) has a guessed replay size:
        # the check would judge the guess, so it is left out and counted.
        unpriced = uncounted = uncounted_n = 0
        checked, seen = [], list(measured)     # the check's copy; today's figure keeps `measured`
        for k in audited:
            tok, chars = live_at[k].get("thinking") or (0, 0)
            if chars is None:
                unpriced += 1
                continue
            seen[k] += round(factor * chars) - tok
            if not supported(k):
                uncounted, uncounted_n = uncounted + 1, uncounted_n + seen[k]
                continue
            checked.append(k)
        meas_n = sum(seen[k] for k in checked)
        if meas_n or uncounted_n:
            err = sum(plain[k] - seen[k] for k in checked)
            abs_err = sum(abs(plain[k] - seen[k]) for k in checked)
            by_h: dict = {}
            for k in checked:
                h = by_h.setdefault(hist_of[k], [0, 0, 0])
                h[0] += 1
                h[1] += seen[k]
                h[2] += plain[k] - seen[k]
            check = {"samples": len(checked), "measured_tokens": meas_n,
                     "bias": round(err / max(meas_n, 1), 4), "abs": round(abs_err / max(meas_n, 1), 4),
                     "unpriced": unpriced, "uncounted": uncounted, "uncounted_tokens": uncounted_n,
                     # each Claude Code history's part, to trace a session's leftover
                     "by_history": [{"history": h, "samples": n, "measured_tokens": t, "bias": round(e / t, 4)}
                                    for h, (n, t, e) in sorted(by_h.items()) if t]}
        other = [max(measured[k] - rem[k], 1) for k in range(len(reqs))]
        side_real = live_bill["real"] - live_bill.get("main_real", 0.0) - live_bill.get("bumps", 0.0)
        bumped = {k for k in range(1, len(reqs))
                  if any(times[k - 1] < x < times[k] for x in live_bill.get("bump_times") or [])}
        live_rebuild = {k for k in range(len(reqs)) if (live_at[k] or {}).get("rebuild")}
        today_cost = (walked(other, anchor_rebuild=live_rebuild, anchor_bumped=bumped, t_other=None)
                      + bump_cost + side_real)
        lo = hi = ours_cost
    else:
        # Through TokenSaver but the vault has no record of it (another machine, or older than
        # the proxy's records): the bill against plain rebuilt from the transcript, with the
        # trims live applied read from where the context shrank on a warm cache.
        shrank = {k for k in range(1, len(reqs)) if entries[k][2] == entries[k - 1][2]
                  and reqs[k].context < 0.8 * reqs[k - 1].context and reqs[k].write > 0.5 * reqs[k].context}
        plain_cost = walked(plain, anchor_rebuild=shrank, other_rebuild=set(), warm=set(), t_other=None)
        ours_cost, plain_tokens, ours_tokens = real, sum(plain), sum(r.context for r in reqs)
        today_cost = walked(ours, anchor_rebuild=shrank, t_other=None) + bump_cost
        lo = hi = ours_cost
        actual_source = "rebuilt"
    return {"requests": len(reqs), "model": model, "breaks": breaks, "counted": len(removed_at),
            "decisions": decisions, "compactions": len(applied_at), "count_failures": failed,
            "trims": [{"cold": r["cold"], "applied": r["applied"], "reps": round(r["reps"], 1),
                       "after": r["after"], "s_now": r["s_now"], "s_new": r["s_new"],
                       **({"value": r["value"]} if "value" in r else {}),
                       **({"parts": r["parts"], "kept_chars": r["kept"]} if r["applied"] else {}),
                       **({"lost": r["lost"]} if "lost" in r else {})}
                      for r in trims],
            "no_trim": no_trim, "short_trims": short_out, "short_skipped": short_skipped,
            "transcript_duplicates": tinfo.get("duplicates", 0),
            "claude_code_notes": dict(tinfo.get("notes") or {}),     # by type (`transcripts.NOTE_TYPES`)
            # plain Claude Code and TokenSaver: one of the two is what was billed (`actual_source`:
            # "plain" = a session without TokenSaver, "billed" = through it, from the proxy's
            # record), the other is that bill with only the difference priced.
            "plain_tokens": plain_tokens, "ours_tokens": ours_tokens,
            "plain_cost": round(plain_cost, 4), "ours_cost": round(ours_cost, 4),
            "actual_source": actual_source,
            "plain_how": plain_how,
            # today's TokenSaver on this session (the same as ours_cost for a session without it)
            "today_cost": round(today_cost, 4),
            **({"replay_check": check} if check else {}),
            "ours_cost_factor_lo": round(lo, 4), "ours_cost_factor_hi": round(hi, 4),
            # plain Claude Code with only the cache lifetime changed: that part of the saving
            "plain_cost_ours_ttl": round(walked(plain, other_rebuild=set(), warm=set()), 4),
            "over_auto_compact": ({"requests": len(big_k), "at": compact_at, "source": compact_src,
                                   **dict(zip(("plain_cost", "ours_cost"),
                                              (round(x, 4) for x in walked(ours, only=big_k, both=True))))}
                                  if compact_at and not through else None),
            "keepalive_bumps": sum(n for _, n in bump_events), "keepalive_kept": len(kept_warm),
            "keepalive_cost": round(bump_cost, 4), "keepalive_saved": round(kept_saved, 4),
            "thinking_chars_removed": sum(sig_rem), "real_cost": round(real, 4),
            "prediction": cachettl.prediction(reqs),       # cache reads predicted from reply / request times
            "real_tokens": {"input": sum(r.inp for r in reqs), "read": sum(r.read for r in reqs),
                            "write_5m": sum(r.write_5m for r in reqs),
                            "write_1h": sum(r.write - r.write_5m for r in reqs), "output": sum(r.out for r in reqs)},
            "write_5m_tokens": sum(r.write_5m for r in reqs), "write_1h_tokens": sum(r.write_1h for r in reqs),
            "through_tokensaver": through,
            **({"live": live_facts(d.session.path.stem)} if through else {}),
            **({"floor_tokens": sorted(floors)[len(floors) // 2], "histories": hist_of[-1] + 1,
                "floored_histories": len(floor_samples), "replay_plain_tokens": sum(plain),
                "replay_ours_tokens": sum(ours)} if through else {})}


def bill_cost(r, p) -> float:
    """One transcript request's billed cost, from its usage."""
    return (r.inp * p.inp + r.read * p.read + (r.write - r.write_5m) * p.write_1h
            + r.write_5m * p.write_5m + r.out * p.out) / 1e6


# ---- the whole machine ------------------------------------------------------------

def _pct(a: float, b: float) -> float:
    return 100 * (1 - a / b) if b else 0.0


def _family(model: str) -> str:
    for f in ("opus", "sonnet", "haiku", "fable", "mythos"):
        if f in model:
            return f
    return model or "?"


def _version(model: str) -> str:
    """'claude-opus-5-5' -> 'opus 5.5', 'claude-haiku-4-5-20251001' -> 'haiku 4.5': each
    version is its own model, with its own behaviour and prices."""
    parts = [p for p in (model or "?").split("-") if p != "claude" and not (p.isdigit() and len(p) == 8)]
    name = [p for p in parts if not p.isdigit()]
    nums = [p for p in parts if p.isdigit()]
    return " ".join(name) + (" " + ".".join(nums) if nums else "") if name else (model or "?")


def _bucket(n: int) -> str:
    return "under 50 requests" if n < 50 else "50-199 requests" if n < 200 else "200+ requests"


UNRELIABLE_SHARE = 0.05      # more failed counts than this: say so loudly


def reliability(rows: list[dict], count) -> list[str]:
    """A plain warning when too many token counts failed, with why it matters."""
    if not count.calls or count.failed / count.calls <= UNRELIABLE_SHARE:
        return []
    auth = sum(v for k, v in count.errors.items() if k.startswith(("401", "403")))
    if auth * 2 > count.failed:
        return ["",
                f"*** WARNING: {count.failed:,} of {count.calls:,} token counts failed "
                f"({100 * count.failed / count.calls:.0f}%), {auth:,} of them refused the login "
                "(401/403). The savings above are probably TOO LOW.",
                "    The login stopped working during the run (logged out, or a refresh the benchmark",
                "    could not pick up). Nothing is wrong with your history or with TokenSaver.",
                "    What to do: check Claude Code works, then run the benchmark again."]
    hit = sorted((r for r in rows if r.get("count_failures")), key=lambda r: -r["count_failures"])
    out = ["",
           f"*** WARNING: {count.failed:,} of {count.calls:,} token counts failed "
           f"({100 * count.failed / count.calls:.0f}%). The savings above are probably TOO LOW.",
           "    Why: the benchmark rebuilds each past conversation from Claude Code's transcript files",
           "    and asks Anthropic's token counter to measure it. If a rebuilt conversation does not",
           "    match what Claude Code really sent, Anthropic refuses to count it, and usually every",
           "    later request in that session too. Those requests are then estimated from earlier",
           "    ones, and no break-time trimming can be decided there, so those sessions show little",
           "    or no saving. It says nothing about TokenSaver itself, which sees the real requests.",
           "    Usual cause: a Claude Code update changed how it writes transcripts."]
    if hit:
        out.append("    Most affected sessions:")
        for r in hit[:3]:
            out.append(f"      {r['requests']:5d} requests, {r['model'].replace('claude-', '')}: {r['count_failures']} counts failed, "
                       f"shown {_pct(r['ours_cost'], r['plain_cost']):.1f}% cheaper (likely more)")
    if count.errors:
        k, v = max(count.errors.items(), key=lambda kv: kv[1])
        out.append(f"    Most common error ({v}x): {k[:150]}")
    out += ["    What to do: `tokensaver update`, then run the benchmark again. If this warning stays,",
            "    please send the saved result file: it lists the shape of each refused request (block",
            "    types only, no text from your sessions), which is what is needed to fix it."]
    return out


def commit() -> str | None:
    """The checkout's commit (read from .git, no git command), so a result file says which
    TokenSaver made it."""
    try:
        git = Path(__file__).resolve().parent.parent / ".git"
        head = (git / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = git / head[5:]
            if ref.exists():
                return ref.read_text().strip()[:12]
            for line in (git / "packed-refs").read_text().splitlines():
                if line.endswith(" " + head[5:]):
                    return line.split()[0][:12]
            return None
        return head[:12]
    except OSError:
        return None


def live_facts(session_id: str) -> dict:
    """What the live proxy recorded for one session (this machine's vault; counts and reasons
    only), so an "as it ran" figure that differs from the replay explains itself: which code
    ran, whether it rewrote, which compactions it prepared, applied or dropped and why, whether
    it fell back to plain relay, and the free token counts it made of the original against
    what it sent."""
    import collections
    import sqlite3
    from . import vault
    out: dict = {"requests": 0, "rewritten": 0, "errors": 0, "fallback": 0, "applied": 0,
                 "skipped": {}, "prepared": 0, "dropped_pending": 0, "fallback_events": 0,
                 "bumps": 0, "codes": [], "first": None, "last": None,
                 "audit_original": 0, "audit_sent": 0, "audited": 0}
    if not session_id or not vault.DB_PATH.exists():
        return out
    skipped: collections.Counter = collections.Counter()
    codes: dict = {}
    try:
        conn = sqlite3.connect(vault.DB_PATH)
        rows = conn.execute("SELECT id, kind, ts FROM events WHERE session_id = ? AND kind IN "
                            "('api_request', 'token_audit', 'bg_compaction_prepared', 'bg_dropped_pending', "
                            "'rewrite_fallback', 'cache_bump') ORDER BY id", (session_id,)).fetchall()
        conn.close()
    except Exception:
        return out
    counted = {"bg_compaction_prepared": "prepared", "bg_dropped_pending": "dropped_pending",
               "rewrite_fallback": "fallback_events", "cache_bump": "bumps"}
    for rid, kind, ts in rows:
        if kind in counted:
            out[counted[kind]] += 1
            continue
        try:
            m = vault.read_meta(rid)
        except Exception:
            continue
        if kind == "token_audit":
            if m.get("tokens_original") and m.get("tokens_sent"):
                out["audit_original"] += int(m["tokens_original"])
                out["audit_sent"] += int(m["tokens_sent"])
                out["audited"] += 1
            continue
        if kind != "api_request" or m.get("request_class") not in ("main", None) \
                or str(m.get("path") or "").split("?")[0] != "/v1/messages":
            continue
        rw = m.get("rewrite") or {}
        out["requests"] += 1
        out["first"] = out["first"] or ts
        out["last"] = ts
        code = m.get("code") or "unrecorded"
        codes[code] = codes.get(code, 0) + 1
        if rw.get("bytes_out") and rw.get("bytes_in") and rw["bytes_out"] < rw["bytes_in"]:
            out["rewritten"] += 1
        out["errors"] += bool(rw.get("error"))
        out["fallback"] += bool(rw.get("fallback"))
        out["applied"] += bool(rw.get("bg_applied"))
        if rw.get("bg_skipped"):
            skipped[str(rw["bg_skipped"])[:80]] += 1
    out["skipped"] = dict(skipped.most_common(5))
    out["codes"] = sorted(codes.items(), key=lambda kv: -kv[1])
    return out


def live_line(rows: list[dict]) -> list[str]:
    """Why "as it ran" differs from the replay, from what the live proxy recorded."""
    ts = [r for r in rows if r.get("through_tokensaver") and r.get("live")]
    if not ts:
        return []
    L = [r["live"] for r in ts]
    tot = lambda k: sum(x.get(k) or 0 for x in L)
    seen = tot("requests")
    if not seen:
        return [" as it ran: this machine's vault has no record of those sessions' requests "
                "(older than its retention, or recorded under another session id)"]
    replay_applied = sum(r.get("compactions") or 0 for r in ts)
    codes: dict = {}
    for x in L:
        for c, n in x.get("codes") or []:
            codes[c] = codes.get(c, 0) + n
    skipped: dict = {}
    for x in L:
        for why, n in (x.get("skipped") or {}).items():
            skipped[why] = skipped.get(why, 0) + n
    first = min(x["first"] for x in L if x.get("first"))
    last = max(x["last"] for x in L if x.get("last"))
    out = [f" as it ran ({first[:10]} to {last[:10]}, {seen:,} requests the proxy saw): "
           f"{tot('rewritten'):,} rewritten, {tot('applied')} compactions applied live vs {replay_applied} "
           f"in today's replay; {tot('prepared')} prepared, {tot('dropped_pending')} dropped as stale; "
           f"{tot('fallback')} sent plain after a fallback ({tot('fallback_events')} fallback events), "
           f"{tot('errors')} rewrite errors; {tot('bumps')} keep-alive bumps"]
    if tot("audited"):
        out.append(f"   live token counts on {tot('audited'):,} requests: {tot('audit_original'):,} original -> "
                   f"{tot('audit_sent'):,} sent ({_pct(tot('audit_sent'), tot('audit_original')):.1f}% fewer)")
    if skipped:
        out.append("   compactions not applied live: "
                   + "; ".join(f"{why} x{n}" for why, n in sorted(skipped.items(), key=lambda kv: -kv[1])[:3]))
    out.append("   proxy code: " + ", ".join(f"{c} x{n}" for c, n in
                                             sorted(codes.items(), key=lambda kv: -kv[1])[:4]))
    return out


# Fewer live requests than this and a live figure is mostly chance: two cache misses on an
# install evening (2026-11-16: 21 requests, 4 minutes) read as "-17.8% saved". Below it the
# lines say so instead of printing a percent; the numbers stay in the result file.
LIVE_MIN_REQUESTS = 500


def _too_early(n: int) -> str:
    return (f"too early to judge: {n:,} requests through TokenSaver so far (a fair figure needs "
            f"about {LIVE_MIN_REQUESTS} of normal use); the replay above is the estimate")


# Share of requests whose plain size the proxy measured (counted, between counts, or sent
# unchanged): at COUNTED_OK the headline is "priced from the proxy's own token counts"; below,
# it gives the share; below COUNTED_MOST it says the figure is an estimate (2026-12-18: a
# coworker's 1,620 requests had 0 counted, and the line claimed the proxy's counts).
COUNTED_OK, COUNTED_MOST = 0.9, 0.5
REPLAY_OK = 0.02   # the replay's plain size must match the measured one within 2% before today's is shown
UNCOUNTED_OK = 0.10    # ... and no more than this share of them left out because counts were lost
SESSION_OK = 0.05      # ... and every session with SESSION_MIN audited requests within 5%
SESSION_MIN = 100


def replay_check(rows: list[dict]) -> dict | None:
    """The replay's plain Claude Code size against the one the proxy measured, over all
    sessions that have audited requests."""
    xs = [r["replay_check"] for r in rows if r.get("replay_check")
          and (r["replay_check"].get("measured_tokens") or r["replay_check"].get("uncounted_tokens"))]
    if not xs:
        return None
    n = sum(x["measured_tokens"] for x in xs)
    lost = sum(x.get("uncounted_tokens") or 0 for x in xs)
    # One overall figure can hide sessions off in opposite directions (2026-12-21: overall +0.0%
    # from -11.2% and +4.0%), so each session with enough audited requests must match
    # too (a share of the tokens let a 387-request session at -11.2% through).
    off = [x["bias"] for x in xs if x["samples"] >= SESSION_MIN and abs(x["bias"]) > SESSION_OK]
    return {"samples": sum(x["samples"] for x in xs), "measured_tokens": n,
            "bias": sum(x["bias"] * x["measured_tokens"] for x in xs) / max(n, 1),
            "abs": sum(x["abs"] * x["measured_tokens"] for x in xs) / max(n, 1),
            "uncounted": sum(x.get("uncounted") or 0 for x in xs), "uncounted_share": lost / max(n + lost, 1),
            "sessions_off": sorted(off, key=abs, reverse=True)}


def measured_line(rows: list[dict]) -> list[str]:
    """For sessions that went through TokenSaver: what you were billed against plain Claude Code
    (that bill with only TokenSaver's difference priced), then today's version on them, shown
    only when the replay's plain size matches the one the proxy measured."""
    ts = [r for r in rows if r.get("through_tokensaver")]
    if not ts:
        return [" sessions through TokenSaver: none yet (every figure above is an estimate)"]
    seen = sum((r.get("live") or {}).get("requests") or 0 for r in ts)
    if 0 < seen < LIVE_MIN_REQUESTS:          # 0: the vault has no record of them (older)
        return [f" {len(ts)} sessions partly went through TokenSaver: " + _too_early(seen)]
    plain = sum(r["plain_cost"] for r in ts)
    ours = sum(r["ours_cost"] for r in ts)
    rebuilt = sum(1 for r in ts if r.get("actual_source") != "billed")
    kinds: collections.Counter = collections.Counter()
    for r in ts:
        kinds.update(r.get("plain_how") or {})
    n_kinds = sum(kinds.values())
    share = (kinds["counted"] + kinds["between counts"] + kinds["unchanged"]) / n_kinds if n_kinds else 1.0
    counts = ("priced from the proxy's own token counts" if share >= COUNTED_OK else
              f"{100 * share:.0f}% of requests priced from the proxy's token counts, the rest estimated "
              "from request bytes")
    how = ("rebuilt from the transcripts (this machine's proxy has no record of them)" if rebuilt == len(ts)
           else counts + (f"; {rebuilt} rebuilt from transcripts, no proxy record" if rebuilt else ""))
    out = [f" {len(ts)} sessions went through TokenSaver: {_pct(ours, plain):.1f}% cheaper "
           f"(billed ${ours:,.2f} vs ~${plain:,.2f} for plain Claude Code, {how})"]
    chk = replay_check(ts)
    today = sum(r.get("today_cost", r["ours_cost"]) for r in ts)
    if chk is None:
        out.append("   today's TokenSaver on them: not shown (no audited requests to check the replay against)")
    elif chk["uncounted_share"] > UNCOUNTED_OK:
        out.append(f"   today's TokenSaver on them: not shown: too few token counts got through to check the replay "
                   f"({chk['uncounted']:,} requests, {chk['uncounted_share']:.0%} of the audited tokens, had none "
                   "near them); run the benchmark again")
    elif abs(chk["bias"]) <= REPLAY_OK and chk.get("sessions_off"):
        off = chk["sessions_off"]
        out.append(f"   today's TokenSaver on them: not shown: the replay matches the measured plain Claude Code "
                   f"size overall ({chk['bias']:+.1%}), but {len(off)} session{'s' * (len(off) > 1)} missed it by "
                   + ", ".join(f"{b:+.1%}" for b in off)
                   + f" (each with {SESSION_MIN}+ audited requests must be within {SESSION_OK:.0%})")
    elif abs(chk["bias"]) <= REPLAY_OK:
        out.append(f"   today's TokenSaver on them: {_pct(today, plain):.1f}% cheaper (replay checked: its plain "
                   f"Claude Code size matches the measured one to {chk['bias']:+.1%}, {chk['samples']:,} audited requests)")
    else:
        out.append(f"   today's TokenSaver on them: not shown: the replay's plain Claude Code size missed the measured "
                   f"one by {chk['bias']:+.1%} ({chk['samples']:,} audited requests), so the replay isn't trusted here")
        # Smaller than measured, across Claude Code's own compactions: most likely its notes sent
        # mid-history (agent messages, date changes), which its transcript doesn't keep.
        if chk["bias"] < 0 and not chk["uncounted"] and any((r.get("histories") or 1) > 1 for r in ts if r.get("replay_check")):
            out.append("   (likely Claude Code's own notes, sent mid-conversation and not kept in its "
                       "transcript, so the replay can't count them)")
    if n_kinds and share < COUNTED_MOST:
        out.append("   the live token count wasn't working on most of these requests (see `tokensaver "
                   "proxy --stats` for why), so the saving above is mostly an estimate")
    return out


def cache_lifetime_line(rows: list[dict], decision: dict | None = None, main_ttl: str | None = None) -> str:
    """Which cache lifetime the sessions used (plain is priced by each request's own), and what
    TokenSaver's choice for the main conversation is worth."""
    short = sum(1 for r in rows if r.get("write_5m_tokens", 0) > r.get("write_1h_tokens", 0))
    ran = (f"5 minutes on {short} of {len(rows)} sessions (Claude Code uses 1 hour only for a Claude "
           "subscription within its plan's usage)") if short else "1 hour"
    acc = f"; the cache model predicted {100 * decision['accuracy']:.0f}% of real cache reads" \
        if decision and decision.get("accuracy") is not None else ""
    if main_ttl != "1h" or not short:
        why = f"; TokenSaver leaves it ({decision['why']})" if decision and short else ""
        return f" cache lifetime: {ran}{why}{acc}"
    plain = sum(r.get("plain_cost", 0) for r in rows)
    with_1h = sum(r.get("plain_cost_ours_ttl", r.get("plain_cost", 0)) for r in rows)
    return (f" cache lifetime: {ran}; TokenSaver sets 1 hour for the main conversation (included above): "
            f"${plain:,.2f} -> ${with_1h:,.2f} on its own, and keep-alive then applies"
            f"{acc}; chosen on this same history")


def auto_compact_line(rows: list[dict]) -> str:
    """How much of the result came from requests past Claude Code's newer auto-compaction size."""
    over = [r["over_auto_compact"] for r in rows if r.get("over_auto_compact")]
    if not over:
        return f" sessions past {AUTO_COMPACT_AT // 1000}K tokens: none"
    # The size and its source for most of the history (one machine: almost always one value).
    main = max(over, key=lambda o: o.get("requests", 0) + 1e-9 * o.get("plain_cost", 0))
    at, source = main.get("at", AUTO_COMPACT_AT), main.get("source", "Claude Code's auto setting")
    where = f"{at // 1000}K tokens ({source})"
    if at >= 900_000:
        return f" Claude Code compacts near {where}: your sessions are not affected by 2.1.334's smaller default"
    n = sum(o["requests"] for o in over)
    if not n:
        return f" sessions past {where}: none"
    plain = sum(r.get("plain_cost", 0) for r in rows)
    saved = plain - sum(r.get("ours_cost", 0) for r in rows)
    o_plain = sum(o["plain_cost"] for o in over)
    o_saved = o_plain - sum(o["ours_cost"] for o in over)
    share = f"{100 * o_saved / saved:.0f}% of the saving" if saved > 0 else f"${o_saved:,.2f} of the saving"
    return (f" requests past {where}: {n:,} ({100 * o_plain / plain if plain else 0:.0f}% of the plain cost, "
            f"{share}); Claude Code now compacts before this size (2.1.334+, rolling out), so expect "
            f"that part to shrink")


def keepalive_line(rows: list[dict], ends) -> str:
    if ends is None:
        return " cache keep-alive: off (not included)"
    bumps = sum(r.get("keepalive_bumps", 0) for r in rows)
    kept = sum(r.get("keepalive_kept", 0) for r in rows)
    cost = sum(r.get("keepalive_cost", 0) for r in rows)
    saved = sum(r.get("keepalive_saved", 0) for r in rows)
    return (f" cache keep-alive (included above): {bumps} bumps kept {kept} breaks warm; "
            f"spent ${cost:,.2f}, saved ~${saved:,.2f} in rewrites")


STATE_SETTINGS = ("rewrite", "bg_compact", "audit", "local_ai", "cache_keepalive", "prune_tier",
                  "bg_after_min", "bg_warm_payback_max", "bg_prep_idle_min")


def machine_state() -> dict:
    """What TokenSaver is doing on this machine right now, so a shared result file answers
    what `tokensaver proxy --stats` would: the running proxy (code, audit and why it is off,
    fallback), local AI, keep-alive, routing, settings and their sources, and the live bill
    (all time and the last 7 days). Numbers, states and reasons only: no paths, URLs or text."""
    from . import bill, keepalive, localai, proxy, routing, service
    out: dict = {}

    def safe(key, fn):
        try:
            out[key] = fn()
        except Exception as exc:                 # one missing piece never stops the report
            out[key] = f"unavailable ({type(exc).__name__})"

    def health():
        h = service.health(timeout=2.0)
        if not h:
            return None
        a = h.get("audit") or {}
        return {"ok": h.get("ok"), "rewrite": h.get("rewrite"), "bg_compact": h.get("bg_compact"),
                "fallback": h.get("fallback"), "version": h.get("version"), "code": h.get("code"),
                "code_on_disk": proxy.code_id(), "started": h.get("started"),
                "audit": {k: a.get(k) for k in ("on", "disabled", "paused", "dropped", "calls_today")},
                "thinking_rate": {m: (r or {}).get("value") for m, r in (h.get("thinking_rate") or {}).items()}}

    def bills():
        res = {}
        week = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 7 * 86400))
        for label, since in (("all", ""), ("last_7_days", week)):
            b = bill.compute(since=since)
            ours = [m for m in b.misses if m.ours]
            res[label] = {"requests": b.requests, "audited": b.audited, "real": round(b.real, 2),
                          "plain": round(b.plain, 2), "rebuilds_charged": len(ours),
                          "rebuilds_charged_cost": round(sum(m.dollars for m in ours), 2)}
        return res

    safe("proxy", health)
    safe("local_ai", localai.describe)
    safe("keepalive", keepalive.describe)
    safe("routing", lambda: {k: routing.state().get(k) for k in ("managed", "on", "at")})
    safe("settings", lambda: {k: list(config.resolve(k)) for k in STATE_SETTINGS if k in config.SPECS})
    safe("bill", bills)
    return out


def machine_line(st: dict) -> list[str]:
    """The machine state in two lines."""
    p = st.get("proxy")
    if not isinstance(p, dict):
        head = " TokenSaver here: proxy not answering" if p is None else f" TokenSaver here: proxy {p}"
    else:
        a = p.get("audit") or {}
        head = (f" TokenSaver here: proxy code {p.get('code')}"
                + ("" if p.get("code") == p.get("code_on_disk") else " (older than the code on disk: restart)")
                + f"; live measurement (audit): {audit.describe(a)}"
                + f"; safety pause {'ON' if p.get('fallback') else 'off'}")
    # The live bill (`bill.compute`, also in `proxy --stats`) stays in the result file only: it is
    # the same accounting as the sessions above, so a second line would just repeat it.
    return [head]


def prediction_line(rows: list[dict]) -> list[str]:
    """How often the cache model predicted a cache read right, from reply times and from
    request times, overall and near the lifetime's end (where they can disagree)."""
    tot = {k: [0, 0] for k in ("reply", "request", "edge_reply", "edge_request")}
    for r in rows:
        for k, (a, b) in (r.get("prediction") or {}).items():
            if k in tot:
                tot[k][0] += a
                tot[k][1] += b
    if not tot["reply"][1]:
        return []
    pct = lambda k: f"{100 * tot[k][0] / tot[k][1]:.1f}%" if tot[k][1] else "-"
    return [f"   cache reads predicted: from reply times {pct('reply')}, from request times {pct('request')}; "
            f"near the cache's expiry ({tot['edge_reply'][1]} gaps): {pct('edge_reply')} vs {pct('edge_request')}"]


LIMITS = (20, 33, 49, 70, 100, 150, 200)
SHORT_BREAK_S = 300     # shorter breaks than `bg_after_min` priced from here (a 5-minute cache's life)



def _usd(v: float) -> str:
    return f"{'-' if v < 0 else '+'}${abs(v):,.2f}"


def trims_lines(rows: list[dict], payback: float, after_min: float = 15) -> list[str]:
    """Why breaks did or didn't get a trim, what the trimmed part was made of, and which
    warm payback limit would have paid best on this history (from each decision's `value`)."""
    trims = [t for r in rows for t in r.get("trims") or []]
    no_trim: dict[str, int] = {}
    for r in rows:
        for k, v in (r.get("no_trim") or {}).items():
            no_trim[k] = no_trim.get(k, 0) + v
    short = [t for r in rows for t in r.get("short_trims") or []]
    skipped_short = sum(r.get("short_skipped") or 0 for r in rows)
    if not trims and not no_trim and not short and not skipped_short:
        return []
    applied = [t for t in trims if t["applied"]]
    warm = [t for t in trims if not t["cold"] and t["s_new"] < t["s_now"]]
    skipped_warm = [t for t in warm if not t["applied"]]
    out = [f" trims at breaks: {len(trims)} priced, {len(applied)} applied "
           f"({sum(t['cold'] for t in applied)} cold, {sum(not t['cold'] for t in applied)} warm); "
           f"{len(skipped_warm)} warm skipped (pay back slower than {payback:g} requests), "
           f"{sum(t['s_new'] >= t['s_now'] for t in trims)} not smaller"
           + ("; no trim priced: " + ", ".join(f"{k} x{v}" for k, v in sorted(no_trim.items(), key=lambda kv: -kv[1]))
              if no_trim else "")]
    if warm:
        def total(limit):
            return sum(t["value"] for t in warm if t["reps"] <= limit)
        best = max(LIMITS, key=lambda lim: (round(total(lim), 4), -abs(lim - payback)))   # ties: nearest today's
        won = [t for t in skipped_warm if t["value"] > 0]
        out.append(f" warm trims priced on what followed (estimate): applied ones "
                   f"{_usd(sum(t['value'] for t in warm if t['applied']))}; "
                   + (f"skipped ones would have made {_usd(sum(t['value'] for t in won))} ({len(won)}) and "
                      f"{_usd(sum(t['value'] for t in skipped_warm if t['value'] <= 0))} "
                      f"({len(skipped_warm) - len(won)}); " if skipped_warm else "")
                   + f"best limit here {best} requests ({_usd(total(best) - total(payback))} vs {payback:g})")
    parts: dict[str, int] = {}
    for t in applied:
        for k, v in (t.get("parts") or {}).items():
            parts[k] = parts.get(k, 0) + v
    if sum(parts.values()):
        whole = sum(parts.values())
        kept = sum(t.get("kept_chars") or 0 for t in applied)
        out.append(" trimmed part (applied trims): " + ", ".join(
            f"{k} {100 * v / whole:.0f}%" for k, v in sorted(parts.items(), key=lambda kv: -kv[1]))
            + f"; the trim keeps {100 * kept / whole:.0f}% of its characters")
    if short or skipped_short:
        cold = [t for t in short if t["cold"]]
        warm_ok = [t for t in short if not t["cold"] and t["reps"] <= payback]
        out.append(f" trims at shorter breaks ({SHORT_BREAK_S // 60}-{after_min:g} min, priced, not applied; "
                   f"estimate): on an expired cache {_usd(sum(t['value'] for t in cold))} ({len(cold)} breaks), "
                   f"on a warm one that pays back {_usd(sum(t['value'] for t in warm_ok))} ({len(warm_ok)})"
                   + (f"; {skipped_short} more not priced because token counts had just failed"
                      if skipped_short else ""))
    return out


def rate_limit_warning(count) -> list[str]:
    """Counts estimated because they gave up (Anthropic's rate limit, or the network: a closed
    laptop, say), or were skipped right after one did. Interpolated from the counts around them (the same as the
    requests a normal run does not count), so a few cost little; many are worth a rerun."""
    est = count.rate_limited + getattr(count, "skipped_busy", 0)
    if not est:
        return []
    share = est / max(count.calls + getattr(count, "skipped_busy", 0), 1)
    whys = getattr(count, "gave_up", None) or {"rate limit": count.rate_limited}
    names = {"network": "the network connection failed", "rate limit": "Anthropic's rate limit was busy",
             "overloaded": "Anthropic was overloaded"}
    out = ["", f" {est:,} token counts were estimated because {' and '.join(names[w] for w in sorted(whys))} "
               f"({count.rate_limited} gave up, {getattr(count, 'skipped_busy', 0)} skipped right after)."]
    if share > UNRELIABLE_SHARE:
        out += [f"*** That is {100 * share:.0f}% of the counts: run the benchmark again later for a precise result."]
        if "rate limit" in whys:
            out += ["    The limit is shared by everyone on your account (for example many people running it at once)."]
    return out


def summarize(rows: list[dict]) -> list[str]:
    ok = [r for r in rows if "skipped" not in r]
    lines = []

    def line(label, group):
        pt, ot = sum(r["plain_tokens"] for r in group), sum(r["ours_tokens"] for r in group)
        pc, oc = sum(r["plain_cost"] for r in group), sum(r["ours_cost"] for r in group)
        lines.append(f"  {label:26s} {len(group):4d} sessions  {_pct(ot, pt):5.1f}% fewer tokens  "
                     f"{_pct(oc, pc):5.1f}% cheaper  (${pc:,.2f} -> ${oc:,.2f})")
    line("ALL", ok)
    for title, key in (("by model", lambda r: _version(r["model"])), ("by length", lambda r: _bucket(r["requests"])),
                       ("by compactions", lambda r: "no compaction" if not r["compactions"]
                        else "1 compaction" if r["compactions"] == 1 else "2+ compactions")):
        lines.append(f" {title}:")
        groups: dict[str, list] = {}
        for r in ok:
            groups.setdefault(key(r), []).append(r)
        for g in sorted(groups):
            line(g, groups[g])
    return lines


def factor_sensitivity(rows: list) -> list[str]:
    """One line, only when some session priced its removed thinking with the fallback:
    how far the headline would move if that value were 30% off either way."""
    fb = [r for r in rows if r.get("factor_source") == "fallback" and r.get("thinking_chars_removed")]
    if not fb:
        return []
    plain = sum(r["plain_cost"] for r in rows)
    base = sum(r["ours_cost"] for r in rows)
    lo = base - sum(r["ours_cost"] - r["ours_cost_factor_lo"] for r in fb)
    hi = base - sum(r["ours_cost"] - r["ours_cost_factor_hi"] for r in fb)
    spread = max(abs(_pct(lo, plain) - _pct(base, plain)), abs(_pct(hi, plain) - _pct(base, plain)))
    return [f" thinking fallback used for {len(fb)} session(s): if {DEFAULT_SIG_FACTOR:.3f} were 30% off, "
            f"\"cheaper\" would move by at most {spread:.1f} points"]


# Measured on an M3 Max (64 GB), experiments/final_check.py, 8 real breaks, 2026-10-23: the
# local AI stages took 291-1214 s per break (median ~650 s) with the 35B; Nimble alone is
# quicker (fast tier, no deep stages or check), here estimated at a third of that.
SECONDS_PER_BREAK = {"deep": 650, "fast": 220}
FULL_MIN_CONTEXT = 60_000      # a break below this rarely has old history worth compacting


def estimate_calls(data, step: int, after_s: float) -> int:
    """count_tokens calls a run will make, before rate limits: a pair on every `step`-th
    request, plus a pair per break longer than `after_s` (the trim decision) and per break of
    SHORT_BREAK_S to `after_s` (priced for the shorter-breaks line). An upper bound for the
    breaks: one with too little old history is not counted. Measured 2026-12-15: the
    samples-only estimate said 2,622 for a run that made 3,334 (318 decisions, ~500 short)."""
    n_req = sum(len(d.requests) for d in data)
    breaks = 0
    for d in data:
        reqs = d.requests
        for k in range(1, len(reqs)):
            gap = sim._ts(reqs[k].timestamp) - sim._ts(reqs[k - 1].timestamp)
            breaks += gap > SHORT_BREAK_S
    return n_req * 2 // step + 2 * breaks + 50


def full_estimate(data, after_s: float, tier: str) -> tuple[int, float]:
    """(breaks that may get a compaction, seconds of local AI) for `--benchmark full`:
    an upper bound, since only breaks whose compaction pays are pruned."""
    n = 0
    for d in data:
        reqs = d.requests
        for k in range(1, len(reqs)):
            if sim._ts(reqs[k].timestamp) - sim._ts(reqs[k - 1].timestamp) > after_s \
                    and reqs[k].context >= FULL_MIN_CONTEXT:
                n += 1
    return n, n * SECONDS_PER_BREAK.get(tier, SECONDS_PER_BREAK["deep"])


def _hours(seconds: float) -> str:
    h = seconds / 3600
    return f"about {h:.0f} hours" if h >= 1.5 else f"about {max(1, round(seconds / 60))} minutes"


def run(step: int = 8, since: str | None = None, yes: bool = False, out: Path | None = None,
        mode: str = "fast") -> int:
    # Sessions that already went through TokenSaver are included: their plain sizes are rebuilt
    # from the original messages (see replay), so before, after, or only-with TokenSaver all count.
    data = [d for d in sim.sessions(include_rewritten=True) if not since or d.session.ended[:10] >= since]
    data = [d for d in data if all(r.model.startswith("claude") for r in d.requests)]
    n_req = sum(len(d.requests) for d in data)
    after_s, payback = config.SPECS["bg_after_min"].default * 60, config.SPECS["bg_warm_payback_max"].default
    tier = None
    if mode == "full":
        from . import localai, prune as pr
        tier, why = pr.tier()
        if tier == "off":
            print(f"`--benchmark full` runs the local AI models, and this machine has none ({why}; "
                  f"local AI: {localai.describe()}).")
            print("Run `tokensaver --benchmark` (fast) instead: it covers everything except local AI.")
            return 2
        step = 1
    calls = estimate_calls(data, step, after_s)
    print(f"TokenSaver benchmark {__version__} ({mode}): {len(data)} Claude Code sessions, "
          f"{n_req:,} requests on this machine.")
    print("It replays each one through today's TokenSaver and compares with what you actually sent.")
    n_ts = sum(1 for d in data if getattr(d, "through_ts", False))
    if n_ts:
        print(f"{n_ts} of them already went through TokenSaver: their plain Claude Code size is rebuilt from "
              "the original messages, and what you paid is shown as a measured saving.")
    print(f"About {calls:,} token counts (Anthropic's count_tokens endpoint: free, no messages are created),")
    print(f"roughly {max(1, calls // 250)}-{max(2, calls // 120)} minutes, longer when Anthropic's rate limit is "
          f"busy (it says so while it waits).")
    print("They send your sessions' messages to Anthropic, which processed them originally. "
          "The result file holds numbers only.")
    if mode == "full":
        breaks, secs = full_estimate(data, after_s, tier)
        print(f"Full mode also runs local AI ({tier} tier) on each break that gets a compaction: up to "
              f"{breaks} breaks, {_hours(secs + calls / 180 * 60)} in all on this machine. It can run "
              "overnight; the models pause while you use the computer hard.")
    else:
        print("Fast mode leaves out local AI (about 0.5-1% more where a machine runs it): "
              "`tokensaver --benchmark full` includes it and takes hours.")
    cred = credentials()
    if cred is None:
        print("\nNo credentials: log in to Claude Code, or set ANTHROPIC_API_KEY.")
        return 2
    auth, source = cred
    print(f"Credentials: your {source} (read here, never printed or stored).")
    if not yes:
        if not sys.stdin.isatty():
            print("\nRun with --yes to start.")
            return 3
        if input("\nStart? [y/N] ").strip().lower() not in ("y", "yes"):
            return 1
    count = Counter(auth, refresh=credentials)
    # Cache keep-alive is part of TokenSaver unless switched off: replayed with the proxy's
    # own rule, on this user's day ends from their interactive sessions.
    from . import keepalive as ka
    ka_ends = None
    if config.get("cache_keepalive") != "off":
        ka_ends = ka.day_ends([sim._ts(r.timestamp) for d in data
                               if ka.interactive(f"(external, {ka._entrypoint(d.session.path) or 'cli'})")
                               for r in d.requests])
    # The main conversation's cache lifetime as TokenSaver would set it here (`cachettl`):
    # 1 hour where this user's history shows it is cheaper, unless they set it themselves.
    ttl_now, ttl_ours = cachettl.current()
    ttl_decision = cachettl.choose()
    main_ttl = None
    if (ttl_now is None or ttl_ours) and cachettl.load_state().get("mode") != "off" \
            and (ttl_decision["set"] or cachettl.load_state().get("mode") == "on"):
        main_ttl = "1h"
    pruner = None
    if mode == "full":
        import tempfile
        from . import proxy
        state = Path(tempfile.mkdtemp(prefix="tokensaver-bench-"))
        seq = [0]

        def pruner(cand, hist):
            seq[0] += 1
            t = time.time()
            got, _ = proxy.prune_offline(f"bench-{seq[0]}", hist, dict(cand), state)
            print(f"      local AI on a break: {cand['new_tokens']:,} -> {got.get('new_tokens', cand['new_tokens']):,} "
                  f"tokens ({time.time() - t:.0f}s)", flush=True)
            return dict(cand, **{k: got[k] for k in ("text", "new_tokens", "drop_refs", "stage") if k in got})
    print("\nmeasuring thinking tokens per model...", flush=True)
    factors = thinking_factors(data, count)
    for m, fa in factors.items():
        print(f"  {_version(m)}: {fa['value']:.3f} tokens per signature char ({fa['how']})")
    fallback = {"value": DEFAULT_SIG_FACTOR, "source": "fallback", "n": 0, "how": "fallback"}
    rows, t0 = [], time.time()
    scans: dict = {}                # session -> big pastes found (`paste_scan`)
    with_pastes: dict = {}          # session -> its replay with `bg_trim_pastes` on
    # The replay's own size estimates (worth_compacting, choose_cut) use the same
    # per-model rate as its arithmetic, not the default.
    bg.SIG_FACTOR = lambda model=None: factors.get(model, fallback)["value"]
    for i, d in enumerate(sorted(data, key=lambda d: len(d.requests)), 1):
        fa = factors.get(d.session.primary_model, fallback)
        f = fa["value"]
        bg.MODEL.set(d.session.primary_model)
        t = time.time()
        repaired_before = sum(count.repairs.values())
        calls0, waited0 = count.calls, getattr(count, "waited_s", 0.0)
        try:
            r = replay(d, count, step, after_s, payback, f, prune=pruner, keepalive_ends=ka_ends,
                       main_ttl=main_ttl)
        except Exception as exc:
            r = {"skipped": f"{type(exc).__name__}"}
        if sum(count.repairs.values()) > repaired_before:
            count.repaired_sessions += 1
        # Where the time went: wall-clock seconds, calls made, and time spent waiting for the
        # rate limit (wall clock too, within `seconds`).
        r.update(seconds=round(time.time() - t, 1), calls=count.calls - calls0,
                 waited_s=round(getattr(count, "waited_s", 0.0) - waited0, 1))
        r["session"] = hashlib.sha256(d.stem.encode()).hexdigest()[:8]     # not the real id
        r["factor_source"] = fa["source"]
        rows.append(r)
        # Giant pasted logs: the same session again with trims cutting them, so one run says
        # what `bg_trim_pastes` would save here and what it would have lost.
        try:
            scan = paste_scan(transcripts.api_history(d.session.path)[0])
        except Exception:
            scan = {"qualifying": 0, "left_alone": {}}
        if scan["qualifying"] or scan["left_alone"]:
            scans[r["session"]] = scan
        if scan["qualifying"] and "skipped" not in r:
            try:
                v = replay(d, count, step, after_s, payback, f, prune=pruner, keepalive_ends=ka_ends,
                           main_ttl=main_ttl, pastes=True)
            except Exception as exc:
                v = {"skipped": f"{type(exc).__name__}"}
            with_pastes[r["session"]] = v
            if "skipped" not in v:
                print(f"         with giant pastes cut: {_pct(v['ours_cost'], v['plain_cost']):5.1f}% cost  "
                      f"compactions {v['compactions']}", flush=True)
        if "skipped" in r:
            print(f"  [{i}/{len(data)}] skipped: {r['skipped']}", flush=True)
            continue
        print(f"  [{i}/{len(data)}] {r['requests']:5d} requests, {_version(r['model']):10s} "
              f"{_pct(r['ours_tokens'], r['plain_tokens']):5.1f}% tokens  {_pct(r['ours_cost'], r['plain_cost']):5.1f}% cost  "
              f"compactions {r['compactions']}  ({time.time() - t:.0f}s)", flush=True)
    ok = [r for r in rows if "skipped" not in r]
    n_ts = sum(1 for r in ok if r.get("through_tokensaver"))
    lines = ["", "What TokenSaver saves on this machine (defaults, vs plain Claude Code, "
                 + ("with local AI, every request counted). " if mode == "full" else
                    "without local AI: `--benchmark full` includes it). ")
                 + "One side of each session is what you were billed: TokenSaver's for the "
                 f"{n_ts} that went through it, plain Claude Code's for the {len(ok) - n_ts} that did not; "
                 "the other side is that bill with only the difference priced."]
    state = machine_state()
    lines += summarize(rows)
    lines += [cache_lifetime_line(ok, ttl_decision, main_ttl),
              *measured_line(ok),
              *live_line(ok),
              *machine_line(state),
              *trims_lines(ok, payback, after_s / 60),
              *_soft(pastes_lines, rows, with_pastes, scans),
              f" token counts: {count.calls:,} calls, {count.failed} failed"
              + (f" ({'; '.join(f'{k} x{v}' for k, v in sorted(count.errors.items(), key=lambda kv: -kv[1])[:3])})"
                 if count.errors else "")
              + (f", {count.rate_limited} gave up on a rate limit after waiting" if count.rate_limited else ""),
              (" history repairs so Anthropic's counter accepts it (the same on both sides): "
               + ", ".join(f"{v} {k}" for k, v in sorted(count.repairs.items()))
               + f" in {count.repaired_sessions} sessions") if count.repairs else " history repairs: none needed",
              *([f" transcripts: {dups:,} repeated records or tool calls left out (the API saw each once)"]
                if (dups := sum(r.get("transcript_duplicates") or 0 for r in rows)) else []),
              *([" refused counts retried with the named message made stricter: "
                 + ", ".join(f"{v} at level {k}" for k, v in sorted(count.escalated.items()))]
                if count.escalated else []),
              keepalive_line(ok, ka_ends),
              auto_compact_line(ok),
              # no same-quote nesting inside f-strings: Python before 3.12 (macOS's own 3.9) rejects it
              " thinking: " + ", ".join(f"{_version(m)} {fa['value']:.3f} ({fa['source']})"
                                        for m, fa in factors.items()),
              f" took {(time.time() - t0) / 60:.0f} min"
              + (f", of which counts waited about {getattr(count, 'waited_s', 0.0) / 60:.0f} min for "
                 f"Anthropic's rate limit (results are unaffected)"
                 if getattr(count, "waited_s", 0.0) >= 120 else "")]
    lines += factor_sensitivity(ok)
    lines += reliability(ok, count)
    lines += rate_limit_warning(count)
    print("\n".join(lines))
    report = {"tokensaver": __version__, "commit": commit(), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "step": step, "mode": mode,
              "settings": {"bg_after_min": after_s / 60, "bg_warm_payback_max": payback},
              "cache_ttl": {"main_ttl": main_ttl, **ttl_decision},
              "thinking_factors": factors,
              # Giant pasted logs (`bg_trim_pastes`): what each session's big pastes were, and its
              # replay with trims cutting them (numbers only, like the rows).
              "pastes": {"scans": scans, "with": {s: {k: v.get(k) for k in (
                  "skipped", "plain_cost", "ours_cost", "plain_tokens", "ours_tokens", "compactions", "trims")}
                  for s, v in with_pastes.items()}},
              "counts": {"calls": count.calls, "failed": count.failed, "rate_limited": count.rate_limited,
                         "login_renewed": count.refreshed,
                         "waited_s": round(getattr(count, "waited_s", 0.0), 1),
                         "skipped_busy": count.skipped_busy, "gave_up": count.gave_up,
                         "attempts": count.attempts, "repairs": count.repairs,
                         "repaired_sessions": count.repaired_sessions,
                         "escalated": {str(k): v for k, v in sorted(count.escalated.items())},
                         "transcript_duplicates": sum(r.get("transcript_duplicates") or 0 for r in rows)},
              "rejections": count.rejections,
              "machine": state,
              "summary": lines[1:], "sessions": rows}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = out or OUT_DIR / f"benchmark-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1))
    print(f"\nSaved {path} (numbers only; safe to share).")
    return 0
