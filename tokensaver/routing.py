"""Route every Claude Code launch through the proxy: `~/.claude/settings.json` `env`.

Claude Code applies that `env` block to every launch: the CLI, and the VS Code
and JetBrains extensions (docs: code.claude.com, env-vars and settings). So
with three entries there, plain `claude` saves with no wrapper. What it does
not have is a fallback: if the gateway is down, Claude Code retries and then
says it cannot reach the API. Hence `watchdog`, which takes these entries out
while the proxy is down and puts them back when it is up.

Rules:
* Only keys we added are ever removed, and only while they still hold our
  value (the user or another tool may have changed one since).
* A value we replaced (for example a company gateway in ANTHROPIC_BASE_URL,
  which the proxy then chains to as its upstream) is put back when ours is
  taken out.
* Writes are atomic and re-read the file just before writing; an unparseable
  settings file is never touched. Setup and uninstall keep a backup; the
  watchdog's flips do not (they would pile up).
* State (what we added and replaced, on or off and why) is in
  ~/.tokensaver/routing.json.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from . import claude_settings, config, vault

SETTINGS = claude_settings.SETTINGS
STATE = vault.VAULT_DIR / "routing.json"


def wanted() -> dict[str, str]:
    return {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{config.get('port')}",
            "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1",
            # Claude Code turns tool search off behind a non-Anthropic base URL;
            # the proxy forwards tool_reference blocks, so it stays on (measured:
            # without it every tool definition was sent in full, ~2.5-6% of the bill).
            "ENABLE_TOOL_SEARCH": "true"}


def read_settings() -> dict | None:
    """settings.json as a dict ({} if missing); None if it will not parse."""
    return claude_settings.read_json(SETTINGS)


def write_settings(data: dict, backup: bool = True) -> None:
    claude_settings.write_json(SETTINGS, data, backup=backup)


def state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def _save_state(st: dict) -> None:
    STATE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE)


def is_on() -> bool:
    data = read_settings() or {}
    env = data.get("env") if isinstance(data.get("env"), dict) else {}
    return env.get("ANTHROPIC_BASE_URL") == wanted()["ANTHROPIC_BASE_URL"]


def enable(why: str, backup: bool = True) -> str:
    """Put our entries in. Returns what happened."""
    data = read_settings()
    if data is None:
        raise RuntimeError(f"{SETTINGS} does not parse; not touching it")
    env = dict(data.get("env") or {}) if isinstance(data.get("env"), (dict, type(None))) else None
    if env is None:
        raise RuntimeError(f"{SETTINGS} has a non-object `env`; not touching it")
    st = state()
    added, replaced = dict(st.get("added") or {}), dict(st.get("replaced") or {})
    changed = []
    for k, v in wanted().items():
        cur = env.get(k)
        if cur == v:
            added.setdefault(k, v)
            continue
        if cur is not None and k not in added:
            if k == "ENABLE_TOOL_SEARCH":
                continue                 # the user's own choice wins
            replaced[k] = cur
        env[k] = v
        added[k] = v
        changed.append(k)
    if changed:
        data["env"] = env
        write_settings(data, backup=backup)
    _save_state({"managed": True, "added": added, "replaced": replaced, "on": True, "why": why,
                 "at": time.time(), "flips": st.get("flips", 0) + (1 if changed and st.get("managed") else 0)})
    return f"set {', '.join(changed)} in {SETTINGS}" if changed else "already routed"


def next_midnight(now: float | None = None) -> float:
    """The next local midnight, as a timestamp (`tokensaver pause` lasts until then)."""
    import datetime as dt
    t = dt.datetime.fromtimestamp(now if now is not None else time.time())
    return (t.replace(hour=0, minute=0, second=0, microsecond=0) + dt.timedelta(days=1)).timestamp()


def pause_due(st: dict | None = None, now: float | None = None) -> bool:
    """A `tokensaver pause` whose time is up."""
    st = state() if st is None else st
    until = st.get("until")
    return (not st.get("on") and str(st.get("why", "")).startswith("pause")
            and until is not None and (now if now is not None else time.time()) >= float(until))


def disable(why: str, backup: bool = True, forget: bool = False, until: float | None = None) -> str:
    """Take our entries out (restoring anything we replaced). `forget`: uninstall.
    `until`: a pause, which the watchdog ends at that time."""
    st = state()
    added, replaced = dict(st.get("added") or {}), dict(st.get("replaced") or {})
    data = read_settings()
    if data is None:
        raise RuntimeError(f"{SETTINGS} does not parse; not touching it")
    env = dict(data.get("env") or {}) if isinstance(data.get("env"), dict) else {}
    changed = []
    for k, v in added.items():
        if env.get(k) != v:
            continue                    # changed by someone else since: leave it
        if k in replaced:
            env[k] = replaced[k]
        else:
            env.pop(k)
        changed.append(k)
    if changed:
        if env:
            data["env"] = env
        else:
            data.pop("env", None)
        write_settings(data, backup=backup)
    if forget:
        try:
            STATE.unlink()
        except OSError:
            pass
    else:
        new = dict(st, on=False, why=why, at=time.time(), flips=st.get("flips", 0) + (1 if changed else 0))
        new.pop("until", None)
        if until is not None:
            new["until"] = until
        _save_state(new)
    return f"removed {', '.join(changed)} from {SETTINGS}" if changed else "nothing of ours to remove"


# Entries lost twice within this long: stop putting them back (something keeps removing them,
# perhaps on purpose) and say so instead.
LOST_AGAIN_S = 24 * 3600


def lost(st: dict | None = None) -> str | None:
    """Our entries gone from settings.json while TokenSaver means to be on, removed by
    something other than TokenSaver (seen 2026-12-16 on a coworker's machine: routing.json
    "on", 0 flips, no ANTHROPIC_BASE_URL). None when all is as meant (or the file will not
    parse); "missing"; or the other address now in its place."""
    st = state() if st is None else st
    if not (st.get("managed") and st.get("on")):
        return None
    data = read_settings()
    if data is None:
        return None
    env = data.get("env") if isinstance(data.get("env"), dict) else {}
    cur = env.get("ANTHROPIC_BASE_URL")
    if cur == wanted()["ANTHROPIC_BASE_URL"]:
        return None
    return "missing" if not cur else str(cur)


def _settings_mtime() -> float | None:
    try:
        return SETTINGS.stat().st_mtime
    except OSError:
        return None


def repair(now: float | None = None) -> str | None:
    """From the watchdog, while the proxy answers: put lost entries back once; if they are
    lost again within LOST_AGAIN_S, or another address is there now, stay off and say why.
    Returns what it did, or None when nothing was lost."""
    now = time.time() if now is None else now
    st = state()
    what = lost(st)
    if what is None:
        return None
    mtime = _settings_mtime()
    if what != "missing":
        did = disable(f"lost: settings.json now points to {what}; `tokensaver setup` to go "
                      "through TokenSaver to it", backup=False)
        put_back = False
    elif now - float(st.get("lost_at") or 0) < LOST_AGAIN_S:
        did = disable("lost: something removed TokenSaver from settings.json twice in a day; "
                      "`tokensaver on` turns it back on", backup=False)
        put_back = False
    else:
        did = enable("watchdog: settings.json lost TokenSaver's entries; put back", backup=False)
        put_back = True
    _save_state(dict(state(), lost_at=now, lost_mtime=mtime, lost_put_back=put_back, lost_what=what))
    return ("put back: " if put_back else "left off: ") + did


def lost_line(st: dict | None = None, now: float | None = None) -> str | None:
    """One line for status and doctor about the last loss (shown for a week, or while it
    keeps TokenSaver off)."""
    st = state() if st is None else st
    changed = (f" (settings.json changed {time.strftime('%m-%d %H:%M', time.localtime(st['lost_mtime']))})"
               if st.get("lost_mtime") else "")
    if not st.get("on") and str(st.get("why", "")).startswith("lost:"):
        return f"TokenSaver is off: {st['why'][len('lost: '):]}{changed}"
    at = st.get("lost_at")
    if not at:
        return None
    now = time.time() if now is None else now
    when = time.strftime("%m-%d %H:%M", time.localtime(float(at)))
    if st.get("lost_put_back") and now - float(at) < 7 * 86400:
        return (f"something other than TokenSaver removed its entries from settings.json{changed}; "
                f"the watchdog put them back {when}. Sessions started before then went straight to Anthropic")
    return None


def lost_notice() -> str | None:
    """`lost_line` the first time it is asked for a given loss (any `tokensaver` command)."""
    st = state()
    line = lost_line(st)
    key = st.get("lost_at") or st.get("at")
    if not line or st.get("lost_noticed") == key:
        return None
    try:
        _save_state(dict(st, lost_noticed=key))
    except OSError:
        pass
    return line


def overridden() -> list[str]:
    """Places that would win over our settings entry (doctor shows them)."""
    out = []
    if os.environ.get("ANTHROPIC_BASE_URL") and os.environ["ANTHROPIC_BASE_URL"] != wanted()["ANTHROPIC_BASE_URL"]:
        out.append(f"ANTHROPIC_BASE_URL in this shell's environment ({os.environ['ANTHROPIC_BASE_URL']})")
    for p in [Path.cwd() / ".claude" / "settings.json", Path.cwd() / ".claude" / "settings.local.json"] \
            + claude_settings.managed_paths():
        env = claude_settings.env_of(p)
        if env.get("ANTHROPIC_BASE_URL") not in (None, wanted()["ANTHROPIC_BASE_URL"]):
            out.append(f"ANTHROPIC_BASE_URL in {p}")
    return out
