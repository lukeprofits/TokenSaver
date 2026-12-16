"""Keep Claude Code working when the proxy is down.

Run every 15 s by launchd (StartInterval) or a systemd timer. Claude Code has
no fallback for an unreachable ANTHROPIC_BASE_URL, so when nothing answers on
the proxy's port for two checks in a row (or it answers too slowly for two
minutes) this takes our settings.json entries out (`routing.disable`):
new launches go straight to Anthropic, as if TokenSaver were not installed.
When the proxy answers again it puts them back. Sessions already running keep
the address they started with; the service manager restarts the proxy in
about 5 s, and Claude Code retries meanwhile.

It acts only when setup turned settings routing on (`routing.json` managed)
and never fights the user: a key someone else changed is left alone (see
`routing`). Every flip is recorded in the vault (`routing_flip`). Never raises.
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.request

from . import config, routing, vault

FAILS_TO_DISABLE = 2
# A proxy that takes the connection but answers slowly is alive and still relaying
# (measured 2026-12-10: three bypasses of 25-82 s while a session's requests went
# through it with its cache read). A truly hung one hangs Claude's requests too, so
# it is still bypassed, after 2 minutes of slow checks instead of 15 s.
SLOW_TO_DISABLE = 8
STATE = vault.VAULT_DIR / "watchdog.json"


def healthy(timeout: float = 2.0) -> bool:
    for prefix in ("_tokensaver", "_everytoken"):     # a proxy started before the rename
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{config.get('port')}/{prefix}/health",
                                        timeout=timeout) as r:
                return bool(json.loads(r.read()).get("ok"))
        except Exception:
            continue
    return False


def listening(timeout: float = 1.0) -> bool:
    """Something accepts connections on the proxy's port."""
    try:
        with socket.create_connection(("127.0.0.1", int(config.get("port"))), timeout=timeout):
            return True
    except OSError:
        return False


def probe() -> str:
    """"ok", "refused" (nothing listening: down) or "slow" (it takes the connection
    but gives no healthy answer in time)."""
    if not listening():
        return "refused"
    return "ok" if healthy() else "slow"


def _kind(result) -> str:
    """A check's result: older callers and tests pass a bool (False = down)."""
    if result is True:
        return "ok"
    if result is False or result is None:
        return "refused"
    return result if result in ("ok", "refused", "slow") else "slow"


def _load() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def _save(st: dict) -> None:
    try:
        STATE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(st))
        tmp.replace(STATE)
    except OSError:
        pass


def service_wait_health(seconds: float = 8.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if healthy(timeout=1.0):
            return True
        time.sleep(0.5)
    return False


def revive() -> str | None:
    """Start the proxy job if it is installed but not loaded at all.

    launchd/systemd restart a proxy that crashes (in ~5 s); what they cannot
    undo is a job that is not loaded. Measured 2026-10-23: setup booted the old
    job out and the new bootstrap failed, so nothing restarted it and every
    open Claude session failed for 16 minutes (the routing removal does not
    reach a session that is already open). A missing service file means it was
    uninstalled on purpose: then nothing is started."""
    from . import service
    try:
        if service.platform() == "macos":
            if service.PLIST.exists() and not service._loaded(service.LABEL):
                r = service._run(["launchctl", "bootstrap", service._domain(), str(service.PLIST)])
                if r.returncode != 0 and service._loaded(service.LABEL):
                    # "Bootstrap failed: 5" for a job that was loaded after all: the first
                    # `launchctl print` failed, not the job (seen 2026-12-10 and 12-11).
                    return None
                return "proxy job reloaded" if r.returncode == 0 else f"reload failed: {r.stderr.strip()[:120]}"
        elif service.platform() == "linux":
            if service.UNIT.exists() and not service.running() and \
                    service._systemctl("is-enabled", "--quiet", service.UNIT.name).returncode == 0:
                r = service._systemctl("start", service.UNIT.name)
                return "proxy unit started" if r.returncode == 0 else f"start failed: {r.stderr.strip()[:120]}"
    except Exception as exc:
        return f"revive error: {type(exc).__name__}"
    return None


def _free_gb() -> float | None:
    try:
        from . import machine
        b = machine.available_bytes()
        return round(b / 1e9, 1) if b else None
    except Exception:
        return None


def _run_ended(st: dict, now: float) -> None:
    """A run of failed checks just ended: one event says how it failed and for how
    long, with the free memory at its start, so the next one shows its cause."""
    kind, since = st.pop("bad_kind", None), st.pop("bad_since", None)
    mem = st.pop("bad_free_gb", None)
    if not kind or not since:
        return
    try:
        vault.record("proxy_" + ("slow" if kind == "slow" else "down"), tool="watchdog", index=False,
                     summary=f"proxy {'slow to answer' if kind == 'slow' else 'not answering'} for "
                             f"{round(now - since)} s (free memory {mem} GB)",
                     meta={"kind": kind, "seconds": round(now - since), "free_gb": mem})
    except Exception:
        pass


def once(check=probe) -> str:
    """One check. Returns what it did (for logs and tests)."""
    try:
        # An unfinished local AI download (laptop asleep, offline, logged out)
        # carries on by itself; this only reads a small state file otherwise.
        from . import localai
        if localai.kick():
            vault.record("local_ai", tool="watchdog", index=False, summary="local AI download restarted")
    except Exception:
        pass
    try:
        # Keep-alive learns this user's hours here, in its own process, so reading the
        # transcripts never competes with the proxy's request threads.
        from . import keepalive
        kst = keepalive.load_state()
        last = max(float(kst.get("learned_at") or 0), float(kst.get("learn_tried") or 0))
        if time.time() - last > keepalive.LEARN_EVERY_S:
            keepalive._update_state(learn_tried=time.time())   # a failing parse is not retried every 15 s
            keepalive.learn()
    except Exception:
        pass
    try:
        # The main conversation's cache lifetime, re-checked weekly from the transcripts.
        if routing.state().get("managed"):
            from . import cachettl
            did = cachettl.recheck()
            if did:
                vault.record("cache_ttl", tool="watchdog", index=False, summary=did)
    except Exception:
        pass
    try:
        # The proxy job's interpreter deleted (a Homebrew upgrade's cleanup, a pyenv version
        # removed): the proxy cannot start until setup pins a Python again. Said once per path.
        from . import service
        pinned = service.pinned_python()
        wst = _load()
        if pinned and not os.path.exists(pinned) and wst.get("py_missing") != pinned:
            vault.record("service_python_missing", tool="watchdog", index=False,
                         summary=f"the proxy's Python is gone ({pinned}): run `tokensaver update`")
            _save(dict(wst, py_missing=pinned))
    except Exception:
        pass
    try:
        rs = routing.state()
        if not rs.get("managed"):
            return "not managing routing"
        st = _load()
        now = time.time()
        kind = _kind(check())
        if kind == "refused":                # only a proxy that is not there needs starting
            revived = revive()
            if revived:
                try:
                    vault.record("proxy_revived", tool="watchdog", index=False, summary=revived)
                except Exception:
                    pass
                if revived.startswith("proxy") and service_wait_health():
                    kind = "ok"
        ok = kind == "ok"
        if ok:
            _run_ended(st, now)
        elif not st.get("bad_since"):
            st.update(bad_since=now, bad_kind=kind, bad_free_gb=_free_gb())
        elif kind == "refused":
            st["bad_kind"] = "refused"
        st["fails"] = 0 if ok else int(st.get("fails") or 0) + 1
        st["down"] = int(st.get("down") or 0) + 1 if kind == "refused" else 0
        st["last"] = now
        did = "no change"
        # Entries something else took out of settings.json (TokenSaver's own removals set
        # `on: false` first): put back while the proxy answers, at most once a day.
        lost = routing.repair(now) if ok and rs.get("on") else None
        if lost:
            did = lost
        elif ok and not rs.get("on") and rs.get("why", "").startswith("watchdog"):
            did = "restored: " + routing.enable("watchdog: proxy healthy again", backup=False)
        elif ok and routing.pause_due(rs):
            did = "pause over: " + routing.enable("watchdog: pause ended at midnight", backup=False)
        elif not ok and rs.get("on") and (st["down"] >= FAILS_TO_DISABLE or st["fails"] >= SLOW_TO_DISABLE):
            why = "proxy not answering" if st["down"] >= FAILS_TO_DISABLE else "proxy too slow to answer"
            did = "bypassed: " + routing.disable(f"watchdog: {why}", backup=False)
        _save(st)
        if did != "no change":
            try:
                meta = {"healthy": ok, "fails": st["fails"], "kind": kind, "free_gb": st.get("bad_free_gb")}
                if lost:
                    rs2 = routing.state()
                    meta.update(what=rs2.get("lost_what"), settings_mtime=rs2.get("lost_mtime"))
                vault.record("routing_lost" if lost else "routing_flip", tool="watchdog", index=False,
                             summary=did, meta=meta)
            except Exception:
                pass
        return did
    except Exception as exc:                 # a watchdog must never be the thing that breaks
        return f"error: {type(exc).__name__}"
