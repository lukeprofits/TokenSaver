"""TokenSaver - CLI entry point. Most commands only read local files; `setup`,
`install`, `uninstall`, `config set` and `restart` change things, and say so."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import (__version__, doctor, install, proxy, report, sessions, simulate,
               vault)
from .transcripts import DEFAULT_ROOT, load

DEFAULT_THRESHOLDS = [400_000, 300_000, 200_000, 100_000]


HELP = """TokenSaver: spends fewer tokens on Claude Code without changing how you work.

Everyday commands:
  tokensaver status        is it on, off or paused?
  tokensaver off           turn it off: new Claude sessions go straight to Anthropic
                           (for example to use Remote Control); stays off until `on`
  tokensaver pause         turn it off for the rest of today; back on by itself at midnight
  tokensaver on            turn it back on (also ends a pause early)

Local AI (extra trimming during breaks, on computers that can run it):
  tokensaver local-ai      what it is doing (downloading, on, skipped and why)
  tokensaver local-ai off  never use or download it; `auto` (the default) or `on` to allow it

Cache keep-alive (a cheap read keeps Claude's cache alive through a daytime break):
  tokensaver keepalive     what it is doing and what it saved and spent
  tokensaver keepalive off never; `auto` (the default: once it has learned your usual hours) or `on`

Cache lifetime (how long Claude keeps your conversation cached between messages):
  tokensaver cache-ttl     what it is and why, from your own history
  tokensaver cache-ttl off leave it to Claude Code; `auto` (the default: 1 hour where your history
                           shows it is cheaper) or `on` (always 1 hour)

Checking and numbers:
  tokensaver doctor        is it installed and working?
  tokensaver proxy --stats what it has saved so far
  tokensaver --benchmark   what it would have saved on your past Claude sessions, in minutes
                           (asks first; uses Anthropic's free token counter)
  tokensaver --benchmark full
                           the same with local AI and every request counted: hours (it
                           shows an estimate and asks first)

Keeping it current, or removing it:
  tokensaver update        get the latest version
  tokensaver uninstall     remove it completely and put your settings back

After off or pause, Claude sessions already open keep using TokenSaver until you
restart them. Every command: tokensaver --help"""


def _toggle(cmd: str) -> int:
    """`tokensaver on|off|status`. Off takes TokenSaver's entries out of
    settings.json (the same three keys the watchdog removes) and leaves the
    proxy running, so sessions already open keep working. The watchdog only
    restores routing it removed itself, so off stays off until `on`."""
    from . import routing, service
    rs, h = routing.state(), service.health()
    if cmd == "status":
        if routing.is_on():
            state = "on"
        elif str(rs.get("why", "")).startswith("pause") and rs.get("until"):
            state = f"paused until {time.strftime('%a %H:%M', time.localtime(float(rs['until'])))}"
        elif str(rs.get("why", "")).startswith("lost:"):
            state = "off: " + rs["why"][len("lost: "):]
        elif routing.lost(rs):
            state = ("on, but something removed it from settings.json: new sessions go straight to "
                     "Anthropic until the watchdog puts it back (`tokensaver on` now)")
        elif str(rs.get("why", "")).startswith("off"):
            state = "off (`tokensaver on` to turn it back on)"
        elif str(rs.get("why", "")).startswith("watchdog"):
            state = "off for now: the proxy stopped answering; it comes back on by itself when the proxy is up"
        else:
            state = "off (not set up: `tokensaver setup`)"
        print(f"TokenSaver is {state}; proxy {'answering' if h else 'not answering'}")
        line = routing.lost_line(rs)
        if line and not line.startswith("TokenSaver is off"):
            print(line)
        pinned = service.pinned_python()
        if pinned and not Path(pinned).exists():
            print(f"the proxy's Python is gone ({pinned}): run `tokensaver update`")
        try:
            from . import proxy as _proxy
            paused = _proxy.pause_line()
            if paused:
                print(paused)
        except Exception:
            pass
        if h:
            from . import audit
            a = h.get("audit") or {}
            if a.get("on") and (a.get("paused") or a.get("disabled")):
                print(f"live measurement (audit): {audit.describe(a)}")
        try:
            from . import localai
            print(f"local AI: {localai.describe()}")
        except Exception:
            pass
        try:
            from . import keepalive
            print(f"cache keep-alive: {keepalive.describe()}")
        except Exception:
            pass
        try:
            from . import cachettl
            print(f"cache lifetime: {cachettl.describe()}")
        except Exception:
            pass
        return 0
    if cmd == "pause":
        until = routing.next_midnight()
        print(routing.disable("pause: turned off by the user until midnight", until=until))
        print(f"Paused until midnight ({time.strftime('%a %H:%M', time.localtime(until))}): new Claude Code sessions "
              "go straight to Anthropic until then. Sessions already open keep using TokenSaver until you restart "
              "them. `tokensaver on` ends the pause early.")
        return 0
    if not rs.get("managed") and cmd == "on" and not routing.is_on():
        print("TokenSaver routing was never set up here; run `tokensaver setup` first")
        return 1
    if cmd == "off":
        print(routing.disable("off: turned off by the user"))
        print("New Claude Code sessions now go straight to Anthropic (Remote Control works there). "
              "Sessions already open keep using TokenSaver until you restart them. `tokensaver on` to undo.")
        return 0
    if not h:
        print("The proxy is not answering, so TokenSaver stays off (see `tokensaver doctor`).")
        return 1
    print(routing.enable("on: turned on by the user"))
    # Claude Code reads settings.json `env` when a session starts (2.1.287: an open session never
    # re-reads it), the same reason `off` says open sessions keep using TokenSaver.
    print("New Claude Code sessions go through TokenSaver again. Sessions already open keep going "
          "straight to Anthropic until you restart them.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tokensaver", description=__doc__)
    ap.add_argument("--version", action="version", version=f"TokenSaver {__version__}")
    # Shared by every transcript-reading subcommand. Deliberately NOT also on
    # the top-level parser: argparse lets a subparser's defaults clobber a
    # parent value, so `--since` before the subcommand parsed cleanly and then
    # silently did nothing. One position, one meaning.
    src = argparse.ArgumentParser(add_help=False)
    src.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                     help=f"transcript directory (default: {DEFAULT_ROOT})")
    src.add_argument("--since", metavar="YYYY-MM-DD",
                     help="ignore sessions ending before this date")
    src.add_argument("--min-requests", type=int, default=1, metavar="N",
                     help="ignore sessions with fewer than N billed requests")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rep = sub.add_parser("report", parents=[src], help="measured baseline: tokens sent and what they cost")
    p_rep.add_argument("--reprice-as", metavar="MODEL",
                       help="price every request at this model's rates, e.g. claude-opus-5-5")

    sub.add_parser("doctor", parents=[src], help="what is configured, what it resolved to, what is assumed")

    p_ses = sub.add_parser("sessions", parents=[src], help="per-session cost, highest first")
    p_ses.add_argument("--limit", type=int, default=15)

    p_sim = sub.add_parser("simulate", parents=[src], help="replay sessions under compaction thresholds")
    p_sim.add_argument("--thresholds", type=int, nargs="+", default=DEFAULT_THRESHOLDS,
                       metavar="N", help="autoCompactWindow values to test")
    p_sim.add_argument("--reprice-as", metavar="MODEL")
    p_sim.add_argument("--rebuild-as", choices=("write", "input"), default="write",
                       help="how the resumed prefix bills after a compaction (default: write, "
                            "the pessimistic reading)")
    p_sim.add_argument("--post-tokens", type=int, default=simulate.MEASURED_POST_TOKENS,
                       metavar="N", help="post-compaction seed size")

    p_search = sub.add_parser("search", help="full-text search the vault (exact stored bytes)")
    p_search.add_argument("query")
    p_search.add_argument("--kind")
    p_search.add_argument("--limit", type=int, default=20)

    p_read = sub.add_parser("read", help="print one event's exact stored content")
    p_read.add_argument("event_id", type=int)
    p_read.add_argument("--head", type=int, metavar="N", help="first N characters only")
    p_read.add_argument("--tail", type=int, metavar="N", help="last N characters only")

    sub.add_parser("vault", help="vault statistics")

    sub.add_parser("install", help="add the vault hooks to Claude Code settings")
    p_un = sub.add_parser("uninstall", help="remove TokenSaver completely (Claude Code goes back to direct)")
    p_un.add_argument("--yes", action="store_true", help="do not ask (keeps your data unless --purge)")
    g_un = p_un.add_mutually_exclusive_group()
    g_un.add_argument("--purge", action="store_true", help="also delete ~/.tokensaver (vault, settings, logs)")
    g_un.add_argument("--keep-data", action="store_true", help="keep ~/.tokensaver without asking")

    p_prox = sub.add_parser("proxy", help="the gateway: relay API traffic, rewriting only what stays byte-stable")
    p_prox.add_argument("--port", type=int, default=proxy.PORT)
    p_prox.add_argument("--upstream", default=proxy.UPSTREAM)
    p_prox.add_argument("--stats", action="store_true",
                        help="report what the relay saw, including the cache check")
    p_prox.add_argument("--reset-fallback", action="store_true",
                        help="clear an automatic fallback so rewriting resumes")
    p_prox.add_argument("--service", action="store_true",
                        help="run as the background service (launchd): wait on a busy port, drain on stop")

    p_setup = sub.add_parser("setup", help="install TokenSaver for this machine (shows the plan, asks once)")
    p_setup.add_argument("--dry-run", action="store_true")
    p_setup.add_argument("--yes", action="store_true", help="apply without asking")
    p_setup.add_argument("--refresh", action="store_true", help=argparse.SUPPRESS)   # used by `update`
    p_setup.add_argument("--route", choices=("settings", "alias"), default="settings",
                         help="settings (default): every Claude Code launch, terminal and IDE, goes through "
                              "tokensaver; alias: only shell aliases (claude-ts), as before")
    p_setup.add_argument("--shell-rc", choices=("yes", "no"), default="yes",
                         help="with --route alias: edit the shell rc (default) or print the aliases")
    p_setup.add_argument("--audit", choices=("on", "off"))
    p_setup.add_argument("--no-service", action="store_true")
    p_setup.add_argument("--with-hooks", action="store_true", help="also install vault hooks")
    p_setup.add_argument("--statusbar", choices=("yes", "no"), default="yes",
                         help="show ⚡ and the % saved in Claude Code's status line (default yes)")
    p_setup.add_argument("--local-ai", choices=("auto", "on", "off"),
                         help="local models that trim a little more during breaks (~0.5-1%% more), downloaded "
                              "in the background: auto (default) only if this machine has the memory and more "
                              "than 100 GB free disk; on: skip the disk check; off: never")
    p_setup.add_argument("--with-prune", action="store_true", help=argparse.SUPPRESS)   # old name for --local-ai on
    p_setup.add_argument("--aliases", choices=("try", "replace"), default="try",
                         help="try: add claude-ts beside your aliases (default); replace: reroute claude itself")
    sub.add_parser("restart", help="restart the background proxy once nothing is in flight")
    sub.add_parser("on", help="turn TokenSaver back on for new Claude Code sessions")
    sub.add_parser("off", help="turn TokenSaver off: new Claude Code sessions go straight to Anthropic "
                              "(for example to use Remote Control); `tokensaver on` undoes it")
    sub.add_parser("pause", help="turn TokenSaver off until midnight (local time), then back on by itself")
    sub.add_parser("status", help="is TokenSaver on, off or paused, and is the proxy answering")
    sub.add_parser("help", help="the everyday commands, in plain words")
    sub.add_parser("update", help="pull the latest TokenSaver and restart the proxy")
    p_ka = sub.add_parser("keepalive", help="keep the cache warm through daytime breaks: show, or set auto | on | off")
    p_ka.add_argument("mode", nargs="?", choices=("auto", "on", "off"))
    p_ct = sub.add_parser("cache-ttl", help="the main conversation's cache lifetime: show, or set auto | on | off")
    p_ct.add_argument("mode", nargs="?", choices=("auto", "on", "off"))
    p_ai = sub.add_parser("local-ai", help="local models for break-time trimming: show, or set auto | on | off")
    p_ai.add_argument("mode", nargs="?", choices=("auto", "on", "off"))
    p_ai.add_argument("--sync", action="store_true", help=argparse.SUPPRESS)      # the background download
    p_mig = sub.add_parser("migrate", help="move this machine from the old name (everytoken) to TokenSaver, once")
    p_mig.add_argument("--dry-run", action="store_true")
    p_mig.add_argument("--yes", action="store_true")
    sub.add_parser("watchdog", help=argparse.SUPPRESS)
    p_tune = sub.add_parser("tune", help="fit the compaction idle threshold to your own history (local)")
    p_tune.add_argument("--dry-run", action="store_true", help="show the choice, change nothing")
    p_tune.add_argument("--force", action="store_true", help="run even before enough real token data")

    p_bench = sub.add_parser("benchmark", help="what TokenSaver would have saved on this machine's own history "
                                                "(reads transcripts, changes nothing; free token counts)")
    p_bench.add_argument("mode", nargs="?", choices=("fast", "full"), default="fast",
                         help="fast (default, minutes): no local AI, every 8th request counted; "
                              "full (hours): with local AI, every request counted")
    p_bench.add_argument("--step", type=int, default=8, help="count every Nth request (default 8; full uses 1)")
    p_bench.add_argument("--since", metavar="YYYY-MM-DD", help="only sessions ending on or after this date")
    p_bench.add_argument("--yes", action="store_true", help="start without asking")
    p_bench.add_argument("--out", type=Path, help="where to write the shareable result (numbers only)")

    p_cfg = sub.add_parser("config", help="show or change settings (~/.tokensaver/config.json)")
    p_cfg.add_argument("action", nargs="?", choices=("list", "get", "set", "unset"), default="list")
    p_cfg.add_argument("name", nargs="?")
    p_cfg.add_argument("value", nargs="?")

    argv = list(sys.argv[1:] if argv is None else argv)
    # Any command that would stop the proxy refuses from a routed Claude session
    # (service.stopping_proxy_is_unsafe); this says "I am outside it, go ahead".
    if "--allow-proxy-restart" in argv:
        argv.remove("--allow-proxy-restart")
        from . import service as _sv
        _sv.ALLOW_PROXY_STOP = True
    # `tokensaver --benchmark` (a flag reads naturally for a one-off) is the benchmark command.
    if argv and argv[0] == "--benchmark":
        argv[0] = "benchmark"
    if not argv or argv[0] == "help":
        print(HELP)
        return 0
    args = ap.parse_args(argv)
    # The automatic safety pause, said once to a person at a terminal (never to the service,
    # the watchdog or a pipe, which would use up the notice unseen). `status` says it anyway.
    if args.cmd != "status" and sys.stderr.isatty():
        try:
            notice = proxy.pause_notice()
            if notice:
                print(f"\n*** {notice}\n", file=sys.stderr)
        except Exception:
            pass
        try:
            from . import routing as _routing
            notice = _routing.lost_notice()
            if notice:
                print(f"\n*** {notice}\n", file=sys.stderr)
        except Exception:
            pass

    if args.cmd == "setup":
        from . import setup as st
        return st.run(dry_run=args.dry_run, yes=args.yes, route=args.route, shell_rc=args.shell_rc,
                      audit=args.audit, service=not args.no_service, with_hooks=args.with_hooks,
                      aliases=args.aliases, statusbar=args.statusbar,
                      local_ai=args.local_ai or ("on" if args.with_prune else None), refresh=args.refresh)
    if args.cmd == "keepalive":
        from . import keepalive
        if args.mode:
            from . import config as cf
            cf.set_value("cache_keepalive", args.mode, "user", why="tokensaver keepalive")
            if args.mode != "off":
                st = keepalive.load_state()
                st.pop("auto_off", None)          # an explicit choice clears an automatic stop
                keepalive._save_state(st)
        print(f"cache keep-alive: {keepalive.describe()}  (`tokensaver keepalive auto|on|off`; "
              "takes effect within a minute, no restart)")
        return 0
    if args.cmd == "cache-ttl":
        from . import cachettl
        if args.mode:
            print(cachettl.set_mode(args.mode))
        print(f"cache lifetime: {cachettl.describe()}  (`tokensaver cache-ttl auto|on|off`; "
              "Claude Code picks it up on its next request)")
        return 0
    if args.cmd == "local-ai":
        from . import localai
        if args.sync:
            return localai.sync()
        if args.mode:
            print(localai.set_mode(args.mode))
            return 0
        print(f"local AI: {localai.describe()}  (setting: {localai.config.get('local_ai')}; "
              "`tokensaver local-ai auto|on|off`)")
        return 0
    if args.cmd == "watchdog":
        from . import watchdog
        print(watchdog.once())
        return 0
    if args.cmd == "migrate":
        from . import migrate
        return migrate.main(args.dry_run, args.yes)
    if args.cmd == "update":
        from . import update
        return update.run()
    if args.cmd == "benchmark":
        from . import benchmark
        return benchmark.run(step=args.step, since=args.since, yes=args.yes, out=args.out, mode=args.mode)
    if args.cmd == "tune":
        from . import tune as tn
        d = tn.run(apply=not args.dry_run, force=args.force)
        print(tn.render(d))
        if args.dry_run:
            print("(dry run: nothing changed)")
        return 0
    if args.cmd in ("on", "off", "pause", "status"):
        return _toggle(args.cmd)
    if args.cmd == "restart":
        from . import service as sv
        import time as _t
        h = sv.health()
        end = _t.time() + 600
        while h and h.get("inflight") and _t.time() < end:
            _t.sleep(1)
            h = sv.health()
        print("restarted" if sv.restart() else "restart did not come back (see ~/.tokensaver/proxy.log)")
        return 0
    if args.cmd == "config":
        from . import config as cfg
        if args.action in ("get", "set", "unset") and args.name not in cfg.SPECS:
            print(f"TokenSaver: unknown setting {args.name!r}; one of: {', '.join(cfg.SPECS)}",
                  file=sys.stderr)
            return 1
        if args.action == "set":
            if args.value is None:
                print("TokenSaver: config set NAME VALUE", file=sys.stderr)
                return 1
            cfg.set_value(args.name, args.value, "user", why="set by hand")
        elif args.action == "unset":
            cfg.unset(args.name, "user")
        if args.action == "get":
            value, source = cfg.resolve(args.name)
            print(f"{args.name} = {value!r}  ({source})")
            return 0
        print(f"settings ({cfg.PATH}); later sources win: default < tuned < user < env")
        for name, value, source, note in cfg.report():
            print(f"  {name:20s} {str(value):38s} {source:8s} {note}")
        if args.action in ("set", "unset"):
            print("restart the proxy for rewrite/port/upstream; the rest is picked up within a minute")
        return 0

    # Vault and settings commands need no transcripts.
    if args.cmd in ("search", "read", "vault", "install", "uninstall", "proxy"):
        if args.cmd == "proxy":
            if args.stats:
                print(proxy.stats())
                return 0
            if args.reset_fallback:
                return proxy.main(["--reset-fallback"])
            try:
                return proxy.serve(port=args.port, upstream=args.upstream, service=args.service)
            except OSError as exc:
                # Port in use or similar: one clear line, not a traceback.
                print(f"TokenSaver: cannot start the proxy on port {args.port}: {exc}",
                      file=sys.stderr)
                return 1
        if args.cmd == "vault":
            for k, v in vault.stats().items():
                print(f"  {k}: {v}")
        elif args.cmd == "search":
            try:
                hits = vault.search(args.query, limit=args.limit, kind=args.kind)
            except vault.QueryError as exc:
                print(f"TokenSaver: bad query: {exc}", file=sys.stderr)
                return 1
            if not hits:
                print("no matches")
            for ev in hits:
                flag = " [truncated by Claude Code]" if ev.truncated else ""
                print(f"  #{ev.id:<6} {ev.ts}  {ev.kind:<14} exit={ev.exit_code} "
                      f"{ev.bytes:>9,}b{flag}  {ev.summary}")
            return 0
        elif args.cmd == "read":
            got = vault.read(args.event_id)
            if not got:
                print(f"TokenSaver: no event {args.event_id}", file=sys.stderr)
                return 1
            ev, body = got
            if args.head:
                body = body[:args.head]
            elif args.tail:
                body = body[-args.tail:]
            print(f"# event {ev.id} {ev.kind} tool={ev.tool} exit={ev.exit_code} "
                  f"{ev.bytes:,} bytes {ev.ts}", file=sys.stderr)
            print(body)
        elif args.cmd == "install":
            print(install.install())
        else:
            # Everything setup did (service, aliases, its settings), plus hooks.
            from . import setup as st
            return st.uninstall(purge=True if args.purge else False if args.keep_data else None, yes=args.yes)
        return 0

    if not args.root.exists():
        print(f"TokenSaver: no transcript directory at {args.root}", file=sys.stderr)
        return 1
    sess = load(root=args.root, since=args.since, min_requests=args.min_requests)
    if not sess:
        print("TokenSaver: no sessions matched", file=sys.stderr)
        return 1

    if args.cmd == "report":
        print(report.render(sess, reprice_as=args.reprice_as))
    elif args.cmd == "doctor":
        print(doctor.render(sess))
    elif args.cmd == "sessions":
        print(sessions.render(sess, limit=args.limit))
    elif args.cmd == "simulate":
        print(simulate.render(sess, args.thresholds, reprice_as=args.reprice_as,
                              post_tokens=args.post_tokens, rebuild_as=args.rebuild_as))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
