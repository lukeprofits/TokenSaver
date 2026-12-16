# TokenSaver

**A cheaper Claude Code bill, without changing how you work.** Install it once,
keep typing `claude` like always, and it quietly trims what Claude Code resends
on every message.

```sh
git clone https://github.com/lukeprofits/TokenSaver ~/.tokensaver/src && ~/.tokensaver/src/install.sh
```

The installer shows you everything it will change and asks once. After that,
Claude Code in your terminal, VS Code or JetBrains goes through TokenSaver
automatically. It runs on any computer, no AI model needed. You'll see a small
⚡ with the % saved in Claude Code's status line.

## How it works, in 7 slides

![A local optimization layer: Claude Code, then TokenSaver, then Anthropic. Kept word for word: everything you typed, everything Claude said, the most recent ~30K tokens, any line Claude referred to later. Trimmed down: old copies of file contents and old command output, which stay on disk.](docs/slides/1-where.png)

**It sits between Claude Code and Anthropic.** Your words and Claude's are never touched; only old copies of files and command output get trimmed.

![One real request: a thin new part on top of ~390K tokens of cached context, sent again on every request.](docs/slides/2-resend.png)

**Every request resends the whole conversation.** That repeated part is most of your bill.

![Keeping a 555K cached context is billed like 28K tokens ($0.11), while swapping in a smaller 378K one is billed like 756K tokens ($3.02).](docs/slides/3-every.png)

**Anthropic's cache makes resending cheap, so sending less can cost more.** Replacing the cache is the expensive part.

![Cost over time: at each swap the TokenSaver line jumps up a little, then grows more slowly than the line without it, leaving a savings gap.](docs/slides/4-crossover.png)

**So TokenSaver swaps only when it pays off:** a small one-time cost, then every request after is cheaper.

![The same real session with and without TokenSaver: 7.36M tokens and $18.76 without, 5.13M tokens and $13.33 with.](docs/slides/5-swap.png)

**A real session, with and without:** 30% fewer tokens over these 12 requests.

![After a night away: 593K tokens billed like 1.19M ($4.74) without TokenSaver, 365K billed like 730K ($2.93) with it, $1.81 saved.](docs/slides/6-brk.png)

**After a break of an hour or more, the swap is free**, because the cache has expired and everything gets re-sent anyway. That's where TokenSaver saves the most.

![Replayed on two developers' real Claude history: 23% and 14% cheaper. Quick questions save a tiny bit, medium sessions 5–10%, long sessions with breaks 25–45%.](docs/slides/7-numbers.png)

**Replayed on real history:** the longer the session and the more breaks, the bigger the saving.

## How much it saves

Replayed on 50 real Claude Code sessions (one developer, 28 days, mostly Opus;
`tokensaver --benchmark`, 0 failed counts):

| | plain Claude Code | with TokenSaver |
|---|---|---|
| tokens sent | 100% | **67%** (33% fewer) |
| bill | 100% | **74%** (26% cheaper) |
| bill, big working sessions | 100% | 70% (30% cheaper) |
| bill, medium sessions | 100% | 92% (8% cheaper) |
| bill, quick questions | 100% | about the same |

That includes keeping the cache warm through breaks (bumps paid for, also for
breaks nobody came back from) and leaves out local AI. On the 19 of those
sessions that really ran through TokenSaver while it was still being built, the
bill came out 12% lower as it ran.

Session sizes here count every request Claude Code makes, and it makes one
for each step: every file it reads, command it runs and edit it makes. So one
message from you is often several requests.

- **Big working sessions** are 200+ requests: typically 30–40 of your own
  messages of real coding work, often spread over a day with breaks.
- **Medium sessions** are 50–199 requests.
- **Quick questions** are under 50 requests, usually just one or two
  messages.

Big sessions with breaks in them save the most. Want your own number first?
This replays the Claude Code sessions already on your computer and changes
nothing:

```sh
git clone https://github.com/lukeprofits/TokenSaver && TokenSaver/tokensaver-cli benchmark
```

(It asks before starting: it uses Anthropic's free token counter with your
own Claude login. It takes minutes and leaves out local AI;
`tokensaver --benchmark full` includes it and counts every request, which takes
hours, so it shows an estimate first.)

## Commands

```sh
tokensaver help          # what each command does
tokensaver status        # is it on, off or paused?
tokensaver off           # turn it off: new Claude sessions go straight to Anthropic
tokensaver pause         # off for the rest of today, back on by itself at midnight
tokensaver on            # turn it back on (also ends a pause early)
tokensaver doctor        # is it installed and working?
tokensaver --benchmark   # what it would have saved on your past sessions (minutes)
tokensaver --benchmark full  # the same with local AI and every request counted (hours)
tokensaver local-ai      # local AI: downloading, on, or skipped and why (`off` to stop it)
tokensaver keepalive     # keep the cache warm through daytime breaks: on/off, saved and spent
tokensaver proxy --stats # what it has saved so far
tokensaver update        # get the latest version
tokensaver uninstall     # remove it completely
```

## It won't break Claude

- It never changes what you type, and never touches what Claude is working on
  right now.
- If TokenSaver stops working, Claude Code goes straight to Anthropic, the way
  it did before you installed it. That's true even if its folder gets deleted.
- It adds its own settings next to yours, keeps a backup, and changes nothing
  else. If your company already sends Claude through its own gateway,
  TokenSaver works with it or stays out of the way.
- If Anthropic ever refuses a request TokenSaver changed, it sends the request
  again exactly as Claude Code wrote it, so your turn still works, and that
  session goes back to plain Claude. That session loses Claude's earlier
  reasoning (it was tied to TokenSaver's version of the conversation) and
  rewrites its cache once. This has never happened; it's a safety net.
- If something goes wrong in two sessions in a day, TokenSaver pauses itself
  everywhere and the status line shows a red `⚡ paused`. It resumes by itself
  after a day (longer if it keeps happening, a week at most) or as soon as you
  update. `tokensaver status` says why, and `tokensaver proxy --reset-fallback`
  resumes it at once. It is never off for good without telling you.
- `tokensaver uninstall` removes everything and puts back anything it
  replaced.

---

## How it works, in detail

Every time Claude Code talks to Claude, it sends **the whole conversation**
again: every file Claude read, every command output, everything said so far.
And it talks to Claude a lot: once for your message, then again after every
file it reads, command it runs or edit it makes. In a long session, resending
all that is most of your bill.

Anthropic gives a big discount for resending exactly what it has seen in the
last hour (this is called the cache). So you can't just trim the conversation
whenever you like: changing anything Claude already saw throws the discount
away and costs more than it saves. TokenSaver works around that with two kinds
of steps:

1. **On every message, it tidies only what's new**, before Claude sees it for
   the first time. Nothing Claude already saw changes, so the discount stays.
2. **When you take a long break**, long enough that the discount would expire
   anyway, it trims old command output and file contents in the older part of
   the conversation. Resending costs the same at that moment either way, so the
   trimming is free and every request after it is smaller.

The break-time trimming is not Claude Code's `/compact`. It uses no AI and
costs nothing: it's fixed rules, like the every-message ones, that keep your
words and Claude's as written and cut down the bulky output Claude already
dealt with. Claude Code's own `/compact` still works as usual.

It's a small helper program on your own computer, sitting between Claude Code
and Anthropic. It doesn't use an AI model or an API key of its own.

### Step 1: on every message (instant, nothing lost)

| what it does | typical saving |
|---|---|
| **Long scripts in commands.** When Claude runs a long inline script, the history keeps a short reference instead of the whole script (it already ran). The reference can't run, so if Claude ever copies it, it just fails. Opus and newer only by default: a Sonnet session lost track of its own edits (`tokensaver config set script_shortening on|off` to change) | the biggest one on script-heavy work: ~5% of everything resent on this project's history |
| **Duplicate plans.** Plan mode puts the same plan in the history twice; one copy is kept | ~3.5%, in sessions that use plan mode |
| **JSON.** Compacts JSON output without losing anything | small for most people; a lot for JSON-heavy output |
| **Clutter.** Removes color codes and trailing spaces | under 1% |
| **Repeated lines.** A line repeated many times in a row becomes "this line, repeated N times" | helps on noisy logs |

Together these send about 7% less on script-heavy work, ~2% otherwise. It's
on every message and loses nothing.

### Step 2: during long breaks (the big one)

| what it does | needs | typical saving |
|---|---|---|
| **Trim old output.** In the older part of the conversation, old command output and file contents are cut to their first lines plus any line Claude referred to later, and a short list of the names that appeared there is added. Everything you and Claude wrote stays word for word, and the most recent part stays exactly as it was | nothing, any computer | every request after it is ~39% smaller; big sessions with several breaks ~30% cheaper |
| **Short names for long paths.** Long folder paths that repeat a lot get a short name, only when that actually saves tokens | nothing | 0–2%, often skipped |
| **Drop replaced pieces.** A small local AI model finds pieces that later work replaced (an old view of a file that was then edited, an attempt that was redone) | local AI (see below) | ~4% more |
| **Drop repeated pieces.** A larger local model finds things that were said again later | the larger local AI model | ~3% more |
| **Pick the lines that matter.** The larger model picks which lines of old output to keep | same | ~1% more |
| **Final check.** Before any AI-made trim is used, it quizzes both versions about the old conversation; if the trimmed one loses anything, the untrimmed one is used | same | none: it's the safety step |

Trimmed output can't be read back from the conversation, but the files are
still on disk and commands can be run again, so Claude re-reads what it needs.
If Claude starts re-reading files or re-running commands more often after
trimming, TokenSaver turns the break-time trimming off and tells you.

From Claude Code 2.1.334 (December 2026, rolling out), Claude Code's default
is to summarize a conversation at about 367K tokens on 1M-context models,
where before it waited until about 967K. A one-time prompt lets you keep 1M,
and `/autocompact` changes it any time. With the new default, sessions no
longer grow as big, so break-time trims save less than they did on older
histories. `tokensaver --benchmark` shows how much of your result came from
requests past the size your own setting compacts at. TokenSaver doesn't change
this setting. Whether its trims also delay Claude Code's summary hasn't been
measured yet.

## Local AI on powerful computers

Everything above "Drop replaced pieces" works on any computer with no AI
model. On a computer that can run them, TokenSaver also sets up local AI
models (free, on your own machine, through [ollama](https://ollama.com)) that
trim a little more during breaks. You don't have to do anything: it checks
your computer and only sets them up if both checks pass.

| your computer | what you get |
|---|---|
| any computer | everything on every message, plus the break-time trimming |
| Mac (Apple silicon) with 24 GB+ memory, or Linux with a 16 GB+ graphics card | + a small model (~9 GB) that drops replaced pieces |
| Mac with 48 GB+, or Linux with a 32 GB+ graphics card | + a larger model (~22 GB) that drops repeated pieces, trims old output, and runs the final check |
| less than that, or 100 GB or less of free disk | nothing extra: no models and no ollama are installed |

That's about 0.5–1% more saving.

- **Install stays fast.** The models download in the background after the
  installer finishes. TokenSaver works without them meanwhile and starts using
  them by itself once they're in. If the download is interrupted (sleep,
  offline), it picks up where it left off.
- **Uses your ollama.** If ollama is running on your computer, TokenSaver
  downloads the models into it. TokenSaver's own copy of ollama (in
  `~/.tokensaver/ollama`, no sudo, removed by `tokensaver uninstall`) is still
  being tested; until it ships, a computer without ollama gets no local AI, and
  `tokensaver local-ai` says so. Install ollama from ollama.com, then run
  `tokensaver update`.
- **On Linux** the models run on your graphics card, so the card's driver
  must be installed (on the processor alone they'd be too slow). Linux gets
  the models once their Linux builds have passed the same quality checks as
  the Mac ones; until then `tokensaver local-ai` says "not available on Linux
  yet".
- The models pause while you're working the computer hard or on battery.

```sh
tokensaver local-ai        # what it's doing: downloading (12 of 31 GB), on, or skipped and why
tokensaver local-ai off    # never use or download it (keeps any files; uninstall removes them)
tokensaver local-ai on     # download even with 100 GB or less free (never on a computer too small)
tokensaver local-ai auto   # the default: only when both checks pass
```

## Keeping the cache warm through breaks

Claude forgets its cached copy of your conversation an hour after it was last
used. Come back from lunch and the next message pays to send the whole
conversation again at the full price: 40 times what reading it from the cache
costs. Anthropic lets a program read the cache to keep it alive (they call it
pre-warming); nothing is generated and nothing is added to your conversation.

So 58 minutes into a break, just before the cache would go, TokenSaver can do
that read for you, for 2.5% of what losing the cache would cost. It only pays if
you come back. Most breaks (meetings, lunch) end within 1–3 hours, so it does
the read twice after a break, keeps going only while it's before your usual end
of day (learned from your own history), and never through the night. Only
bigger sessions, or ones you've come back to before, get it.

It stays out of the way:
- only while the session is open, only for Claude Code itself (not `claude -p`
  or scripts), only with Anthropic's own API;
- never when a break-time trim would run on your return anyway, and never when
  you're close to a rate limit;
- your login stays in memory only, for at most 12 hours, and is dropped if you
  log in as someone else;
- it checks every read; if one ever finds the cache already gone, it moves
  earlier, and a second time it turns itself off;
- it counts what it saved and spent, and turns itself off if fewer breaks come
  back warm than it needs to break even.

It's on by default, and each computer checks that it works there first: one
read per break until a break comes back to a warm cache; if two breaks come
back to a lost cache instead, it turns itself off. On this project's own
history (29 days, interactive sessions only) it cut the bill by under 1%
(`python3 experiments/keepalive.py` replays yours; `tokensaver --benchmark`
includes it). That is small because Claude Code compacts a session of 200K
tokens or more by itself about 55 minutes into a break (its `idleCompaction`
setting, on by default), so keep-alive leaves those alone and only helps
smaller ones. On a Pro or Max plan, these reads count toward your plan's usage.

**Cache lifetime.** Claude Code caches the main conversation for 1 hour only on
a Claude subscription within its plan's usage; with an API key, a cloud
provider or extra usage it uses 5 minutes. A 1-hour write costs 2× the input
price instead of 1.25×, so it pays only when you pause 5–60 minutes on a big
conversation. TokenSaver prices your own last 30 days both ways. Where 1 hour is
cheaper (on this project's history: $824 vs $1,181), or there's too little
history to tell, setup sets `promptCacheTtl: "1h"` in `~/.claude/settings.json`.
That covers the main conversation only; subagents keep 5 minutes. It's
re-checked weekly, a value you set yourself is never touched, and uninstall
takes ours out. With 1 hour, keep-alive can run, and Claude Code's own idle
compaction applies. On a 5-minute cache, keep-alive stays off and break-time
trims apply at any break over 15 minutes, since the cache is gone anyway.
`tokensaver cache-ttl` shows the numbers, and `off` leaves it to Claude Code.

**Giant pasted logs (off by default, being measured).** What you type is never
edited, with one optional exception. If you paste a whole log, stack trace or
data dump, a break-time trim can shorten it like old tool output. It only
applies to a pasted region of 200+ lines that is clearly machine output: never
prose, never code, never anything in the recent history kept word for word.
The trim keeps the paste's first and last 40 lines, one line of each kind of
error or warning, and every line you or Claude referred to later. Your own words
around the paste stay as written. `tokensaver --benchmark` prices it on your
history and checks it against what was actually used after each break.
Turn it on with `tokensaver config set bg_trim_pastes true`, and off with `false`.

```sh
tokensaver keepalive        # on or off, when it stops today, what it saved and spent
tokensaver keepalive on     # turn it on
tokensaver keepalive off    # never
```

## The ⚡ in your status line

The % is how much less your next message sends than it would without
TokenSaver.

| you see | it means |
|---|---|
| ⚡ 26% | Saving 26%, and break-time trimming is ready: a longer break will save more |
| ⚡ 26% in green | Saving 26%, and that's as good as it gets for now |
| ⚡ with no number | Working, no measurement yet for this session |
| ⚡ 0% | Nothing to trim yet (a new or short session), or TokenSaver is passing this session through untouched |
| ⚡down in red | TokenSaver isn't answering. New sessions go straight to Anthropic; restart this one if it stops responding |

A low number early on is normal: savings grow as the conversation gets longer
and after your first long break.

## Limits

- macOS is tested. Linux should work but hasn't been tried on a real machine
  yet.
- Needs Python 3.9+ and Claude Code.
- Claude Code's Remote Control feature isn't available while TokenSaver is on
  (Claude Code turns it off for custom setups like this). Run `tokensaver off`,
  start a new Claude session for Remote Control, and `tokensaver on` afterwards.
- The Claude desktop app hasn't been tested.
- TokenSaver keeps a local copy of your sessions in `~/.tokensaver`, the same
  kind of material Claude Code already keeps in `~/.claude`. Nothing leaves
  your computer except your normal Claude traffic and the free token counts.

## License

MIT
