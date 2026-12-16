"""Reading and writing Claude Code's settings files without disturbing anything else.

Every place TokenSaver edits a user's file goes through `write_text`:
* a symlinked file (dotfiles repos) is written through to its target, so the
  link stays a link;
* the file keeps its permissions;
* the write is atomic (temp file in the target's own folder, then rename) and
  a JSON file is parsed before it replaces the original, so a failed or
  interrupted write never leaves a broken settings file;
* a timestamped backup sits next to the target when asked.
JSON is written with non-ASCII characters as they are (not as \\u escapes), so
a diff shows only what we changed in structure.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
SETTINGS = CONFIG_DIR / "settings.json"


def managed_paths() -> list[Path]:
    """Enterprise managed settings: they win over the user's settings."""
    if sys.platform == "darwin":
        return [Path("/Library/Application Support/ClaudeCode/managed-settings.json")]
    return [Path("/etc/claude-code/managed-settings.json")]


def read_json(path: Path) -> dict | None:
    """The file as a dict ({} if missing); None if it will not parse or is not
    an object (then nothing may touch it)."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def env_of(path: Path) -> dict:
    data = read_json(path) or {}
    env = data.get("env")
    return env if isinstance(env, dict) else {}


# Claude Code compacts this far below its auto-compact window (docs, model-config: a 400K
# window compacts at about 367K, the full 1M at about 967K).
COMPACT_BELOW_WINDOW = 33_000


def parse_window(value) -> int | None:
    """`400000`, `"400k"`, `"1M"` -> tokens; None for anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value) if value > 0 else None
    if not isinstance(value, str):
        return None
    s = value.strip().lower().replace("_", "").replace(",", "")
    mult = 1_000_000 if s.endswith("m") else 1_000 if s.endswith("k") else 1
    try:
        n = float(s[:-1] if mult > 1 else s) * mult
    except ValueError:
        return None
    return int(n) if n > 0 else None


_DATED = re.compile(r"-\d{8}$")
_VERSION = re.compile(r"claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d+))?")


def canonical_model(model: str | None) -> str | None:
    """The name Claude Code keys `modelSettings` by: `claude-opus-5-5` for
    `claude-opus-5-5-20261007`, `claude-opus-5-5[1m]` or a provider id containing it. An alias
    (`opus`) is None: which model it means is Claude Code's choice and changes over time."""
    m = _VERSION.search((model or "").lower().replace("[1m]", ""))
    if not m:
        return None
    return f"claude-{m.group(1)}-{m.group(2)}" + (f"-{m.group(3)}" if m.group(3) else "")


def has_1m(model: str | None) -> bool:
    """A model Claude Code runs with the 1M window by default (docs, model-config: the Fable
    models, Sonnet 5 and later, Haiku 5.5, Opus 4.7 and later). Mythos is treated like Fable."""
    m = _VERSION.search((model or "").lower())
    if not m:
        return False
    fam, major, minor = m.group(1), int(m.group(2)), int(m.group(3) or 0)
    if fam in ("fable", "mythos"):
        return True
    if fam == "sonnet":
        return major >= 5
    if fam == "haiku":
        return (major, minor) >= (5, 5)
    return (major, minor) >= (4, 7)


def settings_files(cwd: str | Path | None = None) -> list[Path]:
    """Claude Code's settings files, lowest precedence first: user, project shared, project
    local, managed (docs, settings precedence; command-line flags sit between local and managed
    and are not visible here)."""
    files = [SETTINGS, CONFIG_DIR / "settings.local.json"]
    if cwd:
        files += [Path(cwd) / ".claude" / "settings.json", Path(cwd) / ".claude" / "settings.local.json"]
    return files + managed_paths()


def _scope(path: Path) -> str:
    """Which settings file, without its path (benchmark files are shared; no home folders)."""
    if path in managed_paths():
        return "managed settings"
    local = path.name == "settings.local.json"
    if path == SETTINGS or path.parent in (CONFIG_DIR, SETTINGS.parent):
        return "user settings" + (" (local)" if local else "")
    return "project settings" + (" (local)" if local else "")


def _window_value(raw) -> tuple[bool, int | None]:
    """(is set, tokens). "auto" is set and means Claude Code's own window (None)."""
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        return True, None
    n = parse_window(raw)
    return (n is not None), n


def auto_compact_window(model: str | None = None, cwd: str | Path | None = None) -> tuple[int | None, str]:
    """Claude Code's auto-compact window for `model` (tokens, None for its own 'auto') and where
    it came from, following the docs (settings-reference `modelSettings` and
    `autoCompactWindow`; model-config "Set the auto-compact window"):
    1. `CLAUDE_CODE_AUTO_COMPACT_WINDOW` (this process's environment, else the highest settings
       file's `env` block that sets it) beats every setting;
    2. otherwise the highest-precedence file that sets the model's own entry
       (`modelSettings[<canonical name>].autoCompactWindow`, which `/autocompact` writes) or the
       top-level `autoCompactWindow` decides, and within that file the model's entry wins.
    Not visible here: the `--autocompact` flag and the environment of the shell Claude Code was
    started from (unless it is this one)."""
    key = canonical_model(model)
    files = [(p, read_json(p) or {}) for p in settings_files(cwd)]
    env = os.environ.get("CLAUDE_CODE_AUTO_COMPACT_WINDOW")
    src = "CLAUDE_CODE_AUTO_COMPACT_WINDOW"
    if env is None:
        for path, data in reversed(files):
            e = data.get("env") if isinstance(data.get("env"), dict) else {}
            if "CLAUDE_CODE_AUTO_COMPACT_WINDOW" in e:
                env, src = e["CLAUDE_CODE_AUTO_COMPACT_WINDOW"], f"CLAUDE_CODE_AUTO_COMPACT_WINDOW in {_scope(path)}"
                break
    if env is not None:
        is_set, n = _window_value(env)
        if is_set:
            return n, src
    for path, data in reversed(files):
        per = data.get("modelSettings") if isinstance(data.get("modelSettings"), dict) else {}
        own = per.get(key) if key and isinstance(per.get(key), dict) else {}
        for raw, where in ((own.get("autoCompactWindow"), f"modelSettings {key} in {_scope(path)}"),
                           (data.get("autoCompactWindow"), f"autoCompactWindow in {_scope(path)}")):
            is_set, n = _window_value(raw)
            if is_set:
                return n, where if n else f"'auto' ({where})"
    return None, "auto"


def compacts_at(model: str | None = None, cwd: str | Path | None = None,
                auto: int = 367_000) -> tuple[int | None, str]:
    """The context size Claude Code compacts `model` at: the window less COMPACT_BELOW_WINDOW, or
    `auto` (2.1.334's 'auto' on 1M models) when nothing is set. None for a model without a 1M
    window: the 400K change does not apply to it."""
    if not has_1m(model):
        return None, "not a 1M-context model"
    window, source = auto_compact_window(model, cwd)
    if window is None:
        return auto, "Claude Code's auto setting" if source == "auto" else source
    return max(window - COMPACT_BELOW_WINDOW, 1), f"your setting {window:,} ({source})"


def _original_copy(target: Path) -> Path:
    from . import vault
    key = hashlib.sha256(str(target).encode()).hexdigest()[:12]
    return vault.VAULT_DIR / "originals" / f"{target.name}.{key}"


def keep_original(path: Path) -> None:
    """The file's bytes before TokenSaver first changed it (once; never
    overwritten), so uninstall can put back exactly what was there."""
    target = Path(os.path.realpath(path))
    copy = _original_copy(target)
    if copy.exists():
        return
    copy.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    copy.write_bytes(target.read_bytes() if target.exists() else b"")
    (copy.parent / (copy.name + ".path")).write_text(str(target))


def restore_original(path: Path, equal) -> str | None:
    """Put back the original bytes if `equal(original_text, current_text)` says
    nothing but our own entries changed since. Returns what it did."""
    target = Path(os.path.realpath(path))
    copy = _original_copy(target)
    if not copy.exists():
        return None
    original = copy.read_bytes()
    current = target.read_bytes() if target.exists() else b""
    if original == current:
        return None
    try:
        same = equal(original.decode("utf-8"), current.decode("utf-8"))
    except Exception:
        same = False
    if not same:
        return None                      # the user changed something since: keep their version
    if not original and target.exists():
        target.unlink()                  # we created it; it held only our entries
        return f"removed {path} (TokenSaver created it)"
    write_text(target, original.decode("utf-8"), backup=False, is_json=False)
    return f"put {path} back exactly as it was before TokenSaver"


def write_text(path: Path, text: str, backup: bool = True, is_json: bool | None = None) -> None:
    target = Path(os.path.realpath(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    if is_json is None:
        is_json = target.suffix == ".json"
    if is_json:
        json.loads(text)                 # refuse to write something unparseable
    if backup:                           # a TokenSaver change (not a restore): remember the original
        try:
            keep_original(target)
        except OSError:
            pass
    if backup and target.exists():
        shutil.copy2(target, target.with_name(target.name + f".bak.tokensaver.{time.strftime('%Y%m%d-%H%M%S')}"))
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tokensaver.tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if target.exists():
            shutil.copymode(target, tmp)
        else:
            os.chmod(tmp, 0o600)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path: Path, data: dict, backup: bool = True) -> None:
    write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n", backup=backup, is_json=True)
