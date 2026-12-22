"""What Live learns about each app without being told, on this computer only.

Three things, all so that nobody has to write a rule per app:

1. **The app's own menus** (`Menus`). Every Mac app lists what it can do, and
   the keys for it, in its menu bar. The client reads it (`ax.query` with
   `menus`), it is kept per app, and the model is told the commands of the
   app in front. A request that is a menu command by name ("zoom in", "new
   private window") runs as its shortcut with no model call.

2. **A notebook** (`Notebook`, data_dir/learned/notebook.json). After each
   request the model handled: what worked, and what did not before it. The
   notes for the app in front that fit the request ride with it. What the
   user says to remember goes to the per-app notes that already exist
   (app_notes.py), in their words.

3. **Examples** (`Examples`, data_dir/learned/examples.jsonl): one line per
   finished request (what was said, the app, the lines that ran, how it
   ended), the raw material for the evaluation set and for fine-tuning
   (training/). The same words and lines brain.log already holds with
   live_debug on.

Nothing here leaves the computer, nothing here changes a safety rule (the
gate reads none of it), and `live_learn = false` turns all of it off.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

DIR_NAME = "learned"
ROOT_OVERRIDE: Path | None = None  # tests: never the real data folder

MENU_TTL_S = 600.0
MENU_MAX = 400
MENU_TOLD = 70  # commands named to the model for one app
NOTES_PER_APP = 60
NOTES_TOLD = 5
NOTE_CHARS = 260
EXAMPLES_MAX_BYTES = 20_000_000

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an the to of in on at for and or my me this that it is please can you could would i".split())
_TYPED = re.compile(r'^(type\s+)"(?:[^"\\]|\\.)*"', re.I)
# The next thing the user says, when it means the last request went wrong.
CORRECTION = re.compile(
    r"^(?:no+\b|nope\b|not that\b|not this\b|wrong\b|that'?s (?:not|wrong)|that is (?:not|wrong)|i (?:said|meant)\b"
    r"|undo\b|go back\b|that didn'?t work|it didn'?t work|didn'?t work|stop doing)",
    re.I,
)


def root(data_dir: str | Path) -> Path:
    return ROOT_OVERRIDE if ROOT_OVERRIDE is not None else Path(data_dir).expanduser() / DIR_NAME


def _words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


def _key(app: str | None) -> str:
    return " ".join(str(app or "").lower().split())[:80]


def _private(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def masked(lines: list[str]) -> list[str]:
    """Lines as the notebook keeps them: what was typed is the user's own text
    and says nothing about how the app works, so it is left out."""
    return [_TYPED.sub(r'\1"…"', l.strip()) for l in lines]


# ------------------------------------------------------------------ menus
@dataclass
class Command:
    path: str  # "File > New Tab"
    keys: str = ""  # "cmd+t", or "" when the item has no shortcut

    @property
    def title(self) -> str:
        return self.path.rsplit(" > ", 1)[-1].rstrip("….").strip()


def _norm(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


class Menus:
    """The menu bar commands of each app seen, kept in memory for a while."""

    def __init__(self, path: Path | None = None):
        self._apps: dict[str, tuple[float, list[Command]]] = {}
        # Also written down (menus.json), newest reading per app: what
        # training/check_catalog.py compares the generated data with.
        self.path = path

    def learn(self, app: str | None, raw, now: float | None = None) -> None:
        if not app or not isinstance(raw, list):
            return
        out: list[Command] = []
        for item in raw[:MENU_MAX]:
            if not isinstance(item, dict):
                continue
            path = " ".join(str(item.get("path") or "").split())[:120]
            keys = str(item.get("keys") or "").strip().lower()
            if not path or " > " not in path:
                continue
            if keys and not re.fullmatch(r"(?:(?:cmd|shift|option|control)\+)*[a-z0-9=,.\[\]/;'\\-]+", keys):
                keys = ""
            out.append(Command(path, keys))
        if out:
            self._apps[_key(app)] = (time.monotonic() if now is None else now, out)
            self._write(app, out)

    def _write(self, app: str, cmds: list[Command]) -> None:
        if self.path is None:
            return
        try:
            try:
                data = json.loads(self.path.read_text("utf-8"))
            except (OSError, ValueError):
                data = {}
            if not isinstance(data, dict):
                data = {}
            data[" ".join(app.split())[:80]] = [{"path": c.path, "keys": c.keys} for c in cmds]
            _private(self.path.parent)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".menus-", suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except OSError:
            pass

    def known(self, app: str | None, now: float | None = None) -> bool:
        got = self._apps.get(_key(app))
        return got is not None and (time.monotonic() if now is None else now) - got[0] < MENU_TTL_S

    def commands(self, app: str | None) -> list[Command]:
        got = self._apps.get(_key(app))
        return list(got[1]) if got else []

    def find(self, app: str | None, said: str) -> Command | None:
        """The one command of `app` whose name is exactly what was said."""
        want = _norm(said)
        if len(want) < 4:
            return None
        hits = [c for c in self.commands(app) if _norm(c.title) == want]
        # The same name in two menus with different keys: not ours to pick.
        keys = {c.keys for c in hits}
        return hits[0] if hits and len(keys) == 1 else None

    def told(self, app: str | None, request: str = "") -> str:
        """The commands of `app` for the model: those with keys first, and
        those that share a word with the request before the rest."""
        cmds = self.commands(app)
        if not cmds:
            return ""
        want = set(_words(request))

        def rank(c: Command) -> tuple:
            return (not (want & set(_words(c.path))), not c.keys)

        picked = sorted(cmds, key=rank)[:MENU_TOLD]
        shown = [f"{c.path} ({c.keys})" if c.keys else c.path for c in picked]
        return (
            f"{app}'s own menu commands (press the keys in brackets; one without keys: click the menu's "
            f"name in the menu bar, then the item): " + "; ".join(shown)
        )


# ------------------------------------------------------------------ what happened
@dataclass
class Attempt:
    lines: list[str]
    ok: bool
    error: str = ""
    quick: bool = False


@dataclass
class Outcome:
    """One finished request, as the backend saw it."""

    request: str
    app: str = ""
    attempts: list[Attempt] = field(default_factory=list)
    ended: str = "done"  # done | stuck | failed | corrected | stopped
    model_calls: int = 0
    seconds: float = 0.0

    @property
    def good(self) -> bool:
        return self.ended == "done" and bool(self.attempts) and self.attempts[-1].ok

    def worked(self) -> list[str]:
        return [l for a in self.attempts if a.ok for l in a.lines]

    def failed(self) -> list[Attempt]:
        return [a for a in self.attempts if not a.ok]


# ------------------------------------------------------------------ the notebook
class Notebook:
    """Per app: what worked for a request, and what did not. Plain JSON,
    owner-only, rewritten whole (it is small)."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.path = folder / "notebook.json"
        self._data: dict[str, list[dict]] | None = None

    def _load(self) -> dict[str, list[dict]]:
        if self._data is None:
            try:
                raw = json.loads(self.path.read_text("utf-8"))
            except (OSError, ValueError):
                raw = {}
            self._data = {
                str(k): [n for n in v if isinstance(n, dict) and isinstance(n.get("text"), str)]
                for k, v in (raw.items() if isinstance(raw, dict) else [])
                if isinstance(v, list)
            }
        return self._data

    def _save(self) -> None:
        _private(self.folder)
        fd, tmp = tempfile.mkstemp(dir=self.folder, prefix=".notebook-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._data or {}, f, ensure_ascii=False, indent=1)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except OSError:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def notes(self, app: str | None) -> list[dict]:
        return list(self._load().get(_key(app), []))

    def record(self, out: Outcome, now: float | None = None) -> dict | None:
        """The note this outcome is worth, saved; None when it teaches nothing
        (a request that needed no model, or nothing ran)."""
        if not out.app or not out.request.strip():
            return None
        tried = [a for a in out.attempts if not a.quick]
        if not tried:
            return None
        ask = " ".join(out.request.split())[:120]
        bad = [a for a in tried if not a.ok]
        if out.good:
            did = "; ".join(masked(out.worked()))[:160]
            if bad:
                no = "; ".join(masked(bad[0].lines))[:110]
                text, kind = f"For {ask!r}: {did} worked. {no} did not ({bad[0].error[:60]}).", "fix"
            else:
                text, kind = f"For {ask!r}: {did} worked.", "way"
        elif out.ended in ("stuck", "failed", "corrected"):
            last = tried[-1]
            why = {"corrected": "the user said it was wrong", "stuck": "it went in circles"}.get(
                out.ended, last.error[:60] or "it failed"
            )
            text, kind = f"For {ask!r}: {'; '.join(masked(last.lines))[:160]} did not do it ({why}).", "miss"
        else:
            return None
        text = text[:NOTE_CHARS]
        data = self._load()
        notes = data.setdefault(_key(out.app), [])
        stamp = time.time() if now is None else now
        for n in notes:
            if n["text"] == text:
                n["n"], n["t"] = int(n.get("n", 1)) + 1, stamp
                break
        else:
            notes.append({"text": text, "kind": kind, "ask": ask, "n": 1, "t": stamp})
            if kind in ("way", "fix"):
                # It works now: an older note that the same request failed is out of date.
                notes[:] = [n for n in notes if not (n.get("kind") == "miss" and n.get("ask") == ask)]
        # Keep the newest, and fixes and misses before plain ways.
        notes.sort(key=lambda n: (n.get("kind") == "way", -float(n.get("t", 0))))
        del notes[NOTES_PER_APP:]
        self._save()
        return notes[0] if notes and notes[0]["text"] == text else next(n for n in notes if n["text"] == text)

    def told(self, app: str | None, request: str) -> list[str]:
        """The notes for `app` that fit `request`: at least half the
        request's words, the closest first."""
        want = set(_words(request))
        if not want:
            return []
        scored = []
        for n in self.notes(app):
            have = set(_words(n.get("ask", "")))
            share = len(want & have) / len(want | have) if have else 0.0
            if share >= 0.34:
                scored.append((share, float(n.get("t", 0)), n["text"]))
        scored.sort(reverse=True)
        return [t for _, _, t in scored[:NOTES_TOLD]]

    def forget(self, app: str | None = None) -> int:
        data = self._load()
        if app is None:
            n = sum(len(v) for v in data.values())
            data.clear()
        else:
            n = len(data.pop(_key(app), []))
        self._save()
        return n


# ------------------------------------------------------------------ examples
class Examples:
    """One JSON line per finished request: the evaluation and training data."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.path = folder / "examples.jsonl"

    def add(self, out: Outcome, *, context: str = "", platform: str = "", now: float | None = None) -> None:
        if not out.request.strip() or not out.attempts:
            return
        row = {
            "t": round(time.time() if now is None else now, 1),
            "request": out.request[:600],
            "app": out.app,
            "platform": platform,
            "context": context[:1500],
            "attempts": [
                {"lines": a.lines[:12], "ok": a.ok, "error": a.error[:160], "quick": a.quick} for a in out.attempts[:10]
            ],
            "ended": out.ended,
            "model_calls": out.model_calls,
            "seconds": round(out.seconds, 2),
        }
        try:
            _private(self.folder)
            if self.path.exists() and self.path.stat().st_size > EXAMPLES_MAX_BYTES:
                os.replace(self.path, self.folder / "examples.1.jsonl")
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass


class Learner:
    """Everything above for one Live session."""

    def __init__(self, data_dir: str | Path, *, on: bool = True):
        self.on = on
        folder = root(data_dir)
        self.menus = Menus(folder / "menus.json" if on else None)
        self.notebook = Notebook(folder)
        self.examples = Examples(folder)
        self.told_menus: set[str] = set()  # apps whose commands this conversation already has

    def brief(self, app: str | None, request: str) -> str:
        """What rides with a request to the model: the app's commands (once
        per app and conversation, in full; later only when asked about) and
        the notes that fit."""
        if not self.on or not app:
            return ""
        parts = []
        key = _key(app)
        if key not in self.told_menus and (menu := self.menus.told(app, request)):
            self.told_menus.add(key)
            parts.append(menu)
        if notes := self.notebook.told(app, request):
            parts.append("Learned here before, in this app: " + " | ".join(notes))
        return "\n".join(parts)

    def finished(self, out: Outcome, *, context: str = "", platform: str = "") -> None:
        if not self.on:
            return
        self.notebook.record(out)
        self.examples.add(out, context=context, platform=platform)
