"""Which apps are on this Mac, and the name `open` needs for one.

The client opens an app only by the exact name of its bundle (`open
"Google Chrome"` finds `Google Chrome.app`), in five folders. People, and so
the models that listen to them, say "Chrome", "VS Code", "Word", "Settings",
"Zoom": each of those came back `open_not_found`, and a model that is told
"not found" starts clicking around the Dock. The brain runs on the same Mac
as the app (clients connect over loopback only), so it can read the same
folders and translate:

    chrome         -> Google Chrome            (a word of the name)
    vs code        -> Visual Studio Code       (what people call it)
    word           -> Microsoft Word
    settings       -> System Settings          (System Preferences before macOS 13)
    saffari        -> Safari                   (speech recognition's spelling)
    photoshop      -> Adobe Photoshop 2026     (in a subfolder: `reachable` is False)

Only names are read: the entries of the application folders, never a file's
contents. Nothing is launched here; the result is the text of an `open`
line, which runs through the client and the safety gate like any other.

Off macOS, or when a folder cannot be read, there is simply nothing to
match and every name is passed on as it was written.
"""

from __future__ import annotations

import difflib
import os
import re
import sys
import time
from dataclasses import dataclass

# Where the client looks (OpenTarget.appDirectories): `open "Name"` works for these.
# In the order they are listed to a model: the user's own apps first.
CLIENT_DIRS = (
    "/Applications",
    "~/Applications",
    "/System/Applications",
    "/Applications/Utilities",
    "/System/Applications/Utilities",
)
# Where apps also live. The client cannot open these by name; knowing them lets
# the brain say "it is installed, but open cannot reach it" instead of "no such app".
OTHER_DIRS = ("/System/Library/CoreServices", "/System/Library/CoreServices/Applications")
# Names the client reads as a folder of the home directory before any app
# (OpenTarget.folders): for the app of that name, the bundle name is written out.
FOLDER_WORDS = frozenset(
    {
        "home",
        "home folder",
        "desktop",
        "documents",
        "downloads",
        "pictures",
        "music",
        "movies",
        "public",
        "applications",
    }
)
# What people call an app -> names it may be installed under, best first.
SPOKEN = {
    "chrome": ("Google Chrome",),
    "google": ("Google Chrome",),
    "vs code": ("Visual Studio Code", "Code", "VSCodium"),
    "vscode": ("Visual Studio Code", "Code", "VSCodium"),
    "visual studio": ("Visual Studio Code",),
    "code": ("Visual Studio Code", "Code"),
    "word": ("Microsoft Word",),
    "excel": ("Microsoft Excel",),
    "powerpoint": ("Microsoft PowerPoint",),
    "outlook": ("Microsoft Outlook",),
    "teams": ("Microsoft Teams",),
    "onenote": ("Microsoft OneNote",),
    "edge": ("Microsoft Edge",),
    "settings": ("System Settings", "System Preferences"),
    "system settings": ("System Settings", "System Preferences"),
    "system preferences": ("System Settings", "System Preferences"),
    "preferences": ("System Settings", "System Preferences"),
    "zoom": ("zoom.us",),
    "calc": ("Calculator",),
    "itunes": ("Music",),
    "apple music": ("Music",),
    "imessage": ("Messages",),
    "texts": ("Messages",),
    "email": ("Mail",),
    "apple mail": ("Mail",),
    "apple maps": ("Maps",),
    "apple tv": ("TV",),
    "tv": ("TV",),
    "app store": ("App Store",),
    "face time": ("FaceTime",),
    "quicktime": ("QuickTime Player",),
    "quick time": ("QuickTime Player",),
    "activity": ("Activity Monitor",),
    "task manager": ("Activity Monitor",),
    "keychain": ("Keychain Access", "Passwords"),
    "console": ("Console",),
    "iterm": ("iTerm",),
    "command line": ("Terminal",),
    "shell": ("Terminal",),
    "whats app": ("WhatsApp",),
    "chat gpt": ("ChatGPT",),
    "claude": ("Claude",),
    "photoshop": ("Adobe Photoshop",),
    "illustrator": ("Adobe Illustrator",),
    "premiere": ("Adobe Premiere Pro",),
    "lightroom": ("Adobe Lightroom", "Adobe Lightroom Classic"),
    "acrobat": ("Adobe Acrobat", "Adobe Acrobat Reader"),
    "final cut": ("Final Cut Pro",),
    "logic": ("Logic Pro",),
    "garage band": ("GarageBand",),
    "x code": ("Xcode",),
    "one password": ("1Password",),
    "1 password": ("1Password",),
    "docker": ("Docker",),
}
CACHE_S = 60.0
MAX_ENTRIES = 600  # per folder: a guard, not a limit anyone meets
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class App:
    name: str  # the bundle's name without ".app": what `open` takes
    reachable: bool  # in a folder the client looks in

    @property
    def open_name(self) -> str:
        """The text for `open "..."`: with `.app` when the bare name means a folder to the client."""
        return self.name + ".app" if self.name.lower() in FOLDER_WORDS else self.name


_cache: tuple[float, tuple[str, ...], list[App]] | None = None


def _bundles(path: str) -> list[str]:
    try:
        names = sorted(os.listdir(path))[:MAX_ENTRIES]
    except OSError:
        return []
    return [n[:-4] for n in names if n.lower().endswith(".app") and not n.startswith(".") and len(n) > 4]


def _subfolders(path: str) -> list[str]:
    """Plain folders directly in `path` ("Adobe Photoshop 2026", "Setapp"): apps one level down."""
    try:
        names = sorted(os.listdir(path))[:MAX_ENTRIES]
    except OSError:
        return []
    out = []
    for n in names:
        if n.startswith(".") or n.lower().endswith(".app") or n == "Utilities":
            continue
        full = os.path.join(path, n)
        if os.path.isdir(full) and not os.path.islink(full):
            out.append(full)
    return out[:80]


def installed(*, home: str | None = None, root: str = "", now: float | None = None) -> list[App]:
    """The apps on this Mac, the ones `open` reaches first. [] off macOS.

    `root` is put in front of every folder (tests build a small tree there);
    with a root, the platform is not asked and nothing is cached.
    """
    global _cache
    if not root and sys.platform != "darwin":
        return []
    home = home if home is not None else os.path.expanduser("~")
    t = time.monotonic() if now is None else now
    key = (home, root)
    if not root and _cache is not None and _cache[1] == key and t - _cache[0] < CACHE_S:
        return _cache[2]
    place = lambda d: root + (home + d[1:] if d.startswith("~") else d)  # noqa: E731
    seen: dict[str, App] = {}
    for d in CLIENT_DIRS:
        for name in _bundles(place(d)):
            seen.setdefault(name.lower(), App(name, True))
    for d in (place("/Applications"), place("~/Applications")):
        for sub in _subfolders(d):
            for name in _bundles(sub):
                seen.setdefault(name.lower(), App(name, False))
    for d in OTHER_DIRS:
        for name in _bundles(place(d)):
            seen.setdefault(name.lower(), App(name, False))
    out = sorted(seen.values(), key=lambda a: not a.reachable)  # stable: folder order, then name, kept
    if not root:
        _cache = (t, key, out)
    return out


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _clean(spoken: str) -> str:
    s = " ".join(spoken.replace("’", "'").split()).strip(" .!?\"'")
    s = re.sub(r"^(?:the|my)\s+", "", s, flags=re.I)
    s = re.sub(r"\s+(?:app|application|program)$", "", s, flags=re.I)
    return s.removesuffix(".app").strip()


def find(spoken: str, apps: list[App]) -> App | None:
    """The installed app `spoken` means, or None when none or more than one fits.

    In order: the name itself; what people call it (SPOKEN); a name it is the
    start of, or whose words it is ("chrome" in "Google Chrome", "photoshop"
    in "Adobe Photoshop 2026"); the same without spaces ("whats app",
    "text edit"); and a near spelling ("saffari"), for names of five letters
    or more. An app `open` reaches wins over one it does not; among several
    that fit equally, the shortest name, and None when that is a tie.
    """
    want = _clean(spoken)
    if not want or not apps:
        return None
    low = want.lower()
    by_name = {a.name.lower(): a for a in apps}
    if low in by_name:
        return by_name[low]
    for known in SPOKEN.get(low, ()):
        k = known.lower()
        if k in by_name:
            return by_name[k]
        starts = [a for a in apps if a.name.lower().startswith(k + " ")]
        if starts:
            return _pick(starts)
    squashed = "".join(_words(low))
    if squashed:
        same = [a for a in apps if "".join(_words(a.name)) == squashed]
        if same:
            return _pick(same)
    ws = _words(low)
    if ws:
        whole = [a for a in apps if set(ws) <= set(_words(a.name))]
        if whole:
            return _pick(whole)
        if len(squashed) >= 4:
            prefixed = [a for a in apps if "".join(_words(a.name)).startswith(squashed)]
            if prefixed:
                return _pick(prefixed)
    if len(squashed) >= 4:
        # A name speech recognition wrote as the word it sounds like ("Cloud"
        # for Claude: it then matched iCloud+, which `open` cannot reach, and
        # the Spotlight detour typed "iCloud+" into a chat and sent it). An
        # app that sounds the same, starts the same and can be opened wins
        # over a near spelling.
        from .audio.names import sound

        key = sound(squashed)
        alike = [
            a
            for a in apps
            if a.reachable
            and len(_words(a.name)) == 1
            and sound(a.name) == key
            and a.name[:1].lower() == squashed[:1]
            and abs(len("".join(_words(a.name))) - len(squashed)) <= 2
        ]
        if len(alike) == 1:
            return alike[0]
    if len(squashed) >= 5:
        keys = {"".join(_words(a.name)): a for a in reversed(apps)}
        near = difflib.get_close_matches(squashed, list(keys), n=2, cutoff=0.82)
        if len(near) == 1 or (len(near) == 2 and _ratio(squashed, near[0]) - _ratio(squashed, near[1]) > 0.06):
            return keys[near[0]]
    return None


def named(text: str, apps: list[App]) -> App | None:
    """The installed app `text` is the name of, strictly: its own name or what
    people call it, with words such as "the", "app", "icon" or "window" around
    it. No near spellings and no part-names: this decides that a thing to
    click is an app and not a control, so it must not guess."""
    want = re.sub(r"\s+(?:app|application|program|icon|window|button)$", "", _clean(text), flags=re.I).strip().lower()
    if not want or not apps:
        return None
    by_name = {a.name.lower(): a for a in apps}
    squashed = {"".join(_words(a.name)): a for a in reversed(apps)}
    if want in by_name:
        return by_name[want]
    for known in SPOKEN.get(want, ()):
        if known.lower() in by_name:
            return by_name[known.lower()]
    return squashed.get("".join(_words(want)))


def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def _pick(found: list[App]) -> App | None:
    best = sorted(found, key=lambda a: (not a.reachable, len(a.name), a.name.lower()))
    if len(best) > 1 and best[0].reachable == best[1].reachable and len(best[0].name) == len(best[1].name):
        return None  # two that fit equally: not this function's call
    return best[0]


def similar(spoken: str, apps: list[App], n: int = 6) -> list[str]:
    """Names to offer when nothing matched: installed apps that look like `spoken`."""
    squashed = "".join(_words(_clean(spoken)))
    if not squashed:
        return []
    keys = {"".join(_words(a.name)): a.name for a in reversed(apps)}
    near = difflib.get_close_matches(squashed, list(keys), n=n, cutoff=0.62)
    first = squashed[:3]
    more = [k for k in keys if first and first in k and k not in near]
    return [keys[k] for k in (near + more)[:n]]


def listing(apps: list[App], limit: int = 90, chars: int = 1600) -> str:
    """The apps `open` reaches, as one line for a prompt: the user's own first
    (/Applications), then the system's, cut at `limit` names or `chars`."""
    names = [a.name for a in apps if a.reachable][:limit]
    out, size = [], 0
    for name in names:
        size += len(name) + 2
        if size > chars:
            break
        out.append(name)
    return ", ".join(out)


SPOTLIGHT = 'press cmd+space, wait 500, type "{name}", wait 800, press enter'


def open_name(spoken: str, apps: list[App]) -> tuple[str | None, str | None]:
    """What to write after `open` for the app or folder `spoken` names.

    (text, None): write `open "<text>"`. (None, why): there is nothing `open`
    can open under that name; `why` is for the model, and says what is
    installed that looks like it and how to reach an app `open` cannot.
    With no list of apps (not a Mac, folders unreadable) `spoken` passes as it is.
    """
    name = spoken.strip()
    if not apps or not name or name.startswith(("/", "~")):
        return name, None
    low = _clean(name).lower()
    app = find(name, apps)
    if app is None:
        if low in FOLDER_WORDS:
            return name, None  # a folder of the home directory: the client's own table
        near = similar(name, apps)
        why = f"there is no app called {_clean(name)!r} on this Mac"
        if near:
            why += ". Installed with a name like it: " + ", ".join(near)
        return None, (
            why
            + ". If it is an app kept somewhere unusual, Spotlight opens it in Drive mode: "
            + SPOTLIGHT.format(name=_clean(name))
        )
    if app.reachable:
        return app.open_name, None
    if app.name.lower() == "finder":
        return "~", None  # the Finder is no app `open` reaches: its window on the home folder is
    return None, (
        f"{app.name} is installed, but not in a folder open looks in. In Drive mode use Spotlight: "
        + SPOTLIGHT.format(name=app.name)
    )
