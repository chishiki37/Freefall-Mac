"""Screens that label themselves: training data for the click model, from this Mac.

A click model trained on Windows screenshots has never seen a Mac toolbar.
macOS, though, already knows where everything is: accessibility reports each
control's name and its rectangle. A screenshot together with that list is a
labelled example for every named control on it ("Send" -> this rectangle),
with nobody labelling anything and no other model involved.

With `live_collect = true`, while Live is on, a sample is saved every few
seconds when the screen has changed: the frame Live already has (JPEG) and
the controls the client reported for it, under data_dir/learned/screens/.

What is deliberately not kept:

- what is *in* a control: the text typed into a field is never stored, only
  the control's name, kind and place;
- a screen with a password field on it, a frame the client is holding back
  (it hides secure fields), and any app in `live_collect_skip`;
- more than `MAX_BYTES` on disk: the oldest samples go first.

Screenshots show whatever was on screen. They stay in that folder on this
computer; nothing here sends them anywhere. Off by default.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

DIR_NAME = "screens"
MAX_BYTES = 2_000_000_000
MIN_NAMED = 3  # a screen with fewer named controls teaches too little to be worth its space
# Apps whose windows are never saved, whatever the config says.
ALWAYS_SKIP = frozenset({"1password", "keychain access", "passwords", "bitwarden", "lastpass", "dashlane", "keepassxc"})
# Controls worth a label: things a person clicks or types into.
ROLES = frozenset(
    {
        "AXButton", "AXLink", "AXTextField", "AXTextArea", "AXSearchField", "AXComboBox", "AXCheckBox", "AXRadioButton",
        "AXPopUpButton", "AXMenuButton", "AXMenuItem", "AXMenuBarItem", "AXTab", "AXTabButton", "AXRow", "AXCell",
        "AXImage", "AXSlider", "AXDisclosureTriangle", "AXToolbarButton", "AXSegment", "AXStaticText",
    }
)  # fmt: skip
_SECRET = ("securetext", "password", "passcode")


def name_of(e: dict) -> str:
    """What a control is called: its title, else its label, else its
    placeholder. Never its value (what the user put in it)."""
    for key in ("title", "label", "placeholder"):
        v = e.get(key)
        if isinstance(v, str) and v.strip():
            return " ".join(v.split())[:80]
    return ""


def has_secret(elements: list[dict]) -> bool:
    for e in elements:
        role = str(e.get("role") or "").lower()
        if any(s in role for s in _SECRET):
            return True
        if "field" in role and any(s in name_of(e).lower() for s in ("password", "passcode", "one-time code", "cvv")):
            return True
    return False


def controls(elements: list[dict], width: int, height: int) -> list[dict]:
    """The named controls that are wholly on the frame, as stored."""
    out = []
    for e in elements:
        try:
            x, y, w, h = int(e["x"]), int(e["y"]), int(e["w"]), int(e["h"])
        except (KeyError, TypeError, ValueError):
            continue
        name = name_of(e)
        role = str(e.get("role") or "")
        if not name or role not in ROLES or w < 8 or h < 8 or w * h > width * height * 0.5:
            continue
        if x < 0 or y < 0 or x + w > width or y + h > height:
            continue
        out.append({"role": role, "name": name, "box": [x, y, w, h]})
    return out


class Collector:
    def __init__(self, folder: Path, *, skip: list[str] | tuple[str, ...] = (), max_bytes: int = MAX_BYTES):
        self.folder = folder
        self.skip = ALWAYS_SKIP | {" ".join(str(s).lower().split()) for s in skip if isinstance(s, str)}
        self.max_bytes = max_bytes
        self.saved = 0
        self.skipped: dict[str, int] = {}
        self._seen: set[str] = set()

    def _no(self, why: str) -> None:
        self.skipped[why] = self.skipped.get(why, 0) + 1

    def sample(
        self, app: str | None, frame, elements: list[dict] | None, ax_frame=None, now: float | None = None
    ) -> Path | None:
        """Save one labelled screen; None when it is skipped (why is counted in `skipped`)."""
        if frame is None or not elements:
            return self._no("no frame or no controls")
        if " ".join(str(app or "").lower().split()) in self.skip:
            return self._no("app is on the skip list")
        if (
            isinstance(ax_frame, (list, tuple))
            and len(ax_frame) == 2
            and [int(ax_frame[0]), int(ax_frame[1])] != [frame.width, frame.height]
        ):
            return self._no("controls measured for another frame size")
        if has_secret(elements):
            return self._no("a password field is on screen")
        kept = controls(elements, frame.width, frame.height)
        if len(kept) < MIN_NAMED:
            return self._no("too few named controls")
        sig = hashlib.sha256(
            json.dumps(
                [app, sorted((c["role"], c["name"], c["box"][0] // 16, c["box"][1] // 16) for c in kept)]
            ).encode()
        ).hexdigest()[:20]
        if sig in self._seen:
            return self._no("the same screen as before")
        self._seen.add(sig)
        stamp = time.time() if now is None else now
        stem = time.strftime("%Y%m%d-%H%M%S", time.localtime(stamp)) + "-" + sig[:8]
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            os.chmod(self.folder, 0o700)
            image = self.folder / f"{stem}.jpg"
            fd = os.open(image, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(frame.jpeg)
            meta = {
                "t": round(stamp, 1),
                "app": app or "",
                "image": image.name,
                "width": frame.width,
                "height": frame.height,
                "controls": kept,
            }
            fd = os.open(self.folder / f"{stem}.json", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False)
        except OSError:
            return self._no("could not write")
        self.saved += 1
        if self.saved % 25 == 1:
            self._trim()
        return image

    def _trim(self) -> None:
        try:
            files = sorted(self.folder.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
            total = sum(p.stat().st_size for p in files)
            while files and total > self.max_bytes:
                old = files.pop(0)
                total -= old.stat().st_size
                old.unlink(missing_ok=True)
                old.with_suffix(".json").unlink(missing_ok=True)
        except OSError:
            pass
