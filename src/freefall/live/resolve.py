"""Resolve a spoken target ("the search field", "the second result") to a point.

Order, cheapest first:
1. the accessibility tree from the client (zero model cost, a few ms);
2. a grounding model on the newest frame (configurable: Gemini computer use,
   any vision model through a provider spec, or a local MLX/LM Studio server
   through `openai-compatible:` / `lmstudio:`).

The live model never sends raw coordinates it is unsure of: it names the
target and this module finds it.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from ..capture.ring import FrameRing
from ..commands import POINTER, Command, parse_line
from ..elements import ElementStore, ElementTable
from ..providers.base import Message
from ..types import Frame

TEXT_ROLES = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"}
BUTTON_ROLES = {
    "AXButton",
    "AXMenuButton",
    "AXPopUpButton",
    "AXLink",
    "AXCheckBox",
    "AXRadioButton",
    "AXTab",
    "AXMenuItem",
}
ROLE_WORDS: dict[str, set[str]] = {
    "field": TEXT_ROLES,
    "box": TEXT_ROLES,
    "input": TEXT_ROLES,
    "composer": TEXT_ROLES,
    "prompt": TEXT_ROLES,
    "textbox": TEXT_ROLES,
    "searchbox": TEXT_ROLES,
    "bar": TEXT_ROLES,
    "button": BUTTON_ROLES,
    "link": {"AXLink"},
    "checkbox": {"AXCheckBox"},
    "tab": {"AXTab", "AXRadioButton"},
    "menu": {"AXMenuItem", "AXMenuButton", "AXPopUpButton", "AXMenuBarItem"},
}
ORDINALS = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "sixth": 6,
    "6th": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "last": -1,
}
STOP = {
    "the",
    "a",
    "an",
    "on",
    "in",
    "of",
    "to",
    "at",
    "for",
    "please",
    "that",
    "this",
    "it",
    "one",
    "item",
    "element",
    "named",
    "called",
    "labeled",
    "with",
    "list",
    "page",
    "screen",
    "window",
    "click",
    "open",
    "press",
    "tap",
}
INTERACTIVE = (
    TEXT_ROLES | BUTTON_ROLES | {"AXCell", "AXRow", "AXMenuBarItem", "AXDisclosureTriangle", "AXImage", "AXStaticText"}
)


def words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


@dataclass
class Found:
    x: int
    y: int
    label: str
    via: str  # "ax" | "grounder:<name>"
    ms: float
    score: float = 1.0
    role: str = ""
    # The accessibility element this point is the centre of (via "ax"), so the
    # safety gate can be told what a click on it lands on. None from a grounder.
    element: dict | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"x": self.x, "y": self.y, "label": self.label, "via": self.via, "ms": round(self.ms, 1)}


def candidate_text(c: dict) -> str:
    return " ".join(str(c.get(k) or "") for k in ("title", "label", "placeholder", "id", "value"))


def describe(c: dict) -> str:
    name = next((c[k] for k in ("title", "label", "placeholder", "id") if c.get(k)), "")
    return f"{c.get('role', '')} '{name}'".strip()


# Words that say what kind of thing a target is, not which one: "the ChatGPT
# app" is named by "chatgpt". Alone they are a name ("apps" is Chrome's
# Google apps button); beside a real name they never carry a match, or "the
# ChatGPT app" resolves to that button, half its words matching.
KIND_WORDS = {"app", "application", "program", "icon", "website", "site"}


TAB_ROLES = frozenset({"AXTab", "AXTabButton", "AXRadioButton"})


def _whole_name(content: list[str], c: dict) -> bool:
    """Every word of the control's name is in what was asked for."""
    name = next((str(c[k]) for k in ("title", "label", "placeholder") if c.get(k)), "")
    have = [w.lower() for w in re.findall(r"[^\W_]+", name)]
    return bool(have) and set(have) <= {str(t).lower() for t in content}


def score_candidate(target_words: list[str], roles: set[str] | None, c: dict) -> float:
    cw = set(words(candidate_text(c)))

    def hits(w: str) -> bool:
        return w in cw or any(x.startswith(w) or w.startswith(x) for x in cw if len(x) > 2)

    if not target_words:
        s = 0.6 if roles else 0.0
    else:
        named = [w for w in target_words if w not in KIND_WORDS]
        if named and not any(hits(w) for w in named):
            return 0.0  # only the kind of thing matched, not its name
        s = sum(1 for w in target_words if hits(w)) / len(target_words)
    role = c.get("role", "")
    if roles:
        s = s + 0.3 if role in roles else s * 0.5
    if role == "AXStaticText":
        s *= 0.8
    elif role not in INTERACTIVE:
        s *= 0.6
    if c.get("w", 1) <= 0 or c.get("h", 1) <= 0:
        s = 0.0
    return min(s, 1.0)


def match_ax(target: str, candidates: list[dict], threshold: float = 0.5) -> tuple[dict, float] | None:
    """Best AX candidate for a description, with ordinals ("second result")."""
    toks = words(target)
    ordinal = next((ORDINALS[t] for t in toks if t in ORDINALS), None)
    roles: set[str] | None = None
    for t in toks:
        if t in ROLE_WORDS:
            roles = (roles or set()) | ROLE_WORDS[t]
    content = [t for t in toks if t not in STOP and t not in ORDINALS and t not in ROLE_WORDS]
    scored = [(score_candidate(content, roles, c), c) for c in candidates]
    scored = [(s, c) for s, c in scored if s > 0]
    if "tab" not in toks and "tabs" not in toks:
        # A browser's tab is named after its page ("Fireship - YouTube"), so
        # a click meant for "Fireship" on the page went to the tab. A tab
        # is the target only when the request says tab, or when it carries
        # the whole name asked for.
        scored = [(s if c.get("role") not in TAB_ROLES or _whole_name(toks, c) else s * 0.45, c) for s, c in scored]
    if roles and roles <= TEXT_ROLES:
        # A place to type is asked for: a button that shares the word is not
        # one. ("Search" on a web page went to Chrome's own "Tab search"
        # button, and the text was typed into its list of tabs.)
        scored = [(s, c) for s, c in scored if c.get("role") in TEXT_ROLES]
    best = max((s for s, _ in scored), default=0.0)
    if roles and roles <= TEXT_ROLES and ordinal is None:
        # "the message box", "the chat input": a kind of control and a word
        # for it the app does not use (its field says "Ask anything"). When
        # no text field matches by name and the window has exactly one, that
        # is the one meant, and not a button that happens to share a word
        # ("New chat").
        named = any(s >= threshold and c.get("role") in roles for s, c in scored)
        of_kind = [c for c in candidates if c.get("role") in roles and c.get("w", 1) > 0 and c.get("h", 1) > 0]
        if not named and len(of_kind) == 1:
            return of_kind[0], 0.6
    if best < threshold:
        return None
    if ordinal is None:
        # Equal matches: what sits in an open menu, popover, sheet or dialog
        # wins (it is on top; the one behind may be covered), then the higher.
        s, c = max(scored, key=lambda sc: (sc[0], bool(sc[1].get("layer")), -sc[1].get("y", 0)))
        return c, s
    # Ordinals: among good matches, keep the most common role (rows of
    # results rather than the heading that also says "results"), then count
    # in reading order.
    group = [(s, c) for s, c in scored if s >= best - 0.15]
    counts: dict[str, int] = {}
    for _, c in group:
        counts[c.get("role", "")] = counts.get(c.get("role", ""), 0) + 1
    role = max(counts, key=lambda r: (counts[r], r in INTERACTIVE and r != "AXStaticText"))
    group = sorted(
        (c for _, c in group if c.get("role", "") == role), key=lambda c: (round(c.get("y", 0) / 8), c.get("x", 0))
    )
    if not group:
        return None
    i = len(group) - 1 if ordinal == -1 else ordinal - 1
    if i >= len(group):
        return None
    return group[i], best


def same_named(target: str, chosen: dict, candidates: list[dict]) -> list[dict]:
    """The controls that share `chosen`'s name and role, when the target
    describes one of them in words beyond that name and gives no ordinal
    ("the second Copy button" is settled by counting). Else []."""
    toks = words(target)
    if any(t in ORDINALS for t in toks):
        return []
    name = " ".join(words(candidate_text(chosen)))
    if not name:
        return []
    own = set(name.split())
    extra = [t for t in toks if t not in own and t not in STOP and t not in ROLE_WORDS]
    if len(extra) < 2:
        return []
    return [
        c
        for c in candidates
        if c.get("role") == chosen.get("role")
        and " ".join(words(candidate_text(c))) == name
        and c.get("w", 0) > 0
        and c.get("h", 0) > 0
    ]


def _distance(pt: tuple[int, int], c: dict) -> float:
    """From a point to a control's box (0 inside it)."""
    dx = max(c["x"] - pt[0], 0, pt[0] - (c["x"] + c["w"]))
    dy = max(c["y"] - pt[1], 0, pt[1] - (c["y"] + c["h"]))
    return (dx * dx + dy * dy) ** 0.5


class ProviderGrounder:
    """Ask a vision model for one `click X Y` line on the newest frame.

    Works with `gemini-computer-use:<model>` (native computer-use actions on
    a 0-999 grid, mapped back to frame pixels by the adapter), any provider
    that takes images, and local servers (MLX via `mlx_vlm.server` or LM
    Studio) through `openai-compatible:` / `lmstudio:` specs.
    """

    def __init__(self, spec: str, config):
        from ..providers import get_provider

        self.spec = spec
        self.provider = get_provider(spec, config)
        self.name = spec
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    async def locate(self, target: str, frame: Frame) -> tuple[int, int] | None:
        from ..commands import GRID, NORM1000, coordinate_space, grid_to_frame

        grid = coordinate_space(self.provider) == NORM1000  # e.g. Gemini models point on a 0-1000 grid
        units = (
            f"on a 0-{GRID} grid (0 0 top-left, {GRID} {GRID} bottom-right)"
            if grid
            else f"in screenshot pixels (the screenshot is {frame.width}x{frame.height})"
        )
        prompt = (
            f"Click the center of: {target}.\n"
            f'Reply with exactly one line `click X Y` {units}, or `say "not found"` if it is not visible.'
        )
        msgs = [
            Message("system", "You are a GUI grounding model. Output one command line only."),
            Message("user", prompt),
        ]
        text = ""
        self.calls += 1
        async for chunk in self.provider.stream(msgs, images=[frame], max_tokens=200):
            text += chunk
        t = getattr(self.provider, "timing", None)
        self.input_tokens += getattr(t, "input_tokens", 0) or 0
        self.output_tokens += getattr(t, "output_tokens", 0) or 0
        for line in text.splitlines():
            if grid:
                p = parse_line(line, width=GRID + 1, height=GRID + 1)
                p = grid_to_frame(p, frame.width, frame.height) if isinstance(p, Command) else p
            else:
                p = parse_line(line, width=frame.width, height=frame.height)
            if isinstance(p, Command) and p.verb in POINTER and "x" in p.args:
                return int(p.args["x"]), int(p.args["y"])
        return None


AxQuery = Callable[[], Awaitable[list[dict] | None]]
AX_POLL_S = 0.25


class Resolver:
    """Tiers: AX fuzzy match (free, ms) -> a choice question over the numbered
    AX table (Decisions API, text only) -> pixel grounder on the frame."""

    def __init__(
        self,
        ax_query: AxQuery | None,
        grounder: ProviderGrounder | None,
        frame: Callable[[], Frame | None],
        chooser=None,
        max_choices: int = 40,
        *,
        elements: ElementStore | None = None,
        ring: FrameRing | None = None,
    ):
        self.ax_query = ax_query
        self.elements = elements
        self.ring = ring  # a changed frame wakes a pending AX retry
        self.grounder = grounder
        self.frame = frame
        self.chooser = chooser  # a Decider; None disables the choice tier
        self.max_choices = max_choices
        self.stats = {"ax": 0, "ax_choice": 0, "grounder": 0, "miss": 0}

    def _found(self, c: dict, via: str, t0: float, score: float) -> Found:
        return Found(
            int(c["x"] + c["w"] / 2),
            int(c["y"] + c["h"] / 2),
            describe(c),
            via,
            (time.perf_counter() - t0) * 1000,
            score,
            c.get("role", ""),
            c,
        )

    async def _choose(self, target: str, cands: list[dict]) -> dict | None:
        from ..decide.base import Question

        usable = [c for c in cands if c.get("w", 0) > 0 and c.get("h", 0) > 0][: self.max_choices]
        if not usable:
            return None
        # Reading order, numbered, so "second" and "below X" are answerable.
        usable.sort(key=lambda c: (round(c.get("y", 0) / 8), c.get("x", 0)))
        options = [
            f"{i + 1}. {describe(c)}" + (f" = {c['value'][:40]!r}" if c.get("value") else "")
            for i, c in enumerate(usable)
        ]
        options.append("none of these")
        q = Question(
            name="target",
            kind="choice",
            instructions=f"Elements of the app on screen, in reading order (top to bottom). Which one does the user mean by: {target!r}?",
            options=options,
        )
        try:
            async with asyncio.timeout(6):
                answers = await self.chooser.decide([q])
        except Exception:
            return None
        a = answers[0] if answers else None
        if a is None or not a.choice or a.choice == "none of these":
            return None
        p = (a.probabilities or {}).get(a.choice, a.confidence if a.confidence is not None else 1.0)
        if p is not None and p < 0.4:
            return None
        return usable[options.index(a.choice)] if a.choice in options else None

    async def _matching_table(self, target: str, previous: ElementTable | None) -> None:
        while True:
            previous = await self.elements.next_table(previous)
            if match_ax(target, list(previous.elements.values())):
                return

    async def _wait_for_retry(self, target: str, previous: ElementTable | None, delay: float, seq: int) -> None:
        """Wait up to `delay` for a reason to query AX again: a pushed table
        that matches (never act on its coordinates) or a changed screen frame
        after `seq` (public #71: the control usually appears with the frame,
        so the retry runs then instead of at the end of a fixed delay)."""
        waits = []
        if self.elements is not None:
            waits.append(self._matching_table(target, previous))
        if self.ring is not None:
            waits.append(self.ring.wait_for(lambda f: f.seq > seq and f.changed, timeout=delay))
        if not waits:
            await asyncio.sleep(delay)
            return
        tasks = [asyncio.ensure_future(w) for w in waits]
        try:
            # The table can be truncated or the client may not push one: the delay still bounds the wait.
            await asyncio.wait(tasks, timeout=delay, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def find(self, target: str, *, wait_s: float = 1.5) -> Found | None:
        """AX first (retrying briefly: the element may be about to appear),
        then the grounder."""
        t0 = time.perf_counter()
        deadline = t0 + wait_s
        cands: list[dict] | None = None
        # A grounder that costs nothing to ask (a model you host: `race = True`) is
        # asked at once, alongside the accessibility lookup, instead of after its
        # wait. Accessibility still wins when it matches; when its first look
        # misses, the grounder's point is used as soon as it arrives.
        racing: asyncio.Task | None = None
        first = self.frame()
        if self.grounder is not None and first is not None and getattr(self.grounder, "race", False):
            racing = asyncio.create_task(self._ground(target, first))
        try:
            return await self._find(target, t0, deadline, cands, racing)
        finally:
            if racing is not None and not racing.done():
                racing.cancel()

    async def _ground(self, target: str, frame) -> tuple[int, int] | None:
        try:
            async with asyncio.timeout(15):
                return await self.grounder.locate(target, frame)
        except Exception:
            return None

    def _grounded(self, pt, target: str, t0: float) -> Found:
        self.stats["grounder"] += 1
        return Found(pt[0], pt[1], target, f"grounder:{self.grounder.name}", (time.perf_counter() - t0) * 1000, 0.7)

    async def _find(self, target, t0, deadline, cands, racing) -> Found | None:
        while self.ax_query is not None:
            # A table can arrive while the client is answering ax.query.
            previous = self.elements.latest if self.elements is not None else None
            seq = self.ring.seq if self.ring is not None else 0  # a frame during the query wakes the retry
            cands = await self.ax_query()
            if cands is None:  # client cannot answer AX queries
                break
            m = match_ax(target, cands)
            if m:
                c, s = m
                twins = same_named(target, c, cands)
                if len(twins) > 1:
                    # Several controls carry this name (a "Copy" button on
                    # every code block) and the target says which one in
                    # words the names do not have ("on the block with git
                    # clone"). Only a look at the screen can tell: the one
                    # nearest to where the click model points.
                    pt = None
                    if racing is not None:
                        pt = await racing
                    elif self.grounder is not None and (frame := self.frame()) is not None:
                        pt = await self._ground(target, frame)
                    if pt:
                        c = min(twins, key=lambda t: _distance(pt, t))
                        self.stats["ax"] += 1
                        return self._found(c, "ax+look", t0, s)
                self.stats["ax"] += 1
                return self._found(c, "ax", t0, s)
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            if racing is not None:
                # Accessibility has looked once and missed: take the grounder's
                # point when it has one, else keep polling while it works.
                done, _ = await asyncio.wait({racing}, timeout=min(AX_POLL_S, remaining))
                if done:
                    pt = racing.result()
                    if pt:
                        return self._grounded(pt, target, t0)
                    racing = None  # it said "not there": fall back to plain polling
                continue
            await self._wait_for_retry(target, previous, min(AX_POLL_S, remaining), seq)
        if cands and self.chooser is not None:
            c = await self._choose(target, cands)
            if c is not None:
                self.stats["ax_choice"] += 1
                return self._found(c, "ax+choice", t0, 0.8)
        if racing is not None:
            pt = await racing
            if pt:
                return self._grounded(pt, target, t0)
        else:
            frame = self.frame()
            if self.grounder is not None and frame is not None and not getattr(self.grounder, "race", False):
                pt = await self._ground(target, frame)
                if pt:
                    return self._grounded(pt, target, t0)
        self.stats["miss"] += 1
        return None
