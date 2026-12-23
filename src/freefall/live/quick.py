"""Spoken requests that need no model: one utterance -> act lines, in order.

Live on a model you host costs seconds per model call, and a request such as
"open Safari and go to apple.com" used to cost three of them. Most everyday
requests are one of a few dozen fixed operations, alone or chained with "and"
/ "then". This module reads those straight from the transcript:

    open Safari and go to apple.com     -> open "Safari" / wait / open "https://apple.com"
    close this tab                      -> press cmd+w
    scroll down twice                   -> scroll ... / scroll ...
    switch to Notes, then select all and copy
                                        -> open "Notes" / wait / press cmd+a / press cmd+c
    click the Search button             -> click @"Search button"
    google mechanical keyboards         -> open "https://www.google.com/search?q=..."
    stop                                -> Plan(stop=True)

Rules that keep it from guessing:

- **All or nothing.** Every part of the utterance must be a known operation,
  or the whole utterance goes to the model as before. "Open Mail and reply to
  Anna" is the model's.
- **Nothing is run here.** The result is ordinary act lines; the Live agent
  runs them through `act`, so the safety gate, the mode (dry-run, background,
  drive) and the confirmations apply exactly as for lines a model wrote.
- **A click needs its target on screen by name.** `Plan.targets` lists the
  click targets; the agent runs the plan only when the accessibility tree has
  each of them, so "click the cheapest flight" (which needs the model to look)
  is never guessed by a click model.
- **Typing stays conservative.** `type ...` follows instant.py: text that
  reads like a task ("type a reply to Anna") goes to the model.

The single operations of instant.py (scroll, tabs, zoom, press, type, open)
are reused as they are; this module adds chaining, repeats ("three times"),
Mac window, clipboard and system shortcuts, websites and web searches.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import quote as url_quote

from .. import instant
from ..act.keys import parse_combo
from ..audio.utterance import is_stop
from ..commands import MAX_OPEN_CHARS, quote
from ..open_links import instant_link, link_error
from ..platforms import resolve_platform

MAX_CLAUSES = 6
MAX_LINES = 12  # one act call (agent.ACT_LINE_LIMIT)
MAX_REPEAT = 10
MAX_TARGET_WORDS = 8
OPEN_SETTLE_MS = 700  # an app needs a moment in front before keys or clicks reach it
PAGE_SETTLE_MS = 1500  # and a web page a little longer before it scrolls


class Steps(list):
    """Act lines from the quick path, with what the backend needs beside them.

    more: they are only the start of a request ("ask ChatGPT ..." opens
    ChatGPT); the model goes on with the screen they leave.
    said: what to tell the user once they ran. Without it nothing answered a
    request that needed no model: the user's own words stayed in the bubble,
    cursor blinking, and it looked stuck.
    """

    more = False
    said = ""


def summary(lines: list[str], *, background: bool = False) -> str:
    """One short sentence for lines that ran: what was opened or quit, else "Done."."""
    opened: list[str] = []
    for line in lines:
        m = re.match(r'open "((?:[^"\\]|\\.)*)"$', line)
        if m:
            opened.append(m.group(1))
    if not opened:
        return "Done."
    name = opened[-1]
    app = not name.startswith(("http://", "https://", "mailto:", "~", "/"))
    shown = (
        re.sub(r"^https?://(?:www\.)?", "", name).split("/")[0].split("?")[0] if not app else name.removesuffix(".app")
    )
    if name == "~":
        shown = "the Finder"
    elif name.startswith(("~/", "/")):
        shown = "the " + name.rstrip("/").rsplit("/", 1)[-1] + " folder"
    if app and "press cmd+q" in lines[lines.index(f'open "{name}"') :]:
        return f"Quit {shown}."
    said = f"Opened {shown}."
    if app and background:
        said += " In Background mode it stays behind this window: switch to Drive to have apps come to the front."
    return said


# An app named as where something is to be done. The app's name is checked
# against what is installed (the Live agent): only then is this read.
_APP_THEN = [
    re.compile(
        r"^(?:ask|tell)\s+(?P<app>.+?)\s+(?:to\s+|about\s+|for\s+|what\b|why\b|how\b|who\b|when\b|where\b|which\b|if\b|whether\b|:)",
        re.I,
    ),
    re.compile(r"^(?:in|on|using|with)\s+(?:the\s+)?(?P<app>.+?)(?:\s+app)?\s*,\s+\S", re.I),
    re.compile(r"^use\s+(?:the\s+)?(?P<app>.+?)(?:\s+app)?\s+to\s+\S", re.I),
    re.compile(
        r"^(?:open|launch|switch\s+to|go\s+to|bring\s+up|open\s+up)\s+(?:the\s+)?(?P<app>.+?)(?:\s+app)?"
        r"\s*(?:,\s*(?:and\s+)?(?:then\s+)?|\s+and\s+(?:then\s+)?|\s+then\s+)\S",
        re.I,
    ),
    re.compile(r"^.+\s+(?:in|on|using|with)\s+(?:the\s+)?(?P<app>[\w .'&+-]+?)(?:\s+app)?$", re.I),
]


_ASKS = re.compile(
    r"^(?:(?:uh+|um+|so|and|ok|okay)[,\s]+)*(?:what|why|how|who|where|when|which|is|are|was|were|does|do|did|has|have)\b",
    re.I,
)


def app_named_first(text: str) -> list[str]:
    """Names in `text` that may be the app a request is to be done in, most
    likely first: "ask ChatGPT what ..." -> ["ChatGPT"]; "open Notes and write
    a list" -> ["Notes"]; "search for jazz in Spotify" -> ["Spotify"]."""
    if _ASKS.match(" ".join(text.split())):
        return []  # "what do you see in Chrome?" asks about it; nothing is to be done there
    s = _clean(text).rstrip(".!?")
    out = []
    for rx in _APP_THEN:
        m = rx.match(s)
        if m and 0 < len(m.group("app")) <= 40 and len(m.group("app").split()) <= 4:
            out.append(m.group("app").strip())
    return out


@dataclass
class Plan:
    lines: list[str] = field(default_factory=list)
    # Click targets that must be on screen by name for the plan to run.
    targets: list[str] = field(default_factory=list)
    stop: bool = False
    # A key that belongs to the system, not to an app (another desktop,
    # Spotlight, the app switcher): it does nothing in Background mode.
    system: bool = False
    # Names that must be apps installed here for the plan to run ("close
    # Safari" quits it; "close the door" is nothing this module knows).
    apps: list[str] = field(default_factory=list)
    # The lines are only the start ("play X on YouTube": the search is opened
    # here, which result to play needs a look): the model goes on.
    more: bool = False


@dataclass
class _Ctx:
    platform: str
    app: str | None
    width: int
    height: int
    pointer: tuple[int, int] | None
    last_scroll: tuple[float, int, int] | None
    now: float | None
    targets: list[str] = field(default_factory=list)
    must_be_apps: list[str] = field(default_factory=list)
    more: bool = False
    # The site this request (or the one before it) went to, when it is one
    # that can be searched by link: "go to YouTube and search for X" is one
    # search on YouTube, not YouTube in one tab and Google in another.
    site: str | None = None
    site_line: str | None = None  # the line that opened it in this request, replaced by the search
    drop_site: bool = False


# (phrase, keys on macOS, keys elsewhere or None when there is no equivalent)
_KEY_PHRASES: list[tuple[str, str, str | None]] = [
    (r"copy(?: (?:that|this|it))?", "cmd+c", "control+c"),
    (r"paste(?: (?:that|this|it|here))?", "cmd+v", "control+v"),
    (r"cut(?: (?:that|this|it))?", "cmd+x", "control+x"),
    (r"select (?:all|everything)", "cmd+a", "control+a"),
    (r"redo(?: (?:that|this|it))?", "cmd+shift+z", "control+y"),
    (r"save(?: (?:it|this|the (?:file|document|page)))?", "cmd+s", "control+s"),
    (r"close (?:this |the |that |current )?(?:tab|window)", "cmd+w", "control+w"),
    (r"(?:open |make )?(?:a )?new window", "cmd+n", "control+n"),
    (r"minimi[sz]e(?: (?:this|the|that))?(?: window)?", "cmd+m", None),
    (r"hide (?:this |the |that )?(?:app|application|window)", "cmd+h", None),
    (r"(?:(?:enter|exit|leave|toggle|go|make it) )?full ?screen", "control+cmd+f", "f11"),
    (r"(?:quit|close|exit) (?:this|the|that|current) app(?:lication)?", "cmd+q", None),
    (r"(?:open |show |bring up )?spotlight(?: search)?", "cmd+space", None),
    (r"(?:open |show )?mission control|show (?:me )?all (?:my |the )?(?:desktops|spaces)", "control+up", None),
    # Desktops (Spaces). A swipe moves the picture, so swiping left shows the desktop on the right.
    (
        r"(?:(?:go|move|switch|swipe|slide)(?: over)? to )?(?:the )?next (?:desktop|space|screen)"
        r"|(?:(?:go|move|switch) to )?(?:the )?(?:desktop|space|screen)(?: on| to)? the right"
        r"|(?:go|move|switch|swipe|slide) (?:one )?(?:desktop|space|screen) (?:to the )?right"
        r"|(?:swipe|slide)(?: to the)? left|(?:switch|change) (?:desktops?|spaces?|screens?)",
        "control+right",
        None,
    ),
    (
        r"(?:(?:go|move|switch|swipe|slide)(?: over| back)? to )?(?:the )?(?:previous|last) (?:desktop|space|screen)"
        r"|(?:(?:go|move|switch) to )?(?:the )?(?:desktop|space|screen)(?: on| to)? the left"
        r"|(?:go|move|switch|swipe|slide) (?:one )?(?:desktop|space|screen) (?:to the )?left"
        r"|(?:swipe|slide)(?: to the)? right",
        "control+left",
        None,
    ),
    (r"show (?:me )?(?:all )?(?:the |this app's |my )?(?:open )?windows|app expos[eé]", "control+down", None),
    (r"(?:switch|go)(?: back)? to (?:the )?(?:last|previous|other) app|switch apps?", "cmd+tab", None),
    (r"force quit|(?:open |show )?(?:the )?force quit(?: window| menu)?", "cmd+option+escape", None),
    (r"lock (?:the |my )?(?:screen|mac|computer)", "control+cmd+q", None),
    (r"(?:open |show )?(?:the )?emoji(?: picker| keyboard|s)?", "control+cmd+space", None),
    (
        r"(?:take |grab |capture )?(?:a )?screenshot of (?:an? |the )?(?:area|part|selection|region|portion)",
        "cmd+shift+4",
        None,
    ),
    (
        r"(?:open |show )?(?:the )?(?:screenshot|screen recording|screen capture) (?:toolbar|tool|options|menu)",
        "cmd+shift+5",
        None,
    ),
    (r"hide (?:the )?(?:other|all other) (?:apps|windows)|hide others", "cmd+option+h", None),
    (
        r"(?:open|print) (?:the )?print (?:dialog|window)|print(?: (?:this|it|the (?:page|document)))?",
        "cmd+p",
        "control+p",
    ),
    (r"(?:make (?:it|this|that) )?bold", "cmd+b", "control+b"),
    (r"(?:make (?:it|this|that) )?italic", "cmd+i", "control+i"),
    (r"underline(?: (?:it|this|that))?", "cmd+u", "control+u"),
    (
        r"(?:open |show |go to |focus |select |click (?:on )?)?(?:the )?(?:address|url|location) bar",
        "cmd+l",
        "control+l",
    ),
    (r"(?:take |grab |capture )?(?:a )?screenshot|screenshot (?:the|my|this) screen", "cmd+shift+3", None),
    (r"(?:open |show )?(?:the )?(?:app )?preferences|(?:open |show )?(?:the )?settings for this app", "cmd+,", None),
    (
        r"(?:scroll|go|jump)(?: all the way)? to (?:the )?(?:very )?top(?: of (?:the|this) (?:page|document|list))?",
        "cmd+up",
        "control+home",
    ),
    (
        r"(?:scroll|go|jump)(?: all the way)? to (?:the )?(?:very )?(?:bottom|end)"
        r"(?: of (?:the|this) (?:page|document|list))?",
        "cmd+down",
        "control+end",
    ),
    (r"(?:turn (?:the )?)?volume up|turn up the volume|(?:make it )?louder", "volumeup", "volumeup"),
    (r"(?:turn (?:the )?)?volume down|turn down the volume|(?:make it )?quieter", "volumedown", "volumedown"),
    (r"(?:un)?mute(?: (?:it|the (?:sound|volume|audio)))?", "mute", "mute"),
    (r"(?:(?:press|hit) )?(?:enter|return)", "return", "return"),
    (r"(?:(?:press|hit) )?escape", "escape", "escape"),
]
_KEYS = [(re.compile(rx, re.I), mac, other) for rx, mac, other in _KEY_PHRASES]
# These keys mean it only in the Finder (elsewhere cmd+shift+n is a private window, cmd+i italic).
_FINDER = [
    (re.compile(r"(?:make |create )?(?:a )?new folder", re.I), "cmd+shift+n"),
    (re.compile(r"get info|show (?:the )?info", re.I), "cmd+i"),
    (re.compile(r"(?:show|hide|toggle) (?:the )?hidden files", re.I), "cmd+shift+."),
    (re.compile(r"go to (?:a )?folder", re.I), "cmd+shift+g"),
    (re.compile(r"duplicate(?: (?:it|this|that|the file))?", re.I), "cmd+d"),
    (re.compile(r"quick ?look|preview (?:it|this|that|the file)", re.I), "space"),
]
# "the Music folder" is the folder, whatever app has the same name: written as a path.
_FOLDER = re.compile(
    r"(?:open|show|go to)\s+(?:the |my )?(home|desktop|documents|downloads|pictures|music|movies|applications)\s+folder",
    re.I,
)
_FOLDER_PATHS = {
    "home": "~", "desktop": "~/Desktop", "documents": "~/Documents", "downloads": "~/Downloads",
    "pictures": "~/Pictures", "music": "~/Music", "movies": "~/Movies", "applications": "/Applications",
}  # fmt: skip
SYSTEM_KEYS = frozenset(
    {"cmd+space", "cmd+tab", "control+up", "control+down", "control+left", "control+right", "control+cmd+q",
     "cmd+option+escape", "control+cmd+space", "cmd+shift+3", "cmd+shift+4", "cmd+shift+5"}
)  # fmt: skip
# Reopening a closed tab means something only in a browser.
_REOPEN_TAB = re.compile(r"reopen (?:the |that |my )?(?:last |closed |last closed )?tab", re.I)

_NUMBER = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}  # fmt: skip
_NUM_WORD = "|".join(_NUMBER)
_TIMES = re.compile(rf"\s+(?:(once)|(twice)|(thrice)|(\d{{1,2}}|{_NUM_WORD})\s+times)$", re.I)
_WORD_COUNT = re.compile(rf"\b({_NUM_WORD})\b(?=\s+(?:times|notches|steps|lines|pages?|screens?)\b)", re.I)

# Where an utterance may be cut into operations. Tried left to right; a cut is
# kept only when both sides read as operations.
_CUT = re.compile(
    r"\s*[,;.]?\s+(?:and\s+then|and\s+after\s+that|after\s+that|and\s+also|then|and|also)\s+"
    r"|\s*[;]\s+|\s*\.\s+|\s*,\s+",
    re.I,
)
_SWITCH = re.compile(
    r"^(?:(?:switch|change|jump|go|move|head|get)(?:\s+(?:over|back))?\s+to|launch|bring\s+up|open\s+up|pull\s+up)\s+(.+)$",
    re.I,
)
# "Close Safari" is said for quitting it. Whether the words name an app is
# checked against what is installed (the Live agent), so "close the door" or
# "close the sidebar" never becomes a quit.
_QUIT = re.compile(r"^(?:quit|exit|close|shut\s+down|kill)\s+(.+)$", re.I)
_GOTO = re.compile(r"^(?:go\s+to|navigate\s+to|visit|browse\s+to|load|pull\s+up|take\s+me\s+to)\s+(.+)$", re.I)
_SEARCH = re.compile(
    r"^(?:(?:google|search\s+(?:the\s+)?(?:web|internet|google)\s+for|search\s+(?:on\s+)?google\s+for"
    r"|look\s+up\s+online|do\s+a\s+web\s+search\s+for)\s+(?P<web>.+)"
    r"|search\s+(?:on\s+)?youtube\s+for\s+(?P<yt>.+)"
    r"|search\s+for\s+(?P<web2>.+?)\s+on\s+(?:google|the\s+(?:web|internet))"
    r"|search\s+for\s+(?P<yt2>.+?)\s+on\s+youtube)$",
    re.I,
)
# Something to find or play on YouTube: its search is a link, so no search
# field has to be found and typed into (a click on "Search" went to Chrome's
# own "Tab search" button, eight times over).
_YT = re.compile(
    r"^(?:(?P<play>play|watch|put\s+on|listen\s+to)|find|search(?:\s+for)?|look\s+(?:up|for)|show\s+me|pull\s+up)"
    r"\s+(?P<q>.+?)\s+(?:on|in|from)\s+you\s?tube$",
    re.I,
)
# Sites a search can be opened on by link, by host.
SITE_SEARCH = {
    "www.youtube.com": "https://www.youtube.com/results?search_query=",
    "youtube.com": "https://www.youtube.com/results?search_query=",
    "www.google.com": "https://www.google.com/search?q=",
    "google.com": "https://www.google.com/search?q=",
    "www.amazon.com": "https://www.amazon.com/s?k=",
    "amazon.com": "https://www.amazon.com/s?k=",
    "www.wikipedia.org": "https://en.wikipedia.org/w/index.php?search=",
    "en.wikipedia.org": "https://en.wikipedia.org/w/index.php?search=",
    "wikipedia.org": "https://en.wikipedia.org/w/index.php?search=",
    "www.reddit.com": "https://www.reddit.com/search/?q=",
    "reddit.com": "https://www.reddit.com/search/?q=",
    "github.com": "https://github.com/search?q=",
    "www.ebay.com": "https://www.ebay.com/sch/i.html?_nkw=",
    "www.bing.com": "https://www.bing.com/search?q=",
    "duckduckgo.com": "https://duckduckgo.com/?q=",
}
# "search for X" with nothing said about where: on the site just gone to.
# In the same sentence "find X" and "show me X" count too; from one request
# to the next only the words that can mean nothing else.
_SEARCH_HERE = re.compile(
    r"^(?:(?P<play>play|watch|put\s+on|listen\s+to)|(?P<sure>search(?:\s+for)?|look\s+up)|find|show\s+me|look\s+for)\s+(?P<q>.+)$",
    re.I,
)


# The request points at what is on the screen now ("the video by Fireship here
# on the page", "that one", "from the results"): finding or playing it starts
# with a look, never with a new search in another tab.
_ON_SCREEN = re.compile(
    r"\b(?:here|on\s+(?:the|this|that|my)\s+(?:page|screen|tab|site|list|window)|on\s+screen|(?:on|in|from)\s+(?:the|this|these|those)"
    r"\s+(?:results?|list|sidebar|recommend\w+|suggest\w+|playlist|home\s?page|feed|queue)|in\s+front\s+of\s+(?:me|you)|"
    r"(?:you|i)\s+(?:can\s+)?see|(?:this|that)\s+(?:one|video|song|clip|result|link|channel|thumbnail)|the\s+one\b|"
    r"(?:at|near|on)\s+the\s+(?:top|bottom|left|right|side)|(?:shown|listed|showing|displayed|recommended|suggested|below|above)|"
    r"(?:that|which)\s+(?:is|you)\b|already\s+(?:open|there|up))\b",
    re.I,
)
_FINDS = re.compile(
    r"^(?:play|watch|put\s+on|listen\s+to|find|search|look\s+(?:up|for)|show\s+me|pull\s+up|go\s+to|open)\b", re.I
)


_AND_THEN = re.compile(
    r"\b(?:and|then)\s+(?:then\s+)?(?:play|click|open|watch|go|scroll|press|type|close|select|choose|pick|show|find|start|stop)\b",
    re.I,
)
_NOTHING_NAMED = re.compile(
    r"(?:(?:a|an|some|any|the|this|that|my)\s+)?(?:(?:first|next|last|top|other|new|random|good|same)\s+)*"
    r"(?:video|videos|song|songs|music|track|clip|movie|one|ones|thing|something|anything|stuff|result|results)?"
    r"(?:\s+(?:for\s+me|please|now|here|again))*",
    re.I,
)


def site_host(link: str) -> str | None:
    """The host of a link (with or without its scheme, as an address bar
    shows it), when it is one a search can be opened on."""
    m = re.match(r"^(?:https?://)?([a-z0-9.-]+\.[a-z]{2,})(?:[/:?#]|$)", link.strip().strip('"').lower())
    host = m.group(1) if m else ""
    for h in (host, "www." + host, re.sub(r"^(?:www|m|music)\.", "", host)):
        if h in SITE_SEARCH:
            return h
    return None


# What people call the sites a search can be opened on.
SITE_NAMES = {
    "youtube": "www.youtube.com", "you tube": "www.youtube.com", "google": "www.google.com",
    "amazon": "www.amazon.com", "wikipedia": "en.wikipedia.org", "reddit": "www.reddit.com", "github": "github.com",
    "git hub": "github.com", "ebay": "www.ebay.com", "bing": "www.bing.com", "duckduckgo": "duckduckgo.com",
    "duck duck go": "duckduckgo.com",
}  # fmt: skip
_SITE_WORD = (
    "(?P<site>" + "|".join(re.escape(n).replace("\\ ", r"\s?") for n in sorted(SITE_NAMES, key=len, reverse=True)) + ")"
)
# "In YouTube, search for X", "on Amazon look up X": where the rest happens.
_IN_SITE = re.compile(rf"^(?:in|on|at|inside|within|using)\s+{_SITE_WORD}\s*[,:]?\s+(?P<rest>.+)$", re.I)
# "search in YouTube for X", "YouTube search X", "search X in YouTube".
_SITE_SEARCHES = (
    re.compile(rf"^(?:search|look)\s+(?:in|on|at|inside|within|up\s+on)\s+{_SITE_WORD}\s+for\s+(?P<q>.+)$", re.I),
    re.compile(rf"^{_SITE_WORD}\s+search(?:\s+for)?\s+(?P<q>.+)$", re.I),
    re.compile(
        rf"^(?:search(?:\s+for)?|look\s+up|find)\s+(?P<q>.+?)\s+(?:in|on|at|inside|within)\s+{_SITE_WORD}$", re.I
    ),
    re.compile(rf"^search\s+{_SITE_WORD}\s+for\s+(?P<q>.+)$", re.I),
)


def _named_site(m: re.Match) -> str:
    said = " ".join(m.group("site").lower().split())
    return SITE_NAMES.get(said) or SITE_NAMES[said.replace(" ", "")]


_RECORD_START = re.compile(
    r"(?:let'?s )?(?:start |begin |make |take |do )?(?:a |the )?(?:new )?screen recording"
    r"|(?:let'?s )?(?:start |begin )?record(?:ing)? (?:the |my |this )?(?:whole |entire )?(?:screen|display|session|desktop)"
    r"|(?:let'?s )?(?:start|begin) (?:a |the )?recording|(?:let'?s )?start recording"
    r"|record (?:what i(?:'m| am) doing|this|everything)"
)
_AGAIN = re.compile(r"\s+(?:again|once more|one more time)$", re.I)
# "Go to the Fireship YouTube channel": YouTube's search, channels only; which
# one it is takes a look.
_YT_CHANNEL = re.compile(
    r"^(?:go\s+to|open|show(?:\s+me)?|pull\s+up|take\s+me\s+to|find)\s+(?:the\s+)?(?P<q>.+?)(?:'s)?\s+"
    r"(?:you\s?tube\s+channel|channel\s+on\s+you\s?tube)$"
    r"|^(?:go\s+to|open|show(?:\s+me)?|find)\s+(?:the\s+)?you\s?tube\s+channel\s+(?:of|for|called|named)?\s*(?P<q2>.+)$",
    re.I,
)
YT_CHANNELS_ONLY = "&sp=EgIQAg%3D%3D"
_RECORD_STOP = re.compile(
    r"(?:stop|end|finish) (?:the |this |my )?(?:screen |session )?recording(?: (?:of )?(?:the |my |this )?(?:screen|session|desktop))?"
)
_CLICK = re.compile(
    r"^(?:(double|right)[\s-]+)?(?:click|tap|press)(?:\s+on)?\s+(.+)$|^(?:hit)\s+(?:the\s+)?(.+\s+button)$", re.I
)
# A click target that is no name: it needs the model to look, or means the pointer.
_VAGUE = re.compile(
    r"^(?:it|that|this|there|here|them|one|that one|this one|the thing|something|anything|everything"
    r"|the (?:first|next|last|other|right|correct|same) (?:one|thing))$",
    re.I,
)
_APP_WORD = re.compile(r"\s(?:app|application|window)$", re.I)
_ASKING = re.compile(
    r"^(?:(?:i\s+want\s+(?:you\s+)?to|i(?:'d|\s+would)\s+like\s+(?:you\s+)?to|i\s+need\s+(?:you\s+)?to|let's|go\s+ahead\s+and"
    r"|would\s+you|will\s+you|can\s+you|could\s+you|please|just|now|no|nope|yes|yeah|ok|okay|actually)[,.\s]+)+",
    re.I,
)
_LEADING = re.compile(r"^(?:(?:and|then|also|now|ok|okay|so)[,\s]+)+", re.I)
_SCROLL_AT = re.compile(r"^scroll -?\d+ -?\d+ ")
_SPOKEN_DOT = re.compile(r"\s+dot\s+(?=[a-z]{2,24}\b)", re.I)


_FILLER = re.compile(r"(?:(?<=\s)|^)(?:uh+|um+|er+|erm|hmm+|mm+)[,.]?(?=\s|$)", re.I)
_TRAILING = re.compile(r"(?:[\s,]+(?:now|first|please|for me|right now|real quick|thanks|thank you))+$", re.I)


def _clean(text: str) -> str:
    """The request without what speech puts around it: "Uh, now can you uh
    close the chat GPT app?" is "close the chat GPT app"."""
    s = " ".join(text.replace("’", "'").split())
    s = " ".join(_FILLER.sub(" ", s).split())
    # A request put as a question ("Can you open Chrome?") is still that request.
    s = s.rstrip(" ?.!")
    s = _TRAILING.sub("", s).rstrip(" ,")
    s = instant._POLITE.sub("", s)
    s = _ASKING.sub("", s)
    if (m := instant._PLEASE_SUFFIX.search(s)) is not None:
        s = s[: m.start()].rstrip().removesuffix(",")
    # A sentence that went on after a pause arrives as a turn of its own: "and then scroll down".
    return _LEADING.sub("", s.strip()).strip()


def _press(keys: str) -> list[str] | None:
    return ["press " + keys] if parse_combo(keys) is not None else None


def _app_name(rest: str, ctx: _Ctx) -> str | None:
    """`the Notes app` -> Notes, when it reads as an app or folder name (instant.py's rule)."""
    intent = instant.match("open " + rest.strip().rstrip(".!"), platform=ctx.platform, app=ctx.app)
    if intent is None or intent.kind != "open" or instant_link(intent.text) is not None:
        return None
    return intent.text if _is_name(intent.text) else None


# A thing on screen or a state, never an app or folder: "open the first link",
# "switch to dark mode", "bring up the menu" take looking. Judged by where the
# word stands, so Mail, Photo Booth and Image Capture stay names.
_NOT_FIRST = frozenset(
    """first second third fourth fifth last next previous other another same new old top bottom left right
    it this that these those them something anything everything here there""".split()
)
_NOT_LAST = frozenset(
    """link button tab menu page result results file email message window item one mode video song image
    picture photo document attachment option section sidebar dialog popup panel bar field box list row cell
    thing stuff""".split()
)
# Sites people name without their address, and that have no Mac app of the same name.
_SITES = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "google maps": "https://maps.google.com",
    "google docs": "https://docs.google.com",
    "google drive": "https://drive.google.com",
    "wikipedia": "https://www.wikipedia.org",
    "amazon": "https://www.amazon.com",
    "reddit": "https://www.reddit.com",
    "github": "https://github.com",
    "netflix": "https://www.netflix.com",
    "facebook": "https://www.facebook.com",
    "instagram": "https://www.instagram.com",
    "linkedin": "https://www.linkedin.com",
    "twitter": "https://x.com",
    "hacker news": "https://news.ycombinator.com",
}
_PRONOUN_TEXT = re.compile(r'^type "(?:it|that|this|them|those|these|the same|something|everything)\b', re.I)


def _is_name(name: str) -> bool:
    words = re.findall(r"[a-z]+", name.lower())
    return bool(words) and words[0] not in _NOT_FIRST and words[-1] not in _NOT_LAST


def _site(rest: str) -> str | None:
    name = re.sub(r"^(?:the|my)\s+", "", rest.strip().rstrip(".!").lower())
    name = re.sub(r"\s+(?:website|site|homepage|home page)$", "", name).replace("you tube", "youtube")
    return _SITES.get(name)


def _link(rest: str) -> str | None:
    """`youtube.com.` / `youtube dot com` / `https://x.org/a` -> an https link, else None."""
    name = _SPOKEN_DOT.sub(".", rest.strip()).strip("\"'“”")
    if not name or any(c.isspace() for c in name):
        return None
    for candidate in (name, name.rstrip(".!")):
        link = instant_link(candidate.lower() if "://" not in candidate else candidate)
        if link and link.startswith(("https://", "http://")) and link_error(link) is None:
            return link if len(link) <= MAX_OPEN_CHARS else None
    return None


def _search_link(base: str, query: str) -> str | None:
    query = query.strip().strip("\"'“”").rstrip(".!?").strip()
    if not query or len(query) > 120:
        return None
    link = base + url_quote(query, safe="")
    return link if len(link) <= MAX_OPEN_CHARS and link_error(link) is None else None


def _went_to(link: str, ctx: _Ctx) -> list[str]:
    line = "open " + quote(link)
    ctx.site = site_host(link)
    ctx.site_line = line if ctx.site else None
    return [line]


def _target(rest: str) -> str | None:
    """The words after `click`: a short name for something on screen, or None."""
    name = rest.strip().strip("\"'“”").rstrip(".!").strip()
    name = re.sub(r"^(?:on\s+)?(?:the|that|this|my)\s+", "", name, flags=re.I).strip()
    if not name or _VAGUE.match(name) or _VAGUE.match("the " + name):
        return None
    if len(name.split()) > MAX_TARGET_WORDS or len(name) > 80 or _CUT.search(" " + name + " "):
        return None
    if any(c in name for c in '"@\\\n') or not name.isprintable():
        return None
    return name


_KEY_WORDS = {"command", "cmd", "control", "ctrl", "option", "alt", "shift", "fn", "key", "keys"}


def _keyish(name: str) -> bool:
    words = name.lower().replace("+", " ").split()
    return "+" in name or bool(_KEY_WORDS & set(words)) or parse_combo("+".join(words)) is not None


def _one(s: str, ctx: _Ctx) -> list[str] | None:
    """Lines for one operation, or None."""
    s = s.strip().rstrip(".!").strip()
    if not s:
        return None
    low = s.lower()
    mac = ctx.platform == "macos"

    for rx, mac_keys, other_keys in _KEYS:
        if rx.fullmatch(low):
            keys = mac_keys if mac else other_keys
            return _press(keys) if keys else None
    for rx, keys in _FINDER:
        if rx.fullmatch(low):
            return _press(keys) if mac and (ctx.app or "").strip().lower() == "finder" else None
    if (m := _FOLDER.fullmatch(s)) is not None and mac:
        path = _FOLDER_PATHS.get(m.group(1).lower())
        return ["open " + quote(path)] if path else None
    if _REOPEN_TAB.fullmatch(low):
        return _press("cmd+shift+t" if mac else "control+shift+t") if instant.is_browser(ctx.app) else None

    if _FINDS.match(s) and _ON_SCREEN.search(s):
        return None  # "play the video by Fireship here on the page": the model looks at the page
    if (m := _IN_SITE.match(s)) is not None:
        # The site is named first: the rest is read as said there.
        ctx.site, ctx.site_line = _named_site(m), None
        s = m.group("rest").strip()
        low = s.lower().rstrip(".!?")
    for pattern in _SITE_SEARCHES:
        if (m := pattern.match(s)) is not None:
            link = _search_link(SITE_SEARCH[_named_site(m)], m.group("q"))
            if link is None or _NOTHING_NAMED.fullmatch(m.group("q").strip().rstrip(".!?")):
                return None
            if ctx.site_line is not None and site_host(ctx.site_line[6:-1]) == _named_site(m):
                ctx.drop_site = True  # "go to YouTube and search YouTube for X": one tab
            return ["open " + quote(link)]

    if (m := _YT_CHANNEL.match(s)) is not None:
        link = _search_link("https://www.youtube.com/results?search_query=", m.group("q") or m.group("q2"))
        if link is None or len(link) + len(YT_CHANNELS_ONLY) > MAX_OPEN_CHARS:
            return None
        ctx.more = True  # the channel is the first result as a rule: the model clicks it
        return ["open " + quote(link + YT_CHANNELS_ONLY)]
    if _RECORD_STOP.fullmatch(low):
        return _press("control+cmd+escape") if mac else None
    if mac and _RECORD_START.fullmatch(_AGAIN.sub("", low)):
        # The bar opens here; which kind of recording, and the Record
        # button, take a look at it: the model goes on (live/guides.py).
        ctx.more = True
        return _press("cmd+shift+5")

    if (m := _YT.match(s)) is not None:
        link = _search_link("https://www.youtube.com/results?search_query=", m.group("q"))
        if link is None or _VAGUE.match(m.group("q").strip()):
            return None  # "watch it on YouTube": what "it" is, the conversation knows
        ctx.more = ctx.more or m.group("play") is not None  # which result to play: the model looks
        return ["open " + quote(link)]

    if (m := _SEARCH.match(s)) is not None:
        if (q := m.group("web") or m.group("web2")) is not None:
            link = _search_link("https://www.google.com/search?q=", q)
        else:
            link = _search_link("https://www.youtube.com/results?search_query=", m.group("yt") or m.group("yt2"))
        return ["open " + quote(link)] if link else None

    if (m := _GOTO.match(s)) is not None and (link := _link(m.group(1)) or _site(m.group(1))) is not None:
        return _went_to(link, ctx)
    if (m := re.fullmatch(r"open\s+(?:up\s+)?(.+)", s, re.I)) is not None and (link := _site(m.group(1))) is not None:
        return _went_to(link, ctx)

    if ctx.site is not None and (m := _SEARCH_HERE.match(s)) is not None:
        q = m.group("q").strip()
        same_request = ctx.site_line is not None
        plays = m.group("play") is not None
        if plays and "youtube" not in ctx.site:
            return None
        if plays and not same_request:
            # Already on YouTube: what is asked for may be on the page in
            # front (it opened a second tab with a search while the video
            # was right there). The model looks first, and searches by
            # link only when it is not (live/guides.py).
            return None
        if _NOTHING_NAMED.fullmatch(q.rstrip(".!?")):
            return None  # "play a video for me": which one is not said, so it takes a look
        if _AND_THEN.search(q):
            return None  # "search for cats and play the first one": two things, cut elsewhere
        if not (same_request or plays or m.group("sure")) or _VAGUE.match(q) or re.search(r"\s(?:on|in)\s+\w+$", q):
            return None  # "find the settings button", "search for it", "... on Google": not ours to guess
        link = _search_link(SITE_SEARCH[ctx.site], q)
        if link is None:
            return None
        ctx.drop_site = same_request
        ctx.more = ctx.more or plays
        return ["open " + quote(link)]

    if (m := _QUIT.match(s)) is not None and mac:
        named = re.sub(r"^(?:a|an|my)\s+", "", m.group(1), flags=re.I)  # "close a ChatGPT app", as it is heard
        name = _app_name(_APP_WORD.sub("", named), ctx)
        if name is not None:
            ctx.app = name
            ctx.must_be_apps.append(name)
            return ["open " + quote(name), f"wait {OPEN_SETTLE_MS}", "press cmd+q"]
        return None

    if (m := _SWITCH.match(s)) is not None:
        rest = m.group(1)
        if (link := _link(rest)) is not None:
            return _went_to(link, ctx)
        explicit = bool(_APP_WORD.search(rest.rstrip(".!")))
        # "go to settings" may be a place in this app: only "go to the X app" names one.
        name = _app_name(rest, ctx) if explicit or not low.startswith("go") else None
        if name is not None:
            ctx.app = name
            return ["open " + quote(name)]
        # Not an app: "switch to the next tab" and the like are read below.

    # instant.py's own grammar: open, scroll, tabs, zoom, press, type, repeats.
    counted = _WORD_COUNT.sub(lambda m: str(_NUMBER[m.group(1).lower()]), s)
    intent = instant.match(counted, last_scroll=ctx.last_scroll, now=ctx.now, platform=ctx.platform, app=ctx.app)
    if intent is not None:
        try:
            lines = instant.plan(intent, ctx.width, ctx.height, ctx.pointer)
        except instant.InstantError:
            return None
        if intent.kind == "open" and instant_link(intent.text) is None:
            if not _is_name(intent.text):
                return None
            ctx.app = intent.text
        if intent.kind == "type" and _PRONOUN_TEXT.match(lines[0]):
            return None  # "type it again": what "it" is was said earlier
        # A scroll goes into the conversation the way the model is told to
        # write one, not as the pixels of this frame's middle.
        return [_SCROLL_AT.sub('scroll @"page" ', l) if intent.kind in ("scroll", "repeat") else l for l in lines]

    if (m := _CLICK.match(s)) is not None:
        name = _target(m.group(2) or m.group(3) or "")
        if name is None:
            return None
        if low.startswith(("press", "hit")) and _keyish(name):
            return None  # a key or chord said loosely ("press command T twice"), never a thing to click
        ctx.targets.append(name)
        ref = '@"' + name.replace('"', "'") + '"'
        if (m.group(1) or "").lower() == "double":
            return [f"double {ref}"]
        return [f"click {ref}" + (" right" if (m.group(1) or "").lower() == "right" else "")]
    return None


def _counted(s: str, ctx: _Ctx) -> list[str] | None:
    """One operation, perhaps with `twice` / `three times` after it."""
    s = s.strip().rstrip(".!").strip()
    m = _TIMES.search(s)
    if m is None:
        return _one(s, ctx)
    if m.group(1):
        n = 1
    elif m.group(2):
        n = 2
    elif m.group(3):
        n = 3
    else:
        word = m.group(4).lower()
        n = _NUMBER.get(word) or int(word)
    if not 1 <= n <= MAX_REPEAT:
        return None
    lines = _one(s[: m.start()], ctx)
    if lines is None:
        return _one(s, ctx)  # "type knock three times": the count is part of the operation
    if any(l.startswith(("open ", "type ")) for l in lines):
        return None  # only keys, scrolls and clicks repeat
    return lines * n


def _chain(s: str, ctx: _Ctx, depth: int) -> list[list[str]] | None:
    """The operations of `s` in order, cutting at connectives when the whole is not one."""
    saved = (ctx.app, list(ctx.targets), list(ctx.must_be_apps))
    lines = _counted(s, ctx)
    if lines is not None:
        return [lines]
    if depth >= MAX_CLAUSES:
        return None
    for cut in _CUT.finditer(s):
        ctx.app, ctx.targets, ctx.must_be_apps = saved[0], list(saved[1]), list(saved[2])
        head = _counted(s[: cut.start()], ctx)
        if head is None:
            continue
        if len(head) == 1 and (m := re.fullmatch(r'open "(https?://[^"]+)"', head[0])) and site_host(m.group(1)):
            # A site opened by its address ("open amazon.com"), however that was read.
            ctx.site, ctx.site_line = site_host(m.group(1)), head[0]
        tail = _chain(s[cut.end() :], ctx, depth + 1)
        if tail is not None:
            return [head, *tail]
    if depth == 1:
        # "Go to the Fireship channel and play the first video": the first
        # part opens a page, the rest takes a look at it. Do the first part
        # here and let the model go on, instead of leaving it all the work
        # of getting there.
        for cut in reversed(list(_CUT.finditer(s))):  # the longest beginning that can be read
            ctx.app, ctx.targets, ctx.must_be_apps = saved[0], list(saved[1]), list(saved[2])
            ctx.site = ctx.site_line = None
            ctx.drop_site = False
            head = _chain(s[: cut.start()], ctx, MAX_CLAUSES - 1) if cut.start() else None
            if head and head[-1][-1].startswith('open "http') and not ctx.targets:
                ctx.more = True
                return head
    ctx.app, ctx.targets, ctx.must_be_apps = saved[0], list(saved[1]), list(saved[2])
    return None


def plan(
    text: str,
    *,
    platform: str | None = None,
    app: str | None = None,
    width: int = 0,
    height: int = 0,
    pointer: tuple[int, int] | None = None,
    last_scroll: tuple[float, int, int] | None = None,
    now: float | None = None,
    site: str | None = None,
) -> Plan | None:
    """The act lines `text` asks for, or None (the model reads it).

    `site`: the host of a page Freefall opened a moment ago in the browser
    in front, when a search can be opened on it by link (SITE_SEARCH): a
    bare "search for X" is then a search there.

    `app` is the app input goes to (None: unknown): browser-only shortcuts
    match only when it is a known browser, as in instant.py. `width` and
    `height` are the newest frame's; without a frame nothing matches.
    """
    if not isinstance(text, str) or not text.strip() or len(text) > 400 or "\n" in text.strip():
        return None
    if is_stop(text):
        return Plan(stop=True)
    if width <= 0 or height <= 0:
        return None
    ctx = _Ctx(resolve_platform(platform), app, width, height, pointer, last_scroll, now)
    if site in SITE_SEARCH and instant.is_browser(app):
        ctx.site = site
    parts = _chain(_clean(text), ctx, 1)
    if parts is None:
        return None
    if ctx.drop_site and ctx.site_line is not None:
        # The site is where the search goes: its results page, in one tab.
        parts = [p for p in parts if p != [ctx.site_line]]
    lines: list[str] = []
    for i, part in enumerate(parts):
        link = part[-1].startswith(('open "http', 'open "mailto'))
        if link and lines and lines[-1] in ("press cmd+t", "press control+t"):
            lines.pop()  # "new tab and go to ...": the link opens in a tab of its own
        lines += part
        # Give an app just opened, or a page just asked for, a moment before
        # the next operation lands in it.
        if part[-1].startswith("open ") and i + 1 < len(parts):
            lines.append(f"wait {PAGE_SETTLE_MS if link else OPEN_SETTLE_MS}")
    if not lines or len(lines) > MAX_LINES:
        return None
    opened = False
    for line in lines:
        if opened and "@" in line and not line.startswith(("type ", "scroll ")):
            return None  # a click in an app or page this very request opens: it has to be seen first
        opened = opened or line.startswith("open ")
    system = any(line.startswith("press ") and line[6:] in SYSTEM_KEYS for line in lines)
    return Plan(lines=lines, targets=list(ctx.targets), system=system, apps=list(ctx.must_be_apps), more=ctx.more)
