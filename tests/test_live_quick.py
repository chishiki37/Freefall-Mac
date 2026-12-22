"""Live on a model you host: requests that need no model, one model call for
a finished request, a screen with every turn, a conversation that is kept.

Each test names a failure seen on a self-hosted run (Qwen3-Omni on vLLM-Omni,
speech transcribed on the Mac)."""

from __future__ import annotations

import array
import asyncio
import json
import math
import re
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import brain_host
import pytest
from PIL import Image

from freefall.audio import stt as stt_module
from freefall.commands import Command, parse_line
from freefall.config import Config
from freefall.live import local_omni, quick
from freefall.live.agent import TOOLS, live_prompt
from freefall.live.base import LiveEvent
from freefall.providers.base import ProviderError
from freefall.server.session import Session
from freefall.types import Frame

W, H = 1280, 800
ROOT = Path(__file__).resolve().parent.parent
AX = [
    dict(role="AXTextField", placeholder="Search", id="search-field", x=907, y=558, w=259, h=20),
    dict(role="AXButton", label="Search", id="search-button", x=1172, y=558, w=57, h=20),
    dict(role="AXButton", title="Reload this page", id="reload", x=90, y=50, w=24, h=24),
    dict(role="AXStaticText", title="Cheap flights to Tokyo", id="headline", x=200, y=200, w=300, h=30),
]


def tone(seconds, amp=0.3, rate=24000):
    return array.array(
        "h", (int(amp * 32767 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(int(seconds * rate)))
    ).tobytes()


def silence(seconds, rate=24000):
    return b"\0" * (int(seconds * rate) * 2)


def jpeg(w=W, h=H):
    b = BytesIO()
    Image.new("RGB", (w, h), "black").save(b, "JPEG")
    return b.getvalue()


def lines_of(text, app=None, **kw):
    p = quick.plan(text, platform=kw.pop("platform", "macos"), app=app, width=W, height=H, now=0.0, **kw)
    return None if p is None else p.lines


# ------------------------------------------------------------------ quick.py
@pytest.mark.parametrize(
    ("said", "app", "lines"),
    [
        # Chains: "freefall does one operation at a time".
        ("Open Safari and go to apple.com.", None, ['open "Safari"', "wait 700", 'open "https://apple.com"']),
        ("open safari, then go to youtube dot com", None, ['open "safari"', "wait 700", 'open "https://youtube.com"']),
        (
            "Switch to Notes, then select all and copy.",
            None,
            ['open "Notes"', "wait 700", "press cmd+a", "press cmd+c"],
        ),
        (
            "copy that and switch to TextEdit and paste",
            None,
            ["press cmd+c", 'open "TextEdit"', "wait 700", "press cmd+v"],
        ),
        ("type hello and press enter", None, ['type "hello"', "press return"]),
        ("new tab and go to github.com", "Safari", ['open "https://github.com"']),
        (
            "open safari and go to apple.com and scroll down",
            None,
            ['open "safari"', "wait 700", 'open "https://apple.com"', "wait 1500", 'scroll @"page" 0 360'],
        ),
        # A sentence that went on after a pause is a turn of its own.
        ("and then close this tab", "Safari", ["press cmd+w"]),
        # Repeats.
        ("Scroll down twice.", None, ['scroll @"page" 0 360', 'scroll @"page" 0 360']),
        ("press command T three times", None, ["press cmd+t"] * 3),
        ("volume up three times", None, ["press volumeup"] * 3),
        ("zoom in twice", None, ["press cmd+=", "press cmd+="]),
        # Mac operations: "freefall doesn't know how to perform a lot of the operations on mac".
        ("Close this tab", "Safari", ["press cmd+w"]),
        ("Hey Freefall, close the window please", None, ["press cmd+w"]),
        ("take a screenshot", None, ["press cmd+shift+3"]),
        ("full screen", None, ["press control+cmd+f"]),
        ("scroll to the top", None, ["press cmd+up"]),
        ("go to the bottom of the page", None, ["press cmd+down"]),
        ("save", None, ["press cmd+s"]),
        ("redo", None, ["press cmd+shift+z"]),
        ("mute", None, ["press mute"]),
        ("minimize this window", None, ["press cmd+m"]),
        ("quit Safari", None, ['open "Safari"', "wait 700", "press cmd+q"]),
        ("launch Spotify", None, ['open "Spotify"']),
        ("go to the Notes app", None, ['open "Notes"']),
        ("Open the Downloads folder.", None, ['open "~/Downloads"']),  # a folder, by path: never the app of that name
        ("reopen the closed tab", "Google Chrome", ["press cmd+shift+t"]),
        # The web without typing into an address bar (Return there asks the user).
        ("Google mechanical keyboards", None, ['open "https://www.google.com/search?q=mechanical%20keyboards"']),
        (
            "search youtube for lofi beats",
            None,
            ['open "https://www.youtube.com/results?search_query=lofi%20beats"'],
        ),
        ("go to en.wikipedia.org/wiki/Mac", None, ['open "https://en.wikipedia.org/wiki/mac"']),
        ("go to YouTube", None, ['open "https://www.youtube.com"']),
        ("open you tube", None, ['open "https://www.youtube.com"']),
        ("open Gmail and scroll down", None, ['open "https://mail.google.com"', "wait 1500", 'scroll @"page" 0 360']),
        # The way people ask.
        ("I want to go to apple.com", None, ['open "https://apple.com"']),
        ("let's open Notes", None, ['open "Notes"']),
        ("Go ahead and close this tab", "Safari", ["press cmd+w"]),
        # App names that are also ordinary words.
        ("switch to Mail", None, ['open "Mail"']),
        ("open Photo Booth", None, ['open "Photo Booth"']),
        ("open Image Capture", None, ['open "Image Capture"']),
        # Clicks by name.
        ("click the Search button", None, ['click @"Search button"']),
        ("double click Documents", None, ['double @"Documents"']),
        ("right click the Trash", None, ['click @"Trash" right']),
        ("hit the Send button", None, ['click @"Send button"']),
        # instant.py's own commands still read the same.
        ("scroll down two pages", None, ['scroll @"page" 0 1360']),
        ("go back", "Safari", ["press cmd+["]),
        ("undo that", None, ["press cmd+z"]),
    ],
)
def test_requests_that_need_no_model(said, app, lines):
    assert lines_of(said, app) == lines


@pytest.mark.parametrize(
    "said",
    [
        "open mail and reply to Anna",  # one part needs the model: the whole request is the model's
        "type salt and pepper",  # could be text, could be two things: never guessed
        "type a reply to Anna",
        "open amazon.com and search for headphones",
        "what's on my screen?",
        "click it",  # the pointer, or something said earlier
        "click the first one",
        "click Terms and Conditions",  # a name with "and" in it: the model reads it
        "go to settings",  # a place in this app, or the Settings app
        "open the first link",  # things on screen and states are no app names
        "switch to the other window",
        "switch to dark mode",
        "bring up the menu",
        "show me the weather",
        "type it again",  # what "it" is was said earlier
        "go to my inbox",
        "scroll down until you see the comments",
        "turn on dark mode",
        "make this bigger",
        "delete that",
        "",
        "press",
    ],
)
def test_anything_else_goes_to_the_model(said):
    assert lines_of(said) is None


def test_browser_shortcuts_need_a_browser_in_front_or_opened_in_the_same_breath():
    assert lines_of("new tab", "Finder") is None and lines_of("go back", None) is None
    assert lines_of("reopen the closed tab", "Finder") is None
    assert lines_of("new tab", "Safari") == ["press cmd+t"]
    assert lines_of("open Safari and new tab", "Finder") == ['open "Safari"', "wait 700", "press cmd+t"]


def test_other_systems_get_their_own_keys_or_the_model():
    assert lines_of("close this tab", platform="windows") == ["press control+w"]
    assert lines_of("scroll to the top", platform="linux") == ["press control+home"]
    assert lines_of("take a screenshot", platform="windows") is None  # no one key for it there
    assert lines_of("quit Safari", platform="windows") is None


def test_a_spoken_stop_is_a_stop_even_before_the_first_frame():
    for said in ("stop", "Stop.", "okay stop", "cancel that"):
        p = quick.plan(said, platform="macos")
        assert p is not None and p.stop and not p.lines
    assert quick.plan("open Safari", platform="macos") is None  # no frame: nothing else is read


def test_click_targets_are_listed_so_the_agent_can_require_them_on_screen():
    p = quick.plan("click the cheapest flight and scroll down", platform="macos", width=W, height=H)
    assert p.targets == ["cheapest flight"] and p.lines[0] == 'click @"cheapest flight"'
    # A key said loosely is never a thing to click.
    assert quick.plan("press the shift and command keys", platform="macos", width=W, height=H) is None


def test_every_quick_line_is_a_line_act_can_run():
    said = [
        "open Safari and go to apple.com and scroll down twice",
        "close this tab, then take a screenshot",
        "volume down twice and mute",
        "scroll to the top and zoom out",
        "type hello and press enter",
        "google what is a monad",
    ]
    for text in said:
        for line in lines_of(text, "Safari"):
            line = line.replace('@"page"', f"{W // 2} {H // 2}")
            assert isinstance(parse_line(line, width=W, height=H), Command), line


def test_a_long_chain_never_exceeds_one_act_call():
    assert lines_of(" and ".join(["scroll down ten times"] * 2)) is None  # 20 lines: the model's
    assert len(lines_of("scroll down ten times")) == 10


# ------------------------------------------------------------------ the prompt
def test_the_prompt_teaches_open_batching_and_keys_that_parse():
    for platform in ("macos", "windows", "linux"):
        text = live_prompt(platform)
        assert 'open "Safari"' in text and 'open "https://' in text and "one call" in text
        book = text[text.index("How to do things") :].split("\n\n")[0]
        keys = re.findall(r"((?:cmd|ctrl|control|alt|shift)\+[^\s,;]+|volumeup|volumedown|mute|f11)", book)
        keys = [k.rstrip(".") if k.endswith(".") and len(k.split("+")[-1]) > 1 else k for k in keys]
        assert len(keys) > 12
        for key in keys:
            assert isinstance(parse_line(f"press {key}", width=W, height=H), Command), (platform, key)
    assert "cmd" not in live_prompt("windows").split("How to do things")[1]


def test_the_examples_a_local_model_learns_from_are_calls_act_can_run():
    examples = local_omni.ACT_NOW.replace("MOD", "cmd").split("Examples")[1]
    calls = [json.loads(m.group(1)) for m in re.finditer(r"-> (\{.*?\})(?:\s|$)", examples)]
    assert len(calls) >= 5 and any("done" not in c for c in calls) and any(c.get("done") is True for c in calls)
    assert any(len(c["lines"]) >= 3 for c in calls)  # more than one step in one call
    for call in calls:
        for line in call["lines"]:
            line = re.sub(r'@"[^"]+"', "640 400", line)
            assert isinstance(parse_line(line, width=W, height=H), Command), line


def test_the_probe_script_carries_the_prompt_and_tools_live_sends():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import sync_probe_prompt

        want = sync_probe_prompt.current()
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    code = "import json,runpy,sys; sys.argv=['p']; m=runpy.run_path(sys.argv[1] if 0 else 'scripts/probe_server.py', run_name='probe'); print(json.dumps([m['SYSTEM'], m['TOOLS']]))"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    system, tools = json.loads(out)
    assert system == want["prompt"], "run scripts/sync_probe_prompt.py"
    assert tools == want["tools"], "run scripts/sync_probe_prompt.py"
    assert "done" in tools[0]["function"]["parameters"]["properties"]


# ------------------------------------------------------------------ the backend alone
class _Chat:
    """Stands in for the Chat Completions stream: one list of chunks (or an error) per request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.payloads = []
        self.gate = None

    async def stream(self, url, *, headers, payload, base_url=""):
        self.payloads.append(json.loads(json.dumps(payload)))
        if self.gate is not None:
            await self.gate.wait()
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        for chunk in reply:
            yield chunk


class _Heard:
    def __init__(self, *texts):
        self.texts = list(texts)

    async def transcribe(self, pcm, rate):
        return self.texts.pop(0)


def said(text):
    return [{"choices": [{"delta": {"content": text}}]}]


def act(lines, done=None, call_id="c1", name="act"):
    args = {"lines": lines} if name == "act" else lines
    if done is not None:
        args["done"] = done
    call = {"index": 0, "id": call_id, "function": {"name": name, "arguments": json.dumps(args)}}
    return [{"choices": [{"delta": {"tool_calls": [call]}}]}]


def backend(monkeypatch, *replies, heard=(), tools=True):
    chat = _Chat(*replies)
    monkeypatch.setattr(local_omni, "sse_json", chat.stream)
    b = local_omni.LocalOmniBackend("qwen3-omni", silence_ms=300)
    b._system = "sys"
    if tools:
        b._tools = [{"type": "function", "function": {"name": "act", "description": "", "parameters": {}}}]
    b._stt = _Heard(*heard)
    return b, chat


async def speak(b):
    await b.send_audio(tone(0.5), 24000)
    await b.send_audio(silence(0.6), 24000)


async def settle(b):
    while b._reply is not None and not b._reply.done():
        await b._reply


def drain(b):
    out = []
    while not b._q.empty():
        out.append(b._q.get_nowait())
    return out


def text_of(msg):
    return local_omni._text_of(msg)


def screens(payload):
    return [
        i
        for i, m in enumerate(payload["messages"])
        for p in (m["content"] if isinstance(m["content"], list) else [])
        if p["type"] == "image_url"
    ]


def test_a_quick_request_runs_with_no_model_call_and_stays_in_the_conversation(monkeypatch):
    """Slower than it should be, and one operation at a time: "open Safari and
    go to apple.com" cost three model calls. Now none."""

    async def run():
        b, chat = backend(monkeypatch, said("It is Apple's home page."), heard=["open Safari", "what is this?"])
        asked = []

        async def quick_hook(text):
            asked.append(text)
            return ['open "Safari"'] if text == "open Safari" else None

        b.bind(quick=quick_hook)
        await b.send_frame(Frame(jpeg(), W, H, 0))
        await speak(b)
        events = drain(b)
        calls = [e for e in events if e.kind == "tool_call"]
        assert len(calls) == 1 and calls[0].name == "act" and calls[0].args == {"lines": ['open "Safari"']}
        assert events[-1] == LiveEvent("turn_complete") and chat.payloads == []
        await b.send_tool_result(calls[0].call_id, "act", {"ok": True, "done": ['open "Safari" (ok)']})
        await settle(b)
        assert chat.payloads == [] and b.quick_turns == 1  # it ran: nobody is asked to look at it
        await speak(b)
        await settle(b)
        return asked, chat.payloads

    asked, payloads = asyncio.run(run())
    assert asked == ["open Safari", "what is this?"] and len(payloads) == 1
    roles = [m["role"] for m in payloads[0]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user"]
    kept = payloads[0]["messages"][2]["tool_calls"][0]["function"]
    assert kept["name"] == "act" and json.loads(kept["arguments"])["lines"] == ['open "Safari"']
    assert json.loads(payloads[0]["messages"][3]["content"]) == {"ok": True, "lines_run": 1}


def test_a_quick_request_that_fails_goes_to_the_model_with_the_screen(monkeypatch):
    async def run():
        b, chat = backend(monkeypatch, said("I cannot find it."), heard=["click the Send button"])

        async def quick_hook(text):
            return ['click @"Send button"']

        b.bind(quick=quick_hook)
        await b.send_frame(Frame(jpeg(), W, H, 0))
        await speak(b)
        call = next(e for e in drain(b) if e.kind == "tool_call")
        await b.send_tool_result(
            call.call_id, "act", {"ok": False, "done": [], "error": "could not find 'Send button'"}
        )
        await settle(b)
        return chat.payloads

    payloads = asyncio.run(run())
    assert len(payloads) == 1
    last = payloads[0]["messages"][-1]
    assert text_of(last).startswith(local_omni.AFTER_FAILED) and "'click the Send button'" in text_of(last)
    assert screens(payloads[0]) == [len(payloads[0]["messages"]) - 1]
    assert payloads[0]["temperature"] > 0.2  # a second try should not be the same words again


def test_done_ends_the_request_with_one_model_call(monkeypatch):
    """Two model calls per action, 2 to 5 seconds each: the second only looked
    at a result nobody asked about."""

    async def run():
        b, chat = backend(monkeypatch, act(["press cmd+t"], done=True), heard=["a new tab please"])
        await b.send_frame(Frame(jpeg(), W, H, 0))
        await speak(b)
        await settle(b)
        call = next(e for e in drain(b) if e.kind == "tool_call")
        assert call.args == {"lines": ["press cmd+t"]}  # `done` is the backend's own: act never sees it
        await b.send_tool_result("c1", "act", {"ok": True, "done": ["press cmd+t (ok)"]})
        await settle(b)
        return len(chat.payloads), b.model_calls

    assert asyncio.run(run()) == (1, 1)


@pytest.mark.parametrize(
    ("first", "result", "note"),
    [
        (act(["press cmd+t"]), {"ok": True, "done": ["press cmd+t (ok)"]}, local_omni.AFTER_OK),
        (act(["press cmd+t"], done=False), {"ok": True, "done": ["press cmd+t (ok)"]}, local_omni.AFTER_OK),
        # done, but a line did not run: the model has to know.
        (
            act(["click @'x'"], done=True),
            {"ok": False, "done": [], "error": "could not find 'x'"},
            local_omni.AFTER_FAILED,
        ),
        # A find wants its answer read, whatever an act beside it says.
        (act({"target": "x"}, name="find"), {"ok": True, "found": True, "ref": "t1"}, local_omni.AFTER_OK),
    ],
)
def test_without_done_or_after_a_failure_the_model_looks_and_goes_on(monkeypatch, first, result, note):
    """One operation at a time: after the first step the model was told only
    "The screen after the action." and answered "Done."."""

    async def run():
        b, chat = backend(monkeypatch, first, said("ok"), heard=["do the thing"])
        await b.send_frame(Frame(jpeg(), W, H, 0))
        await speak(b)
        await settle(b)
        name = next(e for e in drain(b) if e.kind == "tool_call").name
        await b.send_tool_result("c1", name, result)
        await settle(b)
        return chat.payloads

    payloads = asyncio.run(run())
    assert len(payloads) == 2
    last = text_of(payloads[1]["messages"][-1])
    assert last.startswith(note) and "'do the thing'" in last
    if note == local_omni.AFTER_OK:
        assert "remaining steps" in last


def test_every_turn_has_a_screen_even_when_the_screen_did_not_change(monkeypatch):
    """Does not understand what to do: the frame went with one message and
    was gone; a second request on the same screen was sent with no picture."""

    async def run():
        b, chat = backend(monkeypatch, said("one"), said("two"), heard=["what is this", "and that"])
        await b.send_frame(Frame(jpeg(), W, H, 0))
        for _ in range(2):  # no new frame before the second turn: nothing on screen changed
            await speak(b)
            await settle(b)
        return chat.payloads

    payloads = asyncio.run(run())
    assert [len(screens(p)) for p in payloads] == [1, 1]
    assert screens(payloads[1]) == [len(payloads[1]["messages"]) - 1]


def test_the_agents_screen_is_asked_for_and_after_an_action_one_taken_after_it(monkeypatch):
    async def run():
        b, chat = backend(monkeypatch, act(["press cmd+t"]), said("ok"), heard=["new tab"])
        asked = []

        async def screen(after_action):
            asked.append(after_action)
            return Frame(jpeg(64, 64), 64, 64, 5.0 if after_action else 1.0)

        b.bind(screen=screen, context=lambda: "front app: Safari")
        await speak(b)
        await settle(b)
        drain(b)
        await b.send_tool_result("c1", "act", {"ok": True, "done": ["press cmd+t (ok)"]})
        await settle(b)
        return asked, chat.payloads

    asked, payloads = asyncio.run(run())
    assert asked == [False, True]
    assert all(len(screens(p)) == 1 for p in payloads)
    # What a screenshot does not say goes with the words, marked as Freefall's.
    assert text_of(payloads[0]["messages"][-1]) == "new tab\n[Freefall] front app: Safari"


def test_a_sentence_with_a_pause_in_it_is_read_as_one_request(monkeypatch):
    """ "Open Safari ... and go to apple.com" reached the model as two requests."""

    class Slow(_Heard):
        async def transcribe(self, pcm, rate):
            await gate.wait()
            return self.texts.pop(0)

    async def run():
        b, chat = backend(monkeypatch, said("unused"))
        b._stt = Slow("Open Safari", "and go to apple.com")
        seen = []

        async def quick_hook(text):
            seen.append(text)
            return ["wait 1"]

        b.bind(quick=quick_hook)
        first = asyncio.ensure_future(speak(b))  # transcription of the first half is still running...
        await asyncio.sleep(0)
        b._speaking = True  # ...when the user goes on
        gate.set()
        await first
        b._speaking = False
        await speak(b)
        return seen, chat.payloads, [e.text for e in drain(b) if e.kind == "transcript_in"]

    gate = asyncio.Event()
    seen, payloads, heard = asyncio.run(run())
    assert seen == ["Open Safari and go to apple.com"] and payloads == []
    assert heard == ["Open Safari and go to apple.com"]


def test_a_noise_that_cut_a_reply_gets_the_reply_asked_for_again(monkeypatch):
    """A cough or a door while the model was answering cancelled the reply
    for good: the request died without a word."""

    async def run():
        b, chat = backend(monkeypatch, said("Here it is."), heard=["open the report", ""])
        chat.gate = asyncio.Event()
        await speak(b)
        await asyncio.sleep(0)
        await b.send_audio(tone(0.5), 24000)  # a noise: the reply is cancelled
        assert LiveEvent("interrupted") in drain(b)
        chat.gate.set()
        await b.send_audio(silence(0.6), 24000)  # ... and it had no words in it
        await settle(b)
        return chat.payloads, drain(b), b._history

    payloads, events, history = asyncio.run(run())
    assert len(payloads) == 2 and payloads[0]["messages"] == payloads[1]["messages"]
    assert "".join(e.text for e in events if e.kind == "transcript_out") == "Here it is."
    assert [m["role"] for m in history] == ["user", "assistant"]


def test_results_that_arrive_while_the_user_makes_a_noise_still_get_their_look(monkeypatch):
    async def run():
        b, chat = backend(monkeypatch, act(["press cmd+t"]), said("ok"), heard=["new tab", ""])
        await speak(b)
        await settle(b)
        drain(b)
        await b.send_audio(tone(0.5), 24000)  # a noise while the action runs
        await b.send_tool_result("c1", "act", {"ok": True, "done": ["press cmd+t (ok)"]})
        assert len(chat.payloads) == 1  # not while the user may be saying something
        await b.send_audio(silence(0.6), 24000)
        await settle(b)
        return chat.payloads

    payloads = asyncio.run(run())
    assert len(payloads) == 2 and [m["role"] for m in payloads[1]["messages"]][-2:] == ["tool", "user"]


def test_a_promise_without_a_call_is_asked_once_for_the_call(monkeypatch):
    """Says "I'll open Safari." and nothing happens."""

    async def run():
        b, chat = backend(
            monkeypatch, said("Sure, I'll open Safari."), said("Opening it now."), heard=["open my browser"]
        )
        await speak(b)
        await settle(b)
        return chat.payloads, drain(b)

    payloads, events = asyncio.run(run())
    assert len(payloads) == 2  # asked once more, not for ever
    assert text_of(payloads[1]["messages"][-1]) == local_omni.NUDGE
    assert [e.kind for e in events].count("turn_complete") == 1


@pytest.mark.parametrize(
    ("asked", "answer"),
    [
        ("what does this page say?", "Let me read it: it is about flights."),  # a question: words are the answer
        ("open my browser", "Which browser do you use?"),  # no promise
    ],
)
def test_an_answer_is_not_mistaken_for_a_promise(monkeypatch, asked, answer):
    async def run():
        b, chat = backend(monkeypatch, said(answer), heard=[asked])
        await speak(b)
        await settle(b)
        return len(chat.payloads)

    assert asyncio.run(run()) == 1


def test_act_lines_written_as_the_reply_run_as_the_call_they_meant(monkeypatch):
    async def run():
        b, chat = backend(monkeypatch, said('open "Safari"\npress cmd+t'), heard=["safari, new tab"])
        await speak(b)
        await settle(b)
        return [e for e in drain(b) if e.kind == "tool_call"], b._history[-1]

    calls, last = asyncio.run(run())
    assert len(calls) == 1 and calls[0].name == "act" and calls[0].args == {"lines": ['open "Safari"', "press cmd+t"]}
    assert last["tool_calls"][0]["id"] == calls[0].call_id and last["content"] is None
    # A sentence that merely starts with a verb is a sentence.
    assert local_omni._plain_lines("Press the button to continue.") == []
    assert local_omni._plain_lines("open Safari") == []


def test_a_model_going_in_circles_is_stopped_and_the_user_told(monkeypatch):
    async def run():
        replies = [act(['click @"x"'], call_id=f"c{i}") for i in range(local_omni.MAX_STEPS)]
        b, chat = backend(monkeypatch, *replies, heard=["click x"])
        await speak(b)
        for i in range(local_omni.MAX_STEPS):
            await settle(b)
            await b.send_tool_result(f"c{i}", "act", {"ok": False, "done": [], "error": "could not find 'x'"})
        await settle(b)
        return len(chat.payloads), drain(b)

    n, events = asyncio.run(run())
    assert n == local_omni.MAX_STEPS
    assert [e.text for e in events if e.kind == "transcript_out"][-1] == local_omni.TOO_MANY_STEPS
    assert events[-1] == LiveEvent("turn_complete")


# ------------------------------------------------------------------ the conversation
def _turn(i):
    call = {
        "id": f"c{i}",
        "type": "function",
        "function": {"name": "act", "arguments": json.dumps({"lines": [f"press f{i}"]})},
    }
    return [
        {"role": "user", "content": [{"type": "text", "text": f"request {i}\n[Freefall] front app: Safari"}]},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": f"c{i}", "content": '{"ok": true, "lines_run": 1}'},
        {"role": "user", "content": [{"type": "text", "text": local_omni.AFTER_OK}]},
        {"role": "assistant", "content": f"Done {i}."},
    ]


def test_old_turns_are_folded_into_what_was_asked_and_done_not_dropped(monkeypatch):
    """Does not retain the conversation: past 48 messages the older half was
    cut away, about five requests back."""

    async def run():
        b, chat = backend(monkeypatch, said("ok"), heard=["and now?"])
        for i in range(1, 14):
            for m in _turn(i):
                b._add(m)
        assert len(b._history) <= local_omni.MAX_MESSAGES
        assert local_omni._is_request(b._history[0])  # never starts at a tool result or one of Freefall's notes
        await speak(b)
        await settle(b)
        return chat.payloads[0]["messages"], b._earlier

    messages, earlier = asyncio.run(run())
    system = messages[0]["content"]
    assert "Earlier in this conversation" in system
    assert earlier[0] == "- user: 'request 1' -> you ran: press f1"  # the words, not Freefall's note after them
    kept = [text_of(m) for m in messages if m["role"] == "user"]
    first_kept = int(re.search(r"request (\d+)", next(t for t in kept if t.startswith("request"))).group(1))
    assert len(earlier) == first_kept - 1  # every request is either folded or still there in full


def test_a_long_history_is_cut_by_size_too(monkeypatch):
    b, _ = backend(monkeypatch)
    for i in range(12):
        b._add({"role": "user", "content": f"request {i} " + "x" * 2000})
        b._add({"role": "assistant", "content": "ok"})
    assert local_omni._size(b._history) <= local_omni.MAX_CHARS and len(b._history) < 24
    assert b._history[0]["role"] == "user" and b._earlier


def test_a_history_the_server_refuses_as_too_long_is_shortened_and_asked_again(monkeypatch):
    """One action works, then no replies at all: every later call failed the same way."""

    async def run():
        too_long = ProviderError(
            "HTTP 400: This model's maximum context length is 12288 tokens. However, you requested 12900", status=400
        )
        b, chat = backend(monkeypatch, too_long, said("ok"), heard=["and now?"])
        for i in range(1, 6):
            for m in _turn(i):
                b._add(m)
        await speak(b)
        await settle(b)
        return chat.payloads, drain(b), b._earlier

    payloads, events, earlier = asyncio.run(run())
    assert len(payloads) == 2 and len(payloads[1]["messages"]) < len(payloads[0]["messages"])
    assert earlier and not [e for e in events if e.kind == "error"]
    assert text_of(payloads[1]["messages"][-1]).startswith("and now?")


def test_another_error_is_reported_and_not_retried(monkeypatch):
    async def run():
        b, chat = backend(monkeypatch, ProviderError("HTTP 400: bad tool schema", status=400), heard=["hello"])
        await speak(b)
        await settle(b)
        return len(chat.payloads), [e.kind for e in drain(b)]

    n, kinds = asyncio.run(run())
    assert n == 1 and kinds[-2:] == ["error", "turn_complete"]


def test_the_conversation_outlives_a_session_only_when_asked_to_and_only_for_a_while(monkeypatch):
    """Turning Live off and on, or the brain reconnecting, started from nothing."""

    async def loaded(*a, **k):
        return {}

    monkeypatch.setattr(local_omni, "post_json", loaded)
    monkeypatch.setattr(local_omni, "_MEMORY", {})
    clock = [1000.0]
    monkeypatch.setattr(local_omni.time, "monotonic", lambda: clock[0])

    async def session(memory_s, turns=()):
        b = local_omni.LocalOmniBackend("qwen3-omni", memory_s=memory_s)
        await b.connect("sys", TOOLS)
        seen = list(b._history)
        for i in turns:
            for m in _turn(i):
                b._add(m)
        await b.close()
        return seen

    async def run():
        assert await session(1800, turns=[1]) == []
        clock[0] += 60
        again = await session(1800, turns=[2])
        assert [text_of(m).split("\n")[0] for m in again if local_omni._is_request(m)] == ["request 1"]
        clock[0] += 1801
        assert await session(1800, turns=[3]) == []  # too long ago: a new conversation
        assert await session(0) == []  # and never when it is switched off
        return local_omni._MEMORY

    assert asyncio.run(run()) == {}  # a session with memory off took the kept one away and left none


def test_a_kept_conversation_never_ends_on_a_call_without_its_answer(monkeypatch):
    async def loaded(*a, **k):
        return {}

    monkeypatch.setattr(local_omni, "post_json", loaded)
    monkeypatch.setattr(local_omni, "_MEMORY", {})

    async def run():
        b, chat = backend(monkeypatch, act(["wait 9000"]), heard=["wait a bit"])
        b.memory_s = 600
        await speak(b)
        await settle(b)
        await b.close()  # Live switched off while the call was running
        kept = local_omni._MEMORY[b._memory_key()][1]
        return [m["role"] for m in kept], kept[-1]

    roles, last = asyncio.run(run())
    assert roles == ["user", "assistant", "tool"] and last["tool_call_id"] == "c1"


def test_tool_results_are_kept_short():
    full = {"ok": True, "done": ["click 512 300 (ok)", 'type "hello" (ok)', "press return (ok)"]}
    assert local_omni._brief(full) == {"ok": True, "lines_run": 3}
    failed = {
        "ok": False,
        "done": ["click 5 5 (ok)", "press return (denied: not confirmed)"],
        "error": "press return (denied: not confirmed)",
    }
    assert local_omni._brief(failed) == {"ok": False, "error": "press return (denied: not confirmed)", "lines_run": 1}
    assert local_omni._brief({"ok": True, "found": True, "ref": "t1"}) == {"ok": True, "found": True, "ref": "t1"}


def test_connect_adds_done_to_act_only_and_leaves_the_shared_tools_alone(monkeypatch):
    async def loaded(*a, **k):
        return {}

    monkeypatch.setattr(local_omni, "post_json", loaded)

    async def run():
        b = local_omni.LocalOmniBackend("qwen3-omni")
        b.bind(platform="windows")
        await b.connect(live_prompt("windows"), TOOLS)
        return b

    b = asyncio.run(run())
    props = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in b._tools}
    assert "done" in props["act"] and all("done" not in v for k, v in props.items() if k != "act")
    assert "done" not in TOOLS[0].parameters["properties"]
    assert "press ctrl+w" in b._system and "MOD" not in b._system and "cmd+w" not in b._system


# ------------------------------------------------------------------ the whole way through
class _Model:
    def __init__(self):
        self.replies, self.payloads = [], []

    async def stream(self, url, *, headers, payload, base_url=""):
        self.payloads.append(json.loads(json.dumps(payload)))
        for chunk in self.replies.pop(0):
            yield chunk


async def _live(monkeypatch, **cfg_kw):
    brain_host.as_brain_host(monkeypatch, "macos")
    heard, model = _Heard(), _Model()

    async def loaded(*a, **k):
        return {}

    monkeypatch.setattr(local_omni, "sse_json", model.stream)
    monkeypatch.setattr(local_omni, "post_json", loaded)
    monkeypatch.setattr(local_omni, "_MEMORY", {})
    monkeypatch.setattr(stt_module, "make_stt", lambda spec, cfg: heard)
    cfg = Config(
        provider="fake:scripted", decider="local", grounder="", live_provider="local-omni:qwen", stt="parakeet:v3"
    )
    cfg.local_omni_hears = "stt"
    for k, v in cfg_kw.items():
        setattr(cfg, k, v)
    s = Session(cfg)
    s.capabilities = {"ax.query"}
    s.platform = "macos"
    s.state["frontmost_app"] = "Safari"
    s.ring.push(Frame(jpeg(), W, H, s.clock.now()))

    async def ax_query():
        return AX

    s.ax_query = ax_query
    await s.live_start()
    return s, heard, model


async def _utter(s, heard, text):
    a, b = s.live, s.live.backend
    heard.texts.append(text)
    a.metrics.tool_calls.clear()
    a.feed_audio(tone(0.5))
    a.feed_audio(silence(0.7))
    for _ in range(400):
        await asyncio.sleep(0.01)
        if not heard.texts and a.audio_q.empty() and not b._busy() and not a.tasks and not b._turning:
            break
    return [(c["name"], c["args"].get("lines"), c["ok"]) for c in a.metrics.tool_calls]


def test_spoken_requests_end_to_end_through_the_session_and_its_safety_gate(monkeypatch):
    async def run():
        s, heard, model = await _live(monkeypatch)
        try:
            out = {}
            out["chain"] = await _utter(s, heard, "Open Safari and go to apple.com.")
            out["scroll"] = await _utter(s, heard, "scroll down twice")
            out["click"] = await _utter(s, heard, "click the Search button")
            assert model.payloads == []  # three requests, no model call
            # Needs looking: the name is on no control (only in a headline), so the model gets it.
            model.replies.append(act(['click @"search field"', 'type "tokyo"'], done=True))
            out["model"] = await _utter(s, heard, "click the cheapest flight")
            assert len(model.payloads) == 1
            first = model.payloads[0]["messages"]
            out["stop"] = await _utter(s, heard, "stop")
            assert len(model.payloads) == 1 and s.live.heard_stop
            return out, first, s.live.backend._history
        finally:
            await s.live_stop()

    out, first, history = asyncio.run(run())
    assert out["chain"] == [("act", ['open "Safari"', "wait 700", 'open "https://apple.com"'], True)]
    # "scroll down" from a model you host was mended to the frame's middle and then refused as raw coordinates.
    assert out["scroll"] == [("act", ['scroll @"page" 0 360', 'scroll @"page" 0 360'], True)]
    assert out["click"] == [("act", ['click @"Search button"'], True)]
    assert out["model"] == [("act", ['click @"search field"', 'type "tokyo"'], True)]
    assert out["stop"] == []
    # The model's first call sees the three requests it never handled, as its own earlier calls.
    # ... each followed by the one line the user was told once it ran.
    assert [m["role"] for m in first] == ["system"] + ["user", "assistant", "tool", "assistant"] * 3 + ["user"]
    assert first[4]["content"].startswith("Dry run, nothing really ran: open ")
    assert text_of(first[-1]).startswith("click the cheapest flight\n[Freefall] front app: Safari")
    assert "dry-run" in text_of(first[-1]) and screens({"messages": first}) == [len(first) - 1]
    assert [text_of(m) for m in history[-2:]][1] == "Stopped."


def test_quick_can_be_switched_off(monkeypatch):
    async def run():
        s, heard, model = await _live(monkeypatch, live_quick=False)
        try:
            model.replies.append(act(['open "Safari"'], done=True))
            return await _utter(s, heard, "open Safari"), len(model.payloads)
        finally:
            await s.live_stop()

    assert asyncio.run(run()) == ([("act", ['open "Safari"'], True)], 1)


def test_scrolling_the_window_needs_no_element_but_other_raw_points_still_do(monkeypatch):
    async def run():
        s, heard, model = await _live(monkeypatch)
        try:
            a = s.live
            ok = [
                await a._resolve_line(line)
                for line in ('scroll @"page" 0 600', "scroll 640 400 0 360", 'scroll @"the window" 0 -300')
            ]
            bad = [await a._resolve_line(line) for line in ("scroll 100 100 0 360", "click 640 400")]
            # What a model you host writes for "scroll down" now runs.
            ran = await a.tool_act(["scroll down", 'scroll @"page" down a page'])
            return ok, bad, ran
        finally:
            await s.live_stop()

    ok, bad, ran = asyncio.run(run())
    assert [r for r, _ in ok] == ["scroll 640 400 0 600", "scroll 640 400 0 360", "scroll 640 400 0 -300"]
    assert all(r is None and "raw coordinates" in e for r, e in bad)
    assert ran["ok"] is True and len(ran["done"]) == 2


def test_a_target_that_is_not_found_comes_back_with_the_names_that_are_there(monkeypatch):
    """Names a target too vaguely to find ("browser window") and tries again blind."""

    async def run():
        s, heard, model = await _live(monkeypatch)
        try:
            s.live.resolver.chooser = None
            return await s.live.tool_act(['click @"browser window"'])
        finally:
            await s.live_stop()

    out = asyncio.run(run())
    assert out["ok"] is False and out["error"].startswith("could not find 'browser window' on screen")
    assert 'button "Search"' in out["error"] and 'textfield "Search"' in out["error"]
    assert "Cheap flights" not in out["error"]  # controls, not the page's text
