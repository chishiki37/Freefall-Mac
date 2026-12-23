"""Three things from a recorded Live session on a model you host:

1. a task that showed as running, its timer counting, and that neither Stop
   nor switching Live off could end;
2. a click that landed outside the browser and brought another app (showing a
   Run button) to the front;
3. a written reply cut off after four lines of the companion's bubble.
"""

from __future__ import annotations

import asyncio
import json
from io import BytesIO

import brain_host
import pytest
from PIL import Image

from freefall.audio import stt as stt_module
from freefall.config import Config
from freefall.live import local_omni, quick
from freefall.live.agent import BUBBLE_MAX, CARD_CHARS, LOOK_FIRST, live_prompt, live_tools
from freefall.server.session import Session
from freefall.types import Frame

W, H = 1280, 800
# Chrome's window does not cover the screen: a strip on the left shows the app behind it.
CHROME = [40, 30, 1200, 740]
AX = [
    dict(role="AXTextField", placeholder="Search", id="search-field", x=407, y=58, w=259, h=20),
    dict(role="AXButton", label="Search", id="search-button", x=672, y=58, w=57, h=20),
    # An element the app reports left of its own window (content scrolled out of view).
    dict(role="AXLink", title="Hidden sidebar entry", id="hidden", x=-200, y=300, w=220, h=20),
    dict(role="AXMenuItem", title="Save As", id="save-as", x=4, y=40, w=30, h=18, layer="menu"),
]


def jpeg(w=W, h=H):
    b = BytesIO()
    Image.new("RGB", (w, h), "black").save(b, "JPEG")
    return b.getvalue()


class _Model:
    def __init__(self):
        self.replies, self.payloads = [], []

    async def stream(self, url, *, headers, payload, base_url=""):
        self.payloads.append(json.loads(json.dumps(payload)))
        for chunk in self.replies.pop(0):
            yield chunk


class _Heard:
    def __init__(self):
        self.texts = []

    async def transcribe(self, pcm, rate):
        return self.texts.pop(0)


class _Grounder:
    """A click model: says where it thinks the target is, right or wrong."""

    race = True
    name = "minicpm:test"

    def __init__(self, point):
        self.point, self.asked = point, []

    async def locate(self, target, frame):
        self.asked.append(target)
        return self.point


def said(text):
    return [{"choices": [{"delta": {"content": text}}]}]


def act(lines, done=None, call_id="c1"):
    args = {"lines": lines}
    if done is not None:
        args["done"] = done
    call = {"index": 0, "id": call_id, "function": {"name": "act", "arguments": json.dumps(args)}}
    return [{"choices": [{"delta": {"tool_calls": [call]}}]}]


async def live(monkeypatch, *, windows=CHROME, capabilities=("ax.query", "draw"), **cfg_kw):
    """A real Session with Live on local-omni (speech transcribed here), dry-run."""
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
    s.capabilities = set(capabilities)
    s.platform = "macos"
    s.state["frontmost_app"] = "Google Chrome"
    s.ring.push(Frame(jpeg(), W, H, s.clock.now()))

    async def ax_query():
        s.ax_windows = [list(windows)] if windows else []
        s.ax_frame = [W, H]
        return AX

    s.ax_query = ax_query
    await s.live_start()
    s.live.resolver.chooser = None  # no choice question: straight to the click model
    return s, heard, model


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ 1. the task that would not stop
def test_a_task_the_live_model_adds_is_for_later_and_never_shows_as_running(monkeypatch):
    """`task add` ("note a task for later") became the active task when none
    was: the app showed it under Now with a timer, and nothing worked on it."""

    async def go():
        s, _, _ = await live(monkeypatch, live_delegate="on")
        try:
            out = await s.live.tool_task("add", "play a video")
            return out, s.tasks.active(), s.tasks.get(out["task_id"]).status
        finally:
            await s.live_stop()

    out, active, status = run(go())
    assert out["ok"] and active is None and status == "queued"


def test_stop_ends_a_task_that_shows_as_running_though_nothing_runs_it(monkeypatch):
    async def go():
        s, _, _ = await live(monkeypatch)
        try:
            orphan = s.tasks.add("play a video")  # active: none was (how an older brain left it)
            assert orphan.status == "active" and s.current is None and s.job is None
            await s.stop()
            return s.tasks.active(), s.describe(s.tasks.get(orphan.id))["state"]
        finally:
            await s.live_stop()

    active, state = run(go())
    assert active is None and state == "stopped"  # the app ends its timer on "stopped"


def test_switching_live_off_ends_what_live_started_and_nothing_else(monkeypatch):
    """Live off left a delegated planner job acting, with the timer counting."""

    async def go(own: bool):
        s, _, _ = await live(monkeypatch, live_delegate="on")
        t = s.tasks.add("find the cheapest flight", activate=True)
        s.current = t.id
        s.job = asyncio.create_task(asyncio.sleep(60))
        if own:
            s.live.own_tasks.add(t.id)
        await s.live_stop()
        await asyncio.sleep(0)
        ended = s.job.cancelled() or s.job.done()
        if not ended:
            s.job.cancel()
        return ended, s.tasks.active() is None

    assert run(go(own=True)) == (True, True)
    assert run(go(own=False)) == (False, False)  # a request the user typed goes on


def test_a_model_you_host_gets_no_task_tool_unless_asked_for(monkeypatch):
    """The planner would run on the same model and write raw pixel coordinates."""

    async def go(**cfg):
        s, _, _ = await live(monkeypatch, **cfg)
        try:
            b = s.live.backend
            names = [t["function"]["name"] for t in b._tools]
            return names, "task(op" in b._system, await s.live.tool_task("delegate", "book a flight")
        finally:
            await s.live_stop()

    names, in_prompt, refused = run(go())
    assert "task" not in names and names[0] == "act" and not in_prompt
    assert refused["ok"] is False and "act" in refused["error"]
    names, in_prompt, _ = run(go(live_delegate="on"))
    assert "task" in names and in_prompt
    # A hosted realtime model keeps it by default.
    assert "task(op" in live_prompt("macos") and "task(op" not in live_prompt("macos", delegate=False)
    assert [t.name for t in live_tools()][-1] == "task" and "task" not in [t.name for t in live_tools(delegate=False)]


def test_a_job_the_user_stopped_is_not_announced_as_something_to_answer(monkeypatch):
    """Told "the delegated task ended (stopped)", the model started it again."""

    async def go():
        s, _, model = await live(monkeypatch, live_delegate="on")
        try:
            t = s.tasks.add("book a flight", activate=True)
            s.stopped.add(t.id)
            s.tasks.done(t.id)
            await s.live._watch_delegate(t.id)
            return len(model.payloads), list(s.live.backend._notes)
        finally:
            await s.live_stop()

    calls, notes = run(go())
    assert calls == 0 and len(notes) == 1 and "Do not start it again" in notes[0]


# ------------------------------------------------------------------ 2. the click outside the browser
@pytest.mark.parametrize(
    ("point", "runs"),
    [
        ((640, 400), True),  # in the browser window
        ((12, 400), False),  # the strip left of it: another app's window
        ((640, 790), False),  # the Dock
        ((40, 400), False),  # on the window's very edge
    ],
)
def test_a_point_the_click_model_gives_outside_the_front_window_is_never_clicked(monkeypatch, point, runs):
    async def go():
        s, _, _ = await live(monkeypatch)
        try:
            s.live.resolver.grounder = _Grounder(point)
            ran = []
            real = s.live_act

            async def recording(lines):
                ran.extend(lines)
                return await real(lines)

            s.live_act = recording
            return await s.live.tool_act(['click @"first video"']), ran, s.live.outside_refused
        finally:
            await s.live_stop()

    out, ran, refused = run(go())
    if runs:
        assert out["ok"] is True and ran == [f"click {point[0]} {point[1]}"] and refused == 0
    else:
        assert out["ok"] is False and ran == [] and refused == 1
        assert "not in Google Chrome's window" in out["error"] and "'first video'" in out["error"]


def test_an_element_the_app_reports_off_its_window_is_not_clicked_but_its_open_menu_is(monkeypatch):
    async def go():
        s, _, _ = await live(monkeypatch)
        try:
            return (
                await s.live._resolve_line('click @"Hidden sidebar entry"'),
                await s.live._resolve_line('click @"Save As"'),  # in an open menu: menus reach past the window
                await s.live._resolve_line('click @"Search button"'),
            )
        finally:
            await s.live_stop()

    hidden, menu, button = run(go())
    assert hidden[0] is None and "not in Google Chrome's window" in hidden[1]
    assert menu == ("click 19 49", None)
    assert button == ("click 700 68", None)


def test_without_window_rectangles_nothing_is_refused(monkeypatch):
    async def go():
        s, _, _ = await live(monkeypatch, windows=None)
        try:
            s.live.resolver.grounder = _Grounder((12, 400))
            return await s.live._resolve_line('click @"first video"')
        finally:
            await s.live_stop()

    assert run(go()) == ("click 12 400", None)


def test_a_target_in_an_app_or_page_opened_in_the_same_call_waits_for_a_look(monkeypatch):
    """`open "https://youtube.com"` then `click @"first video"` in one call:
    the video was looked for while the page was still loading."""

    async def go():
        s, heard, model = await live(monkeypatch)
        try:
            a = s.live
            direct = await a.tool_act(['open "https://www.youtube.com"', "wait 500", 'click @"Search button"'])
            # Keys and typing after an open are fine: nothing has to be found.
            keys = await a.tool_act(['open "Notes"', "wait 500", "press cmd+n"])
            # Through the backend: `done` on such a call does not end the request.
            model.replies += [
                act(['open "https://www.youtube.com"', 'click @"Search button"'], done=True),
                act(['click @"Search button"'], done=True, call_id="c2"),
            ]
            heard.texts.append("go to youtube and press search")
            from test_live_quick import silence, tone

            a.feed_audio(tone(0.5))
            a.feed_audio(silence(0.7))
            for _ in range(600):
                await asyncio.sleep(0.01)
                if len(model.payloads) == 2 and not a.tasks and not a.backend._busy():
                    break
            return direct, keys, model.payloads
        finally:
            await s.live_stop()

    direct, keys, payloads = run(go())
    assert direct["ok"] is True and len(direct["done"]) == 2
    assert direct["left"] == ['click @"Search button"'] and direct["note"] == LOOK_FIRST
    assert keys["ok"] is True and len(keys["done"]) == 3 and "left" not in keys
    assert len(payloads) == 2  # asked again with the new screen, although the call said done
    result = json.loads(payloads[1]["messages"][-2]["content"])
    assert result["left"] == ['click @"Search button"'] and result["lines_run"] == 1
    # And a spoken chain with a click after an open is the model's, not the quick path's.
    assert quick.plan("open Safari and click the Search button", platform="macos", width=W, height=H) is None


def test_scrolling_the_window_scrolls_the_front_apps_window_not_the_screens_middle(monkeypatch):
    async def go(windows):
        s, _, _ = await live(monkeypatch, windows=windows)
        try:
            return [
                (await s.live._resolve_line(line))[0]
                for line in ('scroll @"page" 0 600', f"scroll {W // 2} {H // 2} 0 360")
            ]
        finally:
            await s.live_stop()

    # A small window in a corner: the middle of the screen is another app.
    assert run(go([800, 100, 400, 300])) == ["scroll 1000 250 0 600", "scroll 1000 250 0 360"]
    assert run(go(None)) == ["scroll 640 400 0 600", "scroll 640 400 0 360"]


# ------------------------------------------------------------------ 3. the caption that was cut off
LONG = (
    "I see a Mac desktop with multiple applications open. There's a Chrome browser window showing a chat "
    "interface with a conversation about a GitHub link, a message list on the left and an assistant panel on the right."
)
VERY_LONG = " ".join(f"Point {i}: {LONG}" for i in range(1, 12))  # more than a screen of bubble


async def _reply(monkeypatch, text, **kw):
    """What the app is sent for one reply: (every bubble text in order, the final one, lines drawn)."""
    s, heard, model = await live(monkeypatch, **kw)
    try:
        events, drawn = [], []
        emit, real = s.emit, s.live_act

        async def recording_emit(kind, **data):
            events.append((kind, data))
            return await emit(kind, **data)

        async def recording_act(lines):
            drawn.extend(lines)
            return await real(lines)

        s.emit, s.live_act = recording_emit, recording_act
        # As a server streams it: a few words at a time.
        words = text.split(" ")
        chunks = [" ".join(words[i : i + 5]) + " " for i in range(0, len(words), 5)]
        model.replies.append([{"choices": [{"delta": {"content": c}}]} for c in chunks])
        heard.texts.append("what is on my screen?")
        from test_live_quick import silence, tone

        s.live.feed_audio(tone(0.5))
        s.live.feed_audio(silence(0.7))
        final = []
        for _ in range(600):
            await asyncio.sleep(0.01)
            final = [d for k, d in events if k == "live.transcript" and d.get("role") == "agent" and d.get("final")]
            if final and not s.live.tasks:
                break
        shown = [d["text"] for k, d in events if k == "live.transcript" and d.get("role") == "agent"]
        return shown, final[-1]["text"], drawn
    finally:
        await s.live_stop()


def test_the_bubble_gets_the_whole_reply_never_a_shortened_one(monkeypatch):
    """Four lines and an ellipsis; then, worse, one sentence and an ellipsis.
    The reply goes to the bubble as it is, and the bubble grows to fit."""
    shown, final, drawn = run(_reply(monkeypatch, LONG))
    assert final == LONG and "…" not in final and drawn == []
    # While it streams, each text continues the last one, so the app keeps
    # what the bubble already shows instead of typing it out again.
    assert len(shown) > 3 and all(b.startswith(a.rstrip()) for a, b in zip(shown, shown[1:]))


def test_a_short_reply_is_the_same_as_ever(monkeypatch):
    _, final, drawn = run(_reply(monkeypatch, "It is Apple's home page."))
    assert final == "It is Apple's home page." and drawn == []


def test_more_than_a_screen_of_reply_is_also_on_the_card_that_scrolls(monkeypatch):
    assert CARD_CHARS < len(VERY_LONG) < BUBBLE_MAX
    _, final, drawn = run(_reply(monkeypatch, VERY_LONG))
    assert final == VERY_LONG  # the bubble still has all of it
    assert len(drawn) == 1 and drawn[0].startswith('answer "Point 1: I see a Mac desktop')
    assert drawn[0].endswith('assistant panel on the right."')


def test_a_client_that_cannot_draw_just_gets_the_reply(monkeypatch):
    _, final, drawn = run(_reply(monkeypatch, VERY_LONG, capabilities=("ax.query",)))
    assert final == VERY_LONG and drawn == []


def test_the_say_tool_shows_all_of_its_text(monkeypatch):
    """`say` cut its text at 300 characters before it reached the bubble."""

    async def go(text):
        s, _, _ = await live(monkeypatch)
        try:
            shown = []
            emit = s.emit

            async def recording(kind, **data):
                if kind == "say":
                    shown.append(data["text"])
                return await emit(kind, **data)

            s.emit = recording
            out = await s.live.tool_say(text)
            await asyncio.gather(*s.live.tasks)
            return out, shown
        finally:
            await s.live_stop()

    long = LONG * 3
    assert len(long) > 300
    assert run(go(long)) == ({"ok": True}, [long])
    assert run(go("Saved.")) == ({"ok": True}, ["Saved."])


def test_a_reply_heard_in_the_models_own_voice_gets_no_card(monkeypatch):
    async def go():
        s, _, _ = await live(monkeypatch)
        try:
            from freefall.live.base import LiveEvent

            s.live.speak = True
            await s.live._on_event(LiveEvent("audio_out", audio=b"\0\0" * 2400))
            await s.live._on_event(LiveEvent("transcript_out", text=VERY_LONG))
            await s.live._on_event(LiveEvent("turn_complete"))
            voiced = len(s.live.tasks)
            # The next reply comes as text only: it is carded again.
            await s.live._on_event(LiveEvent("transcript_out", text=VERY_LONG))
            await s.live._on_event(LiveEvent("turn_complete"))
            return voiced, len(s.live.tasks)
        finally:
            await s.live_stop()

    assert run(go()) == (0, 1)


def test_a_model_you_host_is_asked_for_real_answers_not_a_few_words(monkeypatch):
    """ "Keep spoken replies to a few words" is for a model that talks. Read in
    a bubble, it made every answer a stub."""

    async def go():
        s, _, _ = await live(monkeypatch)
        try:
            return s.live.backend._system
        finally:
            await s.live_stop()

    system = run(go())
    assert "a few words and never" not in system and "Never read out coordinates." in system
    assert "answer it properly" in system and "one short sentence" not in system
    assert "few words" in live_prompt("macos")  # a hosted, speaking model keeps the rule


def test_after_a_copy_the_model_is_shown_the_clipboard_before_anything_is_pasted(monkeypatch):
    lines = ['click @"Copy the commands"', "press cmd+v", "press enter"]

    async def go(on):
        s, _, _ = await live(monkeypatch, live_clipboard=on)
        try:
            s.live.resolver.grounder = _Grounder((640, 400))
            asked = []
            plain = s.ax_query

            async def ax_query(menus=False, clipboard=False):
                if clipboard:
                    asked.append(1)
                    s.ax_clipboard = "git push -u origin main"
                return await plain()

            s.ax_query = s.live.resolver.ax_query = ax_query
            return await s.live.tool_act(list(lines)), asked
        finally:
            await s.live_stop()

    out, asked = run(go(True))
    assert out["ok"] is True and len(out["done"]) == 1 and out["left"] == lines[1:] and asked == [1]
    assert "git push -u origin main" in out["clipboard"] and "clipboard" in out["note"]
    out, asked = run(go(False))  # off by default: the clipboard is never read
    assert "clipboard" not in out and "left" not in out and len(out["done"]) == 3 and asked == []
