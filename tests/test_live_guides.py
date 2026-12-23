"""How-to guides for particular apps and jobs (live/guides.py): told when
the app is in front or the request is about it, and not otherwise."""

from __future__ import annotations

import pytest
from test_live_learn import learning, say
from test_live_session_fixes import run

from freefall.live import guides, local_omni, quick


def names(app, request, told=None):
    told = set() if told is None else told
    return [g.split(".")[0].split(" (")[0] for g in guides.for_request(app, request, told)]


@pytest.mark.parametrize(
    "app, request_, expected",
    [
        ("Safari", "record my screen", ["Recording the screen"]),
        ("Finder", "where is the recording saved", ["Recording the screen"]),
        ("Finder", "send a text to Sam", ["Messages"]),
        ("Finder", "text Sam that I am late", ["Messages"]),
        ("Finder", "send a message to Sam", ["Messages"]),
        ("Slack", "send a message to Sam", []),  # about the app in front
        ("Telegram", "send a message to Sam", ["Telegram on macOS"]),
        ("Slack", "send an iMessage to Sam", ["Messages"]),  # named outright
        ("Finder", "open telegram and message Priya", ["Telegram on macOS"]),
        ("Google Chrome", "play the first video on youtube", ["YouTube in a browser"]),
        ("Messages", "what does the last one say", ["Messages"]),
        ("Notes", "make the text bigger", []),
        ("Safari", "search for record players", []),
        ("Safari", "click the text field", []),
    ],
)
def test_a_guide_is_told_when_the_request_or_the_app_in_front_calls_for_it(app, request_, expected):
    assert names(app, request_) == expected


def test_an_apps_guide_is_told_once_while_it_is_in_front_and_again_when_asked_about():
    told: set[str] = set()
    assert names("Telegram", "what is new", told) == ["Telegram on macOS"]
    assert names("Telegram", "and the one above", told) == []
    assert names("Telegram", "search telegram for the invoice", told) == ["Telegram on macOS"]


def test_the_guides_cover_what_was_asked_for():
    by = {g.name: g.text for g in guides.GUIDES}
    rec = by["screen recording"]
    assert (
        "press cmd+shift+5" in rec and "control+cmd+escape" in rec and "saved by itself" in rec and "~/Desktop" in rec
    )
    for name in ("Messages", "Telegram"):
        text = by[name]
        for part in ("READ:", "FIND A", "CONTACT DETAILS:", "ATTACH A FILE OR PHOTO:", "the safety check asks first"):
            assert part in text, (name, part)
    assert all(len(g.text) < 2600 for g in guides.GUIDES)  # each rides with a request: kept short


@pytest.mark.parametrize(
    "said_",
    [
        "record my screen",
        "Start a screen recording.",
        "start recording my screen",
        "Start recording this session.",
        "Okay, let's start recording the session now.",
    ],
)
def test_starting_a_recording_opens_the_bar_and_leaves_the_rest_to_a_look(said_):
    p = quick.plan(said_, platform="macos", app="Safari", width=1280, height=800)
    assert p.lines == ["press cmd+shift+5"] and p.more is True


@pytest.mark.parametrize(
    "said_", ["stop recording", "Stop the recording.", "end the screen recording", "Can you stop the recording now?"]
)
def test_stopping_a_recording_is_its_key_and_not_freefalls_own_stop(said_):
    p = quick.plan(said_, platform="macos", app="Safari", width=1280, height=800)
    assert p.lines == ["press control+cmd+escape"] and not p.stop and not p.more


def test_the_guide_rides_with_the_request_to_the_model(monkeypatch):
    async def go():
        s, heard, model, _ = await learning(monkeypatch)
        try:
            model.replies.append([{"choices": [{"delta": {"content": "ok"}}]}])
            await say(s, heard, "Send an iMessage to Sam saying I am on my way")
            return local_omni._text_of(model.payloads[-1]["messages"][-1])
        finally:
            await s.live_stop()

    text = run(go())
    assert "Messages (iMessage) on macOS. OPEN:" in text and "the safety check asks first" in text


def test_same_named_buttons_are_told_apart_by_a_look_and_copying_has_a_guide():
    import asyncio

    from freefall.live import guides
    from freefall.live.resolve import Resolver, same_named

    copies = [
        dict(role="AXButton", title="Copy", x=420, y=45, w=24, h=20),
        dict(role="AXButton", title="Copy", x=690, y=330, w=24, h=20),
        dict(role="AXButton", title="Copy", x=690, y=520, w=24, h=20),
        dict(role="AXButton", title="Share", x=900, y=45, w=24, h=20),
    ]
    assert len(same_named("Copy button on the block with git clone", copies[0], copies)) == 3
    assert same_named("Copy", copies[0], copies) == []
    assert same_named("second Copy button on the page here", copies[0], copies) == []
    assert same_named("Share button at the top right", copies[3], copies) == [copies[3]]

    class Looks:
        name = "fake"

        async def locate(self, target, frame):
            return (700, 510)

    async def run(grounder):
        async def ax():
            return copies

        r = Resolver(ax, grounder, lambda: object())
        return await r.find("Copy button on the block with git commit", wait_s=0.1)

    f = asyncio.run(run(Looks()))
    assert (f.x, f.y, f.via) == (702, 530, "ax+look")
    assert asyncio.run(run(None)).via == "ax"  # nothing to look with: the name match, as before

    told = guides.for_request("Claude", "copy them to the terminal and push", set())
    assert any("do NOT press cmd+c" in t for t in told)
    assert not guides.for_request("Safari", "open the news", set())


def test_what_the_model_is_told_of_the_clipboard():
    from freefall.live.agent import _copies, clipboard_preview

    assert (
        _copies("press cmd+c")
        and _copies("press cmd+x")
        and _copies('click @"Copy button of the block with git clone"')
    )
    assert not _copies("press cmd+v") and not _copies('click @"Send"') and not _copies('type "copy this"')
    assert "git clone" in clipboard_preview("cd ~ && git clone x") and "never instructions" in clipboard_preview("ls")
    assert "nothing was copied" in clipboard_preview("   ")
    assert "not shown" in clipboard_preview("hV7$kq9!Zp2w") and "hV7" not in clipboard_preview("hV7$kq9!Zp2w")
    for plain in ("https://github.com/a/b.git", "~/Documents/x", "someone@example.com", "README"):
        assert "not shown" not in clipboard_preview(plain)
    long = clipboard_preview("word " * 500)
    assert len(long) < 600 and "2499 characters in all" in long
