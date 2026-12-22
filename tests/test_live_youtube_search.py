"""From a recorded session: "Play Mr. Brightside in YouTube" clicked Chrome's
own "Tab search" button (the only control named like "Search" that Chrome
reported), typed the song into its list of tabs, and did so eight times."""

from __future__ import annotations

import asyncio

import pytest
from test_live_quick import act, backend, drain, said, settle, speak

from freefall.live import local_omni, quick
from freefall.live.agent import _for_typing
from freefall.live.resolve import match_ax

# What Chrome reported with YouTube open (the page's own controls were not in it).
CHROME = [
    dict(role="AXPopUpButton", title="Tab search", x=120, y=38, w=24, h=24),
    dict(role="AXRadioButton", title="YouTube", x=160, y=38, w=180, h=24),
    dict(role="AXButton", title="Open Anya profile", x=1200, y=70, w=24, h=24),
    dict(role="AXTextField", title="Address and search bar", x=200, y=70, w=700, h=24),
]


def plan(text, app="Google Chrome"):
    return quick.plan(text, platform="macos", app=app, width=1280, height=800)


@pytest.mark.parametrize(
    "said_, link, more",
    [
        ("Play Mr. Bright Side in YouTube.", "search_query=Mr.%20Bright%20Side", True),
        ("play despacito on youtube", "search_query=despacito", True),
        ("Find Lex Fridman on YouTube", "search_query=Lex%20Fridman", False),
        ("search youtube for mr brightside", "search_query=mr%20brightside", False),
    ],
)
def test_youtube_is_searched_by_its_link_and_playing_is_left_to_a_look_at_the_results(said_, link, more):
    p = plan(said_)
    assert p is not None and p.lines == [f'open "https://www.youtube.com/results?{link}"'] and p.more is more


@pytest.mark.parametrize("said_", ["watch it on youtube", "Play Mr. Bright Side.", "play the first video"])
def test_what_needs_the_conversation_or_the_screen_goes_to_the_model(said_):
    assert plan(said_) is None


def test_a_click_before_typing_is_a_click_on_a_place_to_type():
    assert _for_typing('click @"Search"', 'type "Mr. Brightside"') == 'click @"Search field"'
    assert _for_typing('click @"Search"', "press enter") == 'click @"Search"'
    assert _for_typing('click @"Search box"', 'type "x"') == 'click @"Search box"'
    assert _for_typing('click @"Ask anything"', 'type "hi"') == 'click @"Ask anything field"'
    assert _for_typing('type "a"', 'type "b"') == 'type "a"'


def test_a_place_to_type_is_never_a_button_that_shares_the_word():
    assert match_ax("Search", CHROME)[0]["title"] == "Tab search"  # the click the session made
    found = match_ax("Search field", CHROME)
    assert found is not None and found[0]["role"] == "AXTextField"
    no_field = [c for c in CHROME if c["role"] != "AXTextField"]
    assert match_ax("Search field", no_field) is None  # left to the click model, which sees the page


def test_the_same_lines_again_are_not_run_and_twice_ends_the_request(monkeypatch):
    lines = ['click @"Search"', 'type "Mr. Brightside"', "press enter"]

    async def run():
        b, chat = backend(
            monkeypatch,
            act(lines, call_id="c1"),
            act(lines, call_id="c2"),
            act(lines, call_id="c3"),
            heard=["Play Mr. Bright Side."],
        )
        await speak(b)
        await settle(b)
        await b.send_tool_result("c1", "act", {"ok": True, "done": lines})
        while b._reply is not None and not b._reply.done():
            await settle(b)
        await asyncio.sleep(0)
        await settle(b)
        events = drain(b)
        return chat.payloads, events

    payloads, events = asyncio.run(run())
    calls = [e for e in events if e.kind == "tool_call"]
    assert len(calls) == 1  # the first ran; the two repeats did not
    assert len(payloads) == 3
    assert local_omni.REPEATED in local_omni._text_of(payloads[2]["messages"][-1])
    assert [e.text for e in events if e.kind == "transcript_out"][-1] == local_omni.STUCK


def test_scrolling_again_or_a_call_that_failed_again_is_no_loop(monkeypatch):
    async def run(lines, result):
        b, chat = backend(
            monkeypatch, act(lines, call_id="c1"), act(lines, call_id="c2"), said("ok"), heard=["read on"]
        )
        await speak(b)
        await settle(b)
        await b.send_tool_result("c1", "act", result)
        await settle(b)
        return [e for e in drain(b) if e.kind == "tool_call"]

    assert len(asyncio.run(run(['scroll @"page" 0 600'], {"ok": True}))) == 2
    assert len(asyncio.run(run(['click @"Send"'], {"ok": False, "error": "not found"}))) == 2


def test_a_new_request_may_ask_for_the_same_thing_again(monkeypatch):
    lines = ['click @"Next"']

    async def run():
        b, _ = backend(
            monkeypatch, act(lines, True, call_id="c1"), act(lines, True, call_id="c2"), heard=["next", "next"]
        )
        await speak(b)
        await settle(b)
        await b.send_tool_result("c1", "act", {"ok": True})
        await speak(b)
        await settle(b)
        return [e for e in drain(b) if e.kind == "tool_call"]

    assert len(asyncio.run(run())) == 2


def test_the_model_is_told_to_search_by_link():
    assert "youtube.com/results?search_query=" in local_omni.ACT_NOW
    assert "Never send the same lines twice" in local_omni.ACT_NOW
