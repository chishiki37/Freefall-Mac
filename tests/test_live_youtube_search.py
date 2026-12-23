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


# ------------------------------------------------------------------ "go to YouTube and search for X"
G = dict(platform="macos", width=1280, height=800)
YT = "https://www.youtube.com/results?search_query="


@pytest.mark.parametrize(
    "said_, lines, more",
    [
        ("go to youtube and search for mr brightside", [f'open "{YT}mr%20brightside"'], False),
        ("Open YouTube and search lofi beats.", [f'open "{YT}lofi%20beats"'], False),
        ("Go to YouTube and play Mr. Brightside.", [f'open "{YT}Mr.%20Brightside"'], True),
        ("go to youtube and find cat videos", [f'open "{YT}cat%20videos"'], False),
        ("go to amazon and search for a usb cable", ['open "https://www.amazon.com/s?k=a%20usb%20cable"'], False),
    ],
)
def test_going_to_a_site_and_searching_is_one_search_on_that_site(said_, lines, more):
    """It went to YouTube, then opened a second tab and searched there, or on Google."""
    p = quick.plan(said_, app="Google Chrome", **G)
    assert p is not None and p.lines == lines and p.more is more


def test_a_bare_search_right_after_going_to_a_site_is_a_search_there():
    here = dict(app="Google Chrome", site="www.youtube.com", **G)
    assert quick.plan("search for mr brightside", **here).lines == [f'open "{YT}mr%20brightside"']
    # Already on YouTube, "play X" may be on the page in front: the model looks first.
    assert quick.plan("play wonderwall", **here) is None
    assert quick.plan("go to youtube and play wonderwall", app="Google Chrome", **G).more is True
    for said_ in (
        "Play the video by fire ship here on the page.",
        "play that video",
        "find the one about rust in the results",
        "play the fireship video you see",
        "watch the recommended video on the right",
        "play mr brightside on youtube from the sidebar",
    ):
        assert quick.plan(said_, **here) is None, said_
        assert quick.plan(said_, app="Google Chrome", **G) is None, said_
    # Not about the screen: as before.
    assert quick.plan("close this tab", **here).lines == ["press cmd+w"]
    assert quick.plan("play mr brightside on youtube", app="Google Chrome", **G).more is True
    # Google when Google or the web is named, whatever site is open.
    assert quick.plan("google mr brightside", **here).lines == [
        'open "https://www.google.com/search?q=mr%20brightside"'
    ]
    assert quick.plan("search for cats on google", **here).lines == ['open "https://www.google.com/search?q=cats"']
    # Not a search on the site: left to the model.
    assert quick.plan("find the settings button", **here) is None
    assert quick.plan("search for it", **here) is None
    assert quick.plan("search for cats", app="Google Chrome", **G) is None  # no site: the model decides where
    assert quick.plan("search for cats", app="Notes", site="www.youtube.com", **G) is None  # no browser in front
    # No search link known for the site: it is opened, and the model searches there.
    p = quick.plan("go to x.com and search for openai", app="Google Chrome", **G)
    assert p.lines == ['open "https://x.com"'] and p.more is True
    assert quick.plan("open amazon.com and search for headphones", app="Google Chrome", **G).lines == [
        'open "https://www.amazon.com/s?k=headphones"'
    ]


def test_a_reply_that_claims_an_action_it_did_not_take_is_not_passed_on(monkeypatch):
    """ "Start recording this session." -> say "Recording started.", and nothing was recording."""

    def say(text, call_id="s1"):
        fn = {"name": "say", "arguments": '{"text": "%s"}' % text}
        return [{"choices": [{"delta": {"tool_calls": [{"index": 0, "id": call_id, "function": fn}]}}]}]

    async def run(asked, first):
        b, chat = backend(monkeypatch, say(first), act(["press cmd+shift+5"], call_id="c2"), heard=[asked])
        await speak(b)
        await settle(b)
        await settle(b)
        return chat.payloads, [e for e in drain(b) if e.kind == "tool_call"]

    payloads, calls = asyncio.run(run("Record a demo for me.", "Recording started."))
    assert len(payloads) == 2 and local_omni.CLAIM_NUDGE in local_omni._text_of(payloads[1]["messages"][-1])
    assert [c.name for c in calls] == ["act"]  # the claim never reached the user
    # An answer to a question, and a plain refusal, are passed on as they are.
    payloads, calls = asyncio.run(run("Where is it recording?", "Recording started."))
    assert len(payloads) == 1 and [c.name for c in calls] == ["say"]
    payloads, calls = asyncio.run(run("Record a demo for me.", "I cannot record the screen from here."))
    assert len(payloads) == 1 and [c.name for c in calls] == ["say"]


# ------------------------------------------------------------------ "go to the Fireship YouTube channel"
@pytest.mark.parametrize(
    "said_, query",
    [
        ("Go to FireShip YouTube channel.", "FireShip"),
        ("go to the fireship channel on youtube", "fireship"),
        ("open Lex Fridman's YouTube channel", "Lex%20Fridman"),
        ("open the youtube channel of veritasium", "veritasium"),
    ],
)
def test_a_youtube_channel_is_found_by_a_channels_only_search_and_then_clicked(said_, query):
    p = quick.plan(said_, app="Google Chrome", **G)
    assert p.lines == [f'open "{YT}{query}{quick.YT_CHANNELS_ONLY}"'] and p.more is True


def test_done_is_not_taken_for_a_click_the_request_never_named(monkeypatch):
    """Chrome showed its profile picker; the model clicked a profile, said
    done, and the request ("go to the Fireship channel") ended there."""
    f = local_omni._only_a_way_in
    assert f(('click @"Anya Sorensen"',), "Go to FireShip YouTube channel.")
    assert not f(('click @"Skip ad"',), "skip the ad")
    assert not f(('click @"Send"',), "click the blue button")  # a request to click: the model's call
    assert not f(("press cmd+t",), "new tab") and not f(('click @"A"', 'type "x"'), "write x")

    async def run():
        b, chat = backend(
            monkeypatch,
            act(['click @"Work profile"'], True, call_id="c1"),
            said("ok"),
            heard=["Go to the Fireship channel."],
        )
        await speak(b)
        await settle(b)
        await b.send_tool_result("c1", "act", {"ok": True})
        await settle(b)
        return len(chat.payloads)

    assert asyncio.run(run()) == 2  # it looked again instead of stopping


def test_a_request_begun_without_the_model_gets_its_guide_with_the_first_look(monkeypatch):
    async def run():
        b, chat = backend(monkeypatch, said("ok"), heard=["record my screen"])
        steps = quick.Steps(["press cmd+shift+5"])
        steps.more = True

        async def quick_hook(text):
            return steps

        async def brief(text):
            return "Recording the screen (macOS). START takes three steps"

        b.bind(quick=quick_hook, brief=brief)
        await speak(b)
        await settle(b)
        call = next(e for e in drain(b) if e.kind == "tool_call")
        await b.send_tool_result(call.call_id, "act", {"ok": True})
        await settle(b)
        return local_omni._text_of(chat.payloads[0]["messages"][-1])

    assert "START takes three steps" in asyncio.run(run())


def test_yeah_after_a_question_from_freefall_is_an_answer(monkeypatch):
    async def run(first):
        b, chat = backend(monkeypatch, said(first), said("ok"), heard=["what about the other one", "Yeah."])

        async def quick_hook(text):
            return None

        b.bind(quick=quick_hook)
        await speak(b)
        await settle(b)
        await speak(b)
        await settle(b)
        return len(chat.payloads)

    assert asyncio.run(run("Do you mean the second tab?")) == 2
    assert asyncio.run(run("It is the second tab.")) == 1  # nothing was asked: "Yeah." is noise


@pytest.mark.parametrize(
    "said_, link",
    [
        ("In YouTube search for fire ship.", f"{YT}fire%20ship"),
        ("search in youtube for cats", f"{YT}cats"),
        ("youtube search lofi beats", f"{YT}lofi%20beats"),
        ("search for cats in YouTube", f"{YT}cats"),
        ("In You Tube search for fire ship", f"{YT}fire%20ship"),
        ("on amazon look up usb cables", "https://www.amazon.com/s?k=usb%20cables"),
        ("in google search for weather", "https://www.google.com/search?q=weather"),
        ("go to youtube and search youtube for cats", f"{YT}cats"),
    ],
)
def test_a_site_named_in_any_of_the_usual_ways_is_where_the_search_goes(said_, link):
    """ "In YouTube search for fire ship." went to Google."""
    p = quick.plan(said_, app="Google Chrome", **G)
    assert p is not None and p.lines == [f'open "{link}"']


def test_the_site_is_read_from_the_address_bar_when_the_user_went_there_themselves(monkeypatch):
    assert (
        quick.site_host("youtube.com/watch?v=1") == "youtube.com"
        and quick.site_host("https://m.youtube.com/") == "youtube.com"
    )
    assert quick.site_host("docs.google.com/document") is None and quick.site_host("mr brightside") is None

    async def go(value):
        from test_live_session_fixes import live

        s, heard, model = await live(monkeypatch)
        bar = dict(role="AXTextField", title="Address and search bar", value=value, x=200, y=60, w=700, h=24)

        async def ax_query(menus=False):
            return [bar]

        s.live.resolver.ax_query = ax_query
        s.state["frontmost_app"] = "Google Chrome"
        try:
            return await s.live._quick("search for mr brightside")
        finally:
            await s.live_stop()

    from test_live_session_fixes import run

    assert run(go("youtube.com/watch?v=abc")) == [f'open "{YT}mr%20brightside"']
    assert run(go("example.com/page")) is None  # no site with a search link: the model decides


@pytest.mark.parametrize(
    "said_, lines",
    [
        (
            "Can you go to Fireship YouTube channel and play the first video?",
            [f'open "{YT}Fireship{quick.YT_CHANNELS_ONLY}"'],
        ),
        ("go to youtube and play the first video", ['open "https://www.youtube.com"']),
        ("open youtube and search for cats and play the first one", [f'open "{YT}cats"']),
    ],
)
def test_the_beginning_of_a_request_that_can_be_read_is_done_and_the_model_goes_on(said_, lines):
    """It did not get past the search page: the whole request was left to the model."""
    p = quick.plan(said_, app="Google Chrome", **G)
    assert p.lines == lines and p.more is True


def test_a_name_on_the_page_is_not_the_browsers_tab_of_that_name():
    """ "Fireship" was clicked on Chrome's tab "Fireship - YouTube"."""
    tab = dict(role="AXRadioButton", title="Fireship - YouTube", x=160, y=32, w=180, h=24)
    link = dict(role="AXLink", title="Fireship", x=300, y=300, w=120, h=24)
    assert match_ax("Fireship", [tab, link])[0] is link
    assert match_ax("Fireship", [tab]) is None  # left to the click model, which sees the page
    assert match_ax("Fireship tab", [tab])[0] is tab and match_ax("Fireship - YouTube", [tab])[0] is tab
    option = dict(role="AXRadioButton", title="Monthly", x=1, y=40, w=20, h=20)
    assert match_ax("Monthly", [option])[0] is option  # a real radio button, asked for by its name


@pytest.mark.parametrize(
    "said_", ["Stop recording the session.", "stop the session recording", "end recording of the screen"]
)
def test_more_ways_of_stopping_a_recording(said_):
    assert quick.plan(said_, app="Finder", **G).lines == ["press control+cmd+escape"]
