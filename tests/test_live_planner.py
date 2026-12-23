"""A second, smarter model for longer jobs (config live_planner): the quick
model answers everything quick; a request that is plainly many steps, or one
the quick model got stuck on, goes on with the planner, on the same tools."""

from __future__ import annotations

import asyncio

import pytest
from test_live_quick import _Chat, act, backend, drain, said, settle, speak

from freefall.live import local_omni
from freefall.providers.base import ProviderError

PLANNER_URL = "http://127.0.0.1:18083/v1"


class Chat(_Chat):
    def __init__(self, *replies):
        super().__init__(*replies)
        self.urls = []

    async def stream(self, url, *, headers, payload, base_url=""):
        self.urls.append(url)
        async for chunk in super().stream(url, headers=headers, payload=payload, base_url=base_url):
            yield chunk


def two(monkeypatch, *replies, heard=()):
    b, _ = backend(monkeypatch, heard=heard)
    chat = Chat(*replies)
    monkeypatch.setattr(local_omni, "sse_json", chat.stream)
    b.planner, b.planner_url = "glm-flash", PLANNER_URL
    return b, chat


@pytest.mark.parametrize(
    "asked, wants",
    [
        ("as a task, tidy my downloads folder", True),
        ("Close this tab first", None),
        ("compare these two", None),
        ("Do this as a task: reply to Anya", True),
        ("compare the first two laptops and tell me which is cheaper", True),
        ("go through my inbox and archive the newsletters", True),
        ("find the cheapest flight to Lisbon for next Friday", True),
        ("open notes, then write a list, then save it, and then close it", True),
        ("open Safari", None),
        ("what is on my screen?", None),
        ("go to youtube and search for fireship", None),
        ("just do it now, compare these two", False),
    ],
)
def test_what_is_a_longer_job(asked, wants):
    assert local_omni.long_job(asked) is wants


def test_a_longer_job_runs_on_the_planner_with_more_room_and_a_quick_one_does_not(monkeypatch):
    async def run():
        b, chat = two(
            monkeypatch,
            act(['open "Mail"'], call_id="c1"),
            said("Archived three."),
            said("A browser."),
            heard=["as a task, go through my inbox and archive the newsletters", "what is this"],
        )
        await speak(b)
        await settle(b)
        await b.send_tool_result("c1", "act", {"ok": True})
        await settle(b)
        await speak(b)
        await settle(b)
        return b, chat

    b, chat = asyncio.run(run())
    assert chat.urls == [PLANNER_URL + "/chat/completions"] * 2 + [b.base_url + "/chat/completions"]
    first, _, quick_one = chat.payloads
    assert first["model"] == "glm-flash" and first["max_tokens"] >= local_omni.PLANNER_MAX_TOKENS
    assert "chat_template_kwargs" not in first  # the planner thinks as it likes
    asked = local_omni._text_of(first["messages"][-1])
    assert "longer job" in asked and "as a task" not in asked and "go through my inbox" in asked
    assert quick_one["model"] == "qwen3-omni" and quick_one["chat_template_kwargs"] == local_omni.THINK_OFF
    assert b.planner_turns == 1 and not b._deep


def test_without_a_planner_nothing_changes(monkeypatch):
    async def run():
        b, chat = backend(monkeypatch, said("ok"), heard=["as a task, go through my inbox"])
        await speak(b)
        await settle(b)
        return b, chat

    b, chat = asyncio.run(run())
    assert chat.payloads[0]["model"] == "qwen3-omni" and b.planner_turns == 0
    assert "longer job" not in local_omni._text_of(chat.payloads[0]["messages"][-1])


def test_out_of_steps_the_planner_takes_over_once_and_has_its_own_limit(monkeypatch):
    monkeypatch.setattr(local_omni, "MAX_STEPS", 2)

    async def run():
        replies = [act([f"wait {i}"], call_id=f"c{i}") for i in range(1, 6)]
        b, chat = two(monkeypatch, *replies, heard=["put the report in the shared folder"])
        b.planner_steps = 4
        await speak(b)
        for i in range(1, 6):
            await settle(b)
            await b.send_tool_result(f"c{i}", "act", {"ok": True})
        await settle(b)
        return b, chat, drain(b)

    b, chat, events = asyncio.run(run())
    models = [p["model"] for p in chat.payloads]
    assert models == ["qwen3-omni", "qwen3-omni", "glm-flash", "glm-flash"]
    assert "take over" in local_omni._text_of(chat.payloads[2]["messages"][-1])
    assert b._ended == "stuck"
    assert [e.text for e in events if e.kind == "transcript_out"][-1] == local_omni.TOO_MANY_STEPS


def test_said_to_be_done_now_it_is_never_handed_over(monkeypatch):
    monkeypatch.setattr(local_omni, "MAX_STEPS", 1)

    async def run():
        b, chat = two(monkeypatch, act(["wait 1"], call_id="c1"), heard=["just do it now, compare these two"])
        await speak(b)
        await settle(b)
        await b.send_tool_result("c1", "act", {"ok": True})
        await settle(b)
        return b, chat

    b, chat = asyncio.run(run())
    assert [p["model"] for p in chat.payloads] == ["qwen3-omni"] and b._ended == "stuck"


def test_a_server_that_refuses_the_extra_fields_is_asked_again_without_them(monkeypatch):
    async def run():
        b, chat = two(
            monkeypatch,
            ProviderError("HTTP 400: Extra inputs are not permitted", status=400),
            said("ok"),
            said("ok"),
            heard=["hi there", "and now"],
        )
        await speak(b)
        await settle(b)
        await speak(b)
        await settle(b)
        return chat

    chat = asyncio.run(run())
    assert "modalities" in chat.payloads[0]
    for p in chat.payloads[1:]:
        assert not set(local_omni.OPTIONAL_FIELDS) & set(p)


def test_the_settings_reach_the_backend(tmp_path):
    from freefall.config import Config

    cfg = Config(live_planner="auto", live_planner_steps=20, data_dir=str(tmp_path))
    cfg.base_urls["local-planner"] = PLANNER_URL
    b = local_omni.create("auto", cfg)
    assert (b.model, b.planner, b.planner_url, b.planner_steps, b.think) == ("auto", "auto", PLANNER_URL, 20, False)


def test_auto_asks_each_server_what_it_serves_and_a_planner_that_is_down_is_done_without(monkeypatch):
    async def loaded(*a, **k):
        return {}

    async def served(self, url, key):
        if url == PLANNER_URL:
            raise OSError("down")
        return "qwen3.8-flash-next"

    monkeypatch.setattr(local_omni, "post_json", loaded)
    monkeypatch.setattr(local_omni, "_MEMORY", {})
    monkeypatch.setattr(local_omni.LocalOmniBackend, "_served", served)

    async def run():
        b = local_omni.LocalOmniBackend("auto", planner="auto", planner_url=PLANNER_URL)
        await b.connect("sys", [])
        return b

    b = asyncio.run(run())
    assert b.model == "qwen3.8-flash-next" and b.name == "local-omni:qwen3.8-flash-next" and b.planner == ""


def test_close_this_tab_first_is_the_shortcut_and_a_tabs_x_is_never_clicked():
    from freefall.live import quick
    from freefall.live.agent import _TAB_CLOSE

    p = quick.plan("Close this tab first.", platform="macos", app="Google Chrome", width=1280, height=800)
    assert p is not None and p.lines == ["press cmd+w"]
    for name in ("Close button on the Fireship - YouTube tab", "x on the Fireship - YouTube tab"):
        assert _TAB_CLOSE.search(name)
    for name in ("Fireship - YouTube tab", "Close", "Close ad", "New Tab"):
        assert not _TAB_CLOSE.search(name)


@pytest.mark.parametrize(
    "asked, lines",
    [
        ("No, just close a ChatGPT app now.", ['open "ChatGPT"', "wait 700", "press cmd+q"]),
        ("Close the app.", ["press cmd+q"]),
        ("close this app", ["press cmd+q"]),
        ("yes close this tab", ["press cmd+w"]),
    ],
)
def test_ways_a_close_is_said_are_read_as_the_users_own_words(asked, lines):
    from freefall.live import quick

    p = quick.plan(asked, platform="macos", app="ChatGPT", width=1280, height=800)
    assert p is not None and p.lines == lines
