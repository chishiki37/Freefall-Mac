"""Mending the act lines a self-hosted Live model writes (live/repair.py)."""

import time

import pytest

from freefall.commands import Command, parse_line
from freefall.live.repair import repair_line, repair_lines, tool_alias

W, H = 1280, 800


def fix(line):
    return repair_line(line, width=W, height=H)


@pytest.mark.parametrize(
    "wrote, becomes",
    [
        ("press command T", "press cmd+t"),
        ("press cmd t", "press cmd+t"),
        ("press Command + Shift + 4", "press cmd+shift+4"),
        ("press command and T", "press cmd+t"),
        ("press cmd-shift-p", "press cmd+shift+p"),
        ("press option tab", "press alt+tab"),
        ("click the red square", '@"the red square"'),
        ('click "Send button"', '@"Send button"'),
        ("click @Send button", '@"Send button"'),
        ("click on the Send button.", '@"the Send button"'),
        ("click(Send)", '@"Send"'),
        ("double click the file", 'double @"the file"'),
        ("double-click @t3", "double @t3"),
        ("right click the row", 'click @"the row" right'),
        ("hover the menu", 'move @"the menu"'),
        ("scroll down", "scroll 640 400 0 360"),
        ("scroll up 2", "scroll 640 400 0 -240"),
        ("scroll down 500 pixels", "scroll 640 400 0 500"),
        ("scroll down a page", "scroll 640 400 0 680"),
        ("scroll 0 5", "scroll 640 400 0 5"),
        ('scroll @"screen" 0 100', "scroll 640 400 0 100"),
        ('scroll @"the page" down', "scroll 640 400 0 360"),
        ('scroll @"results list" down', 'scroll @"results list" 0 360'),
        ("wait 1 second", "wait 1000"),
        ("wait 0.5s", "wait 500"),
        ("- `press command T`", "press cmd+t"),
    ],
)
def test_loose_lines_are_mended(wrote, becomes):
    out = fix(wrote)
    assert out == becomes or out == f"click {becomes}"


@pytest.mark.parametrize(
    "line",
    [
        'click @"Send button"',
        "click @t1",
        'click @"row" right',
        "click 100 200",
        "click(10, 20)",
        "double 5 5",
        "press cmd+t",
        "press enter",
        "press tab tab",  # two keys in a row is not a combo: left for the parser
        'type "press command T"',
        "type hello world",
        "scroll 640 400 0 5",
        'scroll @"list" 0 5',
        "wait 300",
        'open "Safari"',
        "say hello",
        "",
    ],
)
def test_well_formed_and_unknown_lines_are_untouched(line):
    assert fix(line) == line


def test_what_the_parser_did_with_the_loose_forms_before():
    # The reason this module exists: these ran as something else or not at all.
    assert parse_line("press command T").args["keys"] == ["cmd"]
    assert parse_line("click the red square") is None
    assert not isinstance(parse_line("scroll down", width=W, height=H), Command)
    assert parse_line(fix("press command T")).args["keys"] == ["cmd", "t"]
    assert parse_line(fix("scroll down"), width=W, height=H).args == {"x": 640, "y": 400, "dx": 0, "dy": 360}
    assert parse_line(fix("wait 1 second")).args["ms"] == 1000


def test_split_items_are_joined_and_typed_text_is_kept_verbatim():
    assert repair_lines(["type", "hello world"]) == ['type "hello world"']
    assert repair_lines(["click", "red square"]) == ['click @"red square"']
    assert repair_lines(["press", "command T", "type", 'say "hi"']) == ["press cmd+t", 'type "say \\"hi\\""']
    # A verb followed by another verb is two commands, not one.
    assert repair_lines(["click", 'type "x"']) == ["click", 'type "x"']
    assert repair_lines(['click @"a"', "press enter"], width=W, height=H) == ['click @"a"', "press enter"]
    assert repair_lines(["", "  "]) == []


def test_scroll_words_need_a_frame_and_stay_bounded():
    assert repair_line("scroll down") == "scroll down"  # no frame size: left alone
    assert fix("scroll down 999 pages") == f"scroll 640 400 0 {5 * H}"


def test_tools_named_after_verbs_become_act_lines():
    assert repair_lines(tool_alias("click", {"target": "the red square"})) == ['click @"the red square"']
    assert repair_lines(tool_alias("double_click", {"element": "file"})) == ['double @"file"']
    assert tool_alias("type", {"text": 'a "b"'}) == ['type "a \\"b\\""']
    assert repair_lines(tool_alias("press", {"key": "command T"})) == ["press cmd+t"]
    assert repair_lines(tool_alias("scroll", {"direction": "down"}), width=W, height=H) == ["scroll 640 400 0 360"]
    assert tool_alias("open_app", {"app": "Safari"}) == ['open "Safari"']
    assert tool_alias("delete_everything", {"target": "x"}) is None
    assert tool_alias("click", {}) is None
    assert tool_alias("click", "the button") is None


def test_a_self_hosted_backend_gets_its_lines_mended_and_a_hosted_one_does_not(capsys):
    import asyncio
    from unittest.mock import AsyncMock

    from freefall.live.agent import LiveAgent
    from freefall.live.base import LiveEvent
    from tests.test_live import FakeLiveBackend, local_session

    async def run(lenient):
        s, _ = local_session()
        s.ws = AsyncMock()
        acted: list[list[str]] = []

        async def live_act(lines):
            acted.append(list(lines))
            return [f"{lines[-1]} (ok)"]

        s.live_act = live_act
        backend = FakeLiveBackend()
        backend.lenient = lenient
        agent = LiveAgent(s, backend, None, None)
        try:
            calls = [
                ("act", {"lines": ["press command T"]}),
                ("act", {"lines": ["type", "hello world"]}),
                ("press", {"key": "command T"}),  # a tool that does not exist
                ("act", {"_raw": "{'lines': ['press command T']}"}),
                ("act", {"commands": ["press command T"]}),
            ]
            for n, (name, args) in enumerate(calls):
                await agent._on_event(LiveEvent("tool_call", name=name, args=args, call_id=f"c{n}"))
                await asyncio.gather(*list(agent.tasks))
        finally:
            await s.close()
        return acted, [c["ok"] for c in agent.metrics.tool_calls]

    acted, oks = asyncio.run(run(True))
    assert acted == [["press cmd+t"], ['type "hello world"'], ["press cmd+t"], ["press cmd+t"], ["press cmd+t"]]
    assert oks == [True, True, True, True, True]
    log = capsys.readouterr().err
    assert "Live tool act ['press'] -> ok" in log and "hello world" not in log

    acted, oks = asyncio.run(run(False))
    assert acted[0] == ["press command T"]  # unchanged for hosted models
    assert oks[2:] == [False, False, False]  # invented tools and unreadable arguments are still refused
    assert "Live tool" not in capsys.readouterr().err


def test_arguments_that_were_not_json_are_read_where_possible():
    from freefall.live.repair import normalize_act_args, salvage_args

    want = {"lines": ['click @"Send"', "press enter"]}
    assert salvage_args("""{'lines': ['click @"Send"', 'press enter']}""") == want  # Python quotes
    assert salvage_args('{"lines": ["click @\\"Send\\"", "press enter"') == want  # cut off
    assert salvage_args('{"lines": ["click @\\"Send\\"", "press enter') == want  # cut off inside a string
    assert salvage_args('{"name": "act", "arguments": {"lines": ["press enter"]}}') == {"lines": ["press enter"]}
    assert salvage_args('"{\\"lines\\": [\\"press enter\\"]}"') == {"lines": ["press enter"]}  # JSON in a string
    assert salvage_args('["press enter", "wait 300"]') == {"lines": ["press enter", "wait 300"]}
    assert salvage_args("press cmd+t\ntype hello") == {"lines": ["press cmd+t", "type hello"]}
    assert salvage_args('<tool_call>{"lines": ["press tab"]}</tool_call>') == {"lines": ["press tab"]}
    assert salvage_args("I will now click the button for you.") is None
    assert salvage_args("") is None and salvage_args(None) is None
    assert normalize_act_args({"commands": ["press tab"]}) == {"lines": ["press tab"]}
    assert normalize_act_args({"command": "press tab\nwait 300"}) == {"lines": ["press tab", "wait 300"]}
    assert normalize_act_args({"lines": ["x"], "commands": ["y"]}) == {"lines": ["x"], "commands": ["y"]}
    assert normalize_act_args({"target": "x"}) == {"target": "x"}


def test_local_realtime_takes_arguments_sent_in_their_own_event():
    import asyncio
    import json
    from unittest.mock import AsyncMock, Mock

    from freefall.live.base import LiveEvent
    from tests.test_live import _local_backend

    args_done = dict(type="response.function_call_arguments.done", call_id="c1", arguments='{"lines": ["press tab"]}')
    item = dict(type="function_call", call_id="c1", name="act", arguments="")  # no status, no arguments
    item_done = dict(type="response.output_item.done", item=item)
    with_args = dict(
        type="response.output_item.done", item={**item, "call_id": "c2", "arguments": '{"lines": ["wait 5"]}'}
    )
    done = dict(type="response.done", response=dict(status="completed"))

    async def run():
        b = _local_backend()
        b._ws = Mock(recv=AsyncMock(side_effect=[json.dumps(e) for e in (args_done, item_done, with_args, done)]))
        events = b.events()
        got = [await anext(events) for _ in range(3)]
        await events.aclose()
        return got

    got = asyncio.run(run())
    assert got[0] == LiveEvent("tool_call", call_id="c1", name="act", args={"lines": ["press tab"]})
    assert got[1] == LiveEvent("tool_call", call_id="c2", name="act", args={"lines": ["wait 5"]})


def test_a_click_live_resolved_by_accessibility_tells_the_gate_what_has_focus():
    # First real run: `click @"Address and search bar"` then `type "hello world"`
    # was denied every time ("the focused element is unknown"): Live resolved the
    # field by accessibility, but the planning brain has no element table in Live.
    from tests.test_live import FIXTURE, local_session

    field, button = FIXTURE[1], FIXTURE[2]  # AXTextField "Search", AXButton "Search"

    def plan(noted, click_at):
        s, _ = local_session()
        for el in noted:
            s.note_live_element(el)
        brain = s.brain()
        brain._plan(parse_line(f"click {click_at[0]} {click_at[1]}", width=1280, height=831))
        return brain._plan(parse_line('type "hello world"'))["targets"]

    in_field = (field["x"] + 10, field["y"] + 5)
    assert plan([], in_field) == []  # before: nothing known, the gate asks
    targets = plan([field], in_field)
    assert [t["role"] for t in targets] == ["AXTextField"] and targets[0]["placeholder"] == "Search"
    # A button does not keep keyboard focus: typing after it still asks.
    assert plan([button], (button["x"] + 5, button["y"] + 5)) == []
    # A click elsewhere is not helped by an element it did not land on.
    assert plan([field], (5, 5)) == []


def test_only_well_formed_elements_are_noted_and_each_act_call_starts_clean():
    from tests.test_live import FIXTURE, local_session

    s, _ = local_session()
    for bad in (None, "x", {}, {"x": 1, "y": 2}, {"x": 1, "y": 2, "w": 0, "h": 5}, {"x": "a", "y": 1, "w": 1, "h": 1}):
        s.note_live_element(bad)
    assert s.live_elements == []
    for _ in range(20):
        s.note_live_element(FIXTURE[1])
    assert len(s.live_elements) == 12


def test_a_click_in_one_act_call_keeps_its_field_for_typing_in_the_next():
    # Second real run: the model sent `click @"address bar"` and `type "hello
    # world"` as two act calls. Each call has a new brain, so the type asked.
    from tests.test_live import FIXTURE, local_session

    field = FIXTURE[1]
    at = (field["x"] + 10, field["y"] + 5)

    def click(s, x, y):
        brain = s.brain()
        s.carry_live_focus_in(brain)
        brain._plan(parse_line(f"click {x} {y}", width=1280, height=831))
        s.carry_live_focus_out(brain)

    def typed(s):
        brain = s.brain()
        s.carry_live_focus_in(brain)
        targets = brain._plan(parse_line('type "hello world"'))["targets"]
        s.carry_live_focus_out(brain)
        return [t.get("role") for t in targets]

    s, _ = local_session()
    s.state["frontmost_bundle"] = "com.google.Chrome"
    s.note_live_element(field)
    click(s, *at)
    assert typed(s) == ["AXTextField"]
    assert typed(s) == ["AXTextField"]  # typing does not move focus: a second type is fine too

    # A later click somewhere unnamed drops it.
    s.live_elements = []
    click(s, 5, 5)
    assert typed(s) == []

    # Another app in front, or too long ago: not carried.
    s.note_live_element(field)
    click(s, *at)
    s.state["frontmost_bundle"] = "com.apple.Notes"
    assert typed(s) == []
    s.state["frontmost_bundle"] = "com.google.Chrome"
    s.note_live_element(field)
    click(s, *at)
    el, _, bundle = s._live_focus
    s._live_focus = (el, time.monotonic() - 60, bundle)
    assert typed(s) == []
