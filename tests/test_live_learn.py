"""Live learns each app as it goes (live/learn.py): the app's own menu
commands, what worked and what did not for a request, and one line per
finished request for evaluation and training."""

from __future__ import annotations

import asyncio
import json

from test_live_quick import act, backend, said, settle, speak
from test_live_session_fixes import AX, CHROME, H, W, live, run

from freefall.live import learn, local_omni
from freefall.live.learn import Attempt, Menus, Notebook, Outcome

MENUS = [
    {"path": "File > New Tab", "keys": "cmd+t"},
    {"path": "File > New Incognito Window", "keys": "cmd+shift+n"},
    {"path": "View > Zoom In", "keys": "cmd+plus"},
    {"path": "View > Always Show Bookmarks Bar", "keys": "cmd+shift+b"},
    {"path": "History > Clear Browsing Data…", "keys": "cmd+shift+backspace"},
    {"path": "Bookmarks > Bookmark Manager"},
    {"path": "Edit > Find > Find…", "keys": "cmd+f"},
    {"path": "bad", "keys": "cmd+x"},  # no menu it sits in: not a command
    {"path": "File > Odd", "keys": "cmd+`rm"},  # keys the grammar has no name for: listed without
]


# ------------------------------------------------------------------ menus
def test_an_apps_menu_commands_are_kept_and_found_by_name():
    m = Menus()
    m.learn("Google Chrome", MENUS)
    assert m.known("google chrome") and not m.known("Safari")
    assert len(m.commands("Google Chrome")) == 8
    assert m.find("Google Chrome", "new incognito window").keys == "cmd+shift+n"
    assert m.find("Google Chrome", "Zoom in").keys == "cmd+plus"
    assert m.find("Google Chrome", "find").keys == "cmd+f"
    assert m.find("Google Chrome", "zoom") is None and m.find("Safari", "zoom in") is None
    assert next(c for c in m.commands("Google Chrome") if c.title == "Odd").keys == ""


def test_the_model_is_told_the_commands_with_those_the_request_is_about_first():
    m = Menus()
    m.learn("Google Chrome", MENUS)
    told = m.told("Google Chrome", "show the bookmarks bar")
    assert told.startswith("Google Chrome's own menu commands")
    assert told.index("Always Show Bookmarks Bar (cmd+shift+b)") < told.index("New Tab (cmd+t)")
    assert "Bookmark Manager;" in told or told.endswith("Bookmark Manager")  # one without keys: by its menu


# ------------------------------------------------------------------ the notebook
def outcome(request, attempts, ended="done", app="Google Chrome"):
    return Outcome(request=request, app=app, attempts=attempts, ended=ended, model_calls=len(attempts))


def test_what_worked_after_what_did_not_is_a_note_for_the_next_time(tmp_path):
    nb = Notebook(tmp_path)
    bad = Attempt(['click @"Search"', 'type "Mr. Brightside"', "press enter"], False, "typed into Tab search")
    good = Attempt(['open "https://www.youtube.com/results?search_query=Mr.+Brightside"'], True)
    note = nb.record(outcome("play Mr. Brightside on YouTube", [bad, good]))
    assert note["kind"] == "fix" and "worked" in note["text"] and "did not" in note["text"]
    assert 'Mr. Brightside"' not in note["text"].split("did not")[0].split("worked.")[1]  # typed text is left out
    told = Notebook(tmp_path).told("Google Chrome", "play Wonderwall on YouTube")  # read back from the file
    assert told and "search_query" in told[0]
    assert nb.told("Google Chrome", "close this tab") == []  # another request: nothing to say
    assert nb.told("Notes", "play Wonderwall on YouTube") == []  # another app: never


def test_a_miss_is_noted_and_replaced_when_the_request_later_works(tmp_path):
    nb = Notebook(tmp_path)
    nb.record(outcome("open the downloads page", [Attempt(['click @"Downloads"'], True)], ended="corrected"))
    assert nb.notes("Google Chrome")[0]["kind"] == "miss"
    assert "the user said it was wrong" in nb.told("Google Chrome", "open the downloads page")[0]
    nb.record(outcome("open the downloads page", [Attempt(["press cmd+shift+j"], True)]))
    kinds = [n["kind"] for n in nb.notes("Google Chrome")]
    assert kinds == ["way"]
    nb.record(outcome("open the downloads page", [Attempt(["press cmd+shift+j"], True)]))
    assert nb.notes("Google Chrome")[0]["n"] == 2  # seen again: counted, not listed twice


def test_requests_that_needed_no_model_teach_nothing_and_notes_can_be_forgotten(tmp_path):
    nb = Notebook(tmp_path)
    assert nb.record(outcome("open chrome", [Attempt(['open "Google Chrome"'], True, quick=True)])) is None
    nb.record(outcome("make it bigger", [Attempt(["press cmd+plus"], True)]))
    assert nb.forget("Google Chrome") == 1 and nb.notes("Google Chrome") == []
    assert oct((tmp_path / "notebook.json").stat().st_mode & 0o777) == "0o600"


# ------------------------------------------------------------------ the backend reports each request
def test_each_finished_request_is_handed_over_with_how_it_went(monkeypatch):
    lines = ['click @"Downloads"']

    async def go():
        b, _ = backend(
            monkeypatch,
            act(lines, True, call_id="c1"),
            act(["press cmd+shift+j"], True, call_id="c2"),
            said("ok"),
            heard=["open the downloads page", "no, not that. the downloads page", "thanks"],
        )
        seen = []
        b.bind(learned=seen.append, app=lambda: "Google Chrome")
        await speak(b)
        await settle(b)
        await b.send_tool_result("c1", "act", {"ok": True})
        await speak(b)
        await settle(b)
        await b.send_tool_result("c2", "act", {"ok": True})
        await speak(b)
        await settle(b)
        await b.close()
        return seen

    first, second = asyncio.run(go())
    assert (first.request, first.ended, first.app) == ("open the downloads page", "corrected", "Google Chrome")
    assert first.attempts == [Attempt(lines, True)] and first.model_calls == 1
    assert second.ended == "done" and second.good and second.worked() == ["press cmd+shift+j"]


def test_a_request_that_went_in_circles_ends_as_stuck(monkeypatch):
    lines = ['click @"Search"', 'type "x"']

    async def go():
        b, _ = backend(
            monkeypatch,
            act(lines, call_id="c1"),
            act(lines, call_id="c2"),
            act(lines, call_id="c3"),
            heard=["search x"],
        )
        seen = []
        b.bind(learned=seen.append)
        await speak(b)
        await settle(b)
        await b.send_tool_result("c1", "act", {"ok": True})
        for _ in range(4):
            await asyncio.sleep(0)
            await settle(b)
        await b.close()
        return seen

    (out,) = asyncio.run(go())
    assert out.ended == "stuck" and not out.good


def test_what_is_known_about_the_app_rides_with_the_request_only(monkeypatch):
    async def go():
        b, chat = backend(monkeypatch, said("ok"), heard=["show the bookmarks bar"])

        async def brief(text):
            return "Google Chrome's own menu commands: View > Always Show Bookmarks Bar (cmd+shift+b)"

        b.bind(brief=brief, context=lambda: "front app: Google Chrome")
        await speak(b)
        await settle(b)
        return chat.payloads[0]["messages"][-1]

    text = local_omni._text_of(asyncio.run(go()))
    assert text.startswith(
        "show the bookmarks bar\n[Freefall] front app: Google Chrome\n[Freefall] Google Chrome's own"
    )


# ------------------------------------------------------------------ the whole thing, in a session
async def learning(monkeypatch):
    s, heard, model = await live(monkeypatch)
    asked = []

    async def ax_query(menus=False):
        asked.append(menus)
        s.ax_windows, s.ax_frame = [list(CHROME)], [W, H]
        if menus:
            s.ax_menus, s.ax_app = MENUS, "Google Chrome"
        return AX

    s.ax_query = ax_query
    s.live.resolver.ax_query = ax_query
    return s, heard, model, asked


async def say(s, heard, text):
    heard.texts.append(text)
    b = s.live.backend
    await speak(b)
    await settle(b)
    for _ in range(20):
        await asyncio.sleep(0.01)
    await settle(b)


def test_a_menu_command_said_by_name_runs_as_its_shortcut_once_the_menus_are_read(monkeypatch):
    async def go():
        s, heard, model, asked = await learning(monkeypatch)
        try:
            model.replies.append([{"choices": [{"delta": {"content": "Done."}}]}])
            await say(s, heard, "What is on this page?")  # the model's turn: the menus are read for it
            first = model.payloads[-1]["messages"][-1]
            await say(s, heard, "Zoom in.")
            await say(s, heard, "Clear browsing data")  # one that clears: never by name alone
            return asked, local_omni._text_of(first), len(model.payloads), s.live.backend.quick_turns
        finally:
            await s.live_stop()

    asked, first, calls, quick_turns = run(go())
    assert True in asked and "New Incognito Window (cmd+shift+n)" in first
    assert quick_turns == 1  # "zoom in" took no model call
    assert calls == 2  # the question, and "clear browsing data" (left to the model)


def test_remember_that_goes_to_the_users_own_notes_for_the_app_and_rides_with_later_requests(monkeypatch, tmp_path):
    async def go():
        s, heard, model, _ = await learning(monkeypatch)
        s.cfg.data_dir = str(tmp_path)
        try:
            await say(s, heard, "Remember that I always want the bookmarks bar hidden.")
            model.replies.append([{"choices": [{"delta": {"content": "ok"}}]}])
            await say(s, heard, "what should the window look like?")
            return (
                [e for e in s.live.trace],
                local_omni._text_of(model.payloads[-1]["messages"][-1]),
                len(model.payloads),
            )
        finally:
            await s.live_stop()

    _, text, calls = run(go())
    assert calls == 1 and "The user's own notes for Google Chrome: I always want the bookmarks bar hidden" in text
    assert json.loads((tmp_path / "app-notes.json").read_text())


def test_finished_requests_are_written_down_for_evaluation_and_training(monkeypatch):
    async def go():
        s, heard, model, _ = await learning(monkeypatch)
        try:
            await say(s, heard, "Open Chrome.")  # needs no model: an example, not a note
            await say(s, heard, "thanks")
            return learn.root(s.cfg.data_dir)
        finally:
            await s.live_stop()

    folder = run(go())
    rows = [json.loads(l) for l in (folder / "examples.jsonl").read_text().splitlines()]
    assert rows[0]["request"] == "Open Chrome." and rows[0]["attempts"][0]["quick"] is True
    assert rows[0]["ended"] == "done" and "front app" in rows[0]["context"]
    assert not (folder / "notebook.json").exists()


def test_live_learn_off_reads_and_writes_nothing(monkeypatch):
    async def go():
        s, heard, model = await live(monkeypatch, live_learn=False)
        try:
            await say(s, heard, "Open Chrome.")
            await say(s, heard, "thanks")
            return s.live.learner, learn.root(s.cfg.data_dir)
        finally:
            await s.live_stop()

    learner, folder = run(go())
    assert learner is None and not folder.exists()


def test_an_apps_own_keys_win_over_the_general_ones_and_its_menus_are_written_down(monkeypatch):
    """ "New window" is cmd+n nearly everywhere and cmd+shift+n in VS Code."""

    async def go():
        s, heard, model, _ = await learning(monkeypatch)
        s.state["frontmost_app"] = "Visual Studio Code"
        menus = [{"path": "File > New Window", "keys": "cmd+shift+n"}, {"path": "File > New Tab", "keys": "cmd+t"}]

        async def ax_query(menus_wanted=False, menus=None):
            s.ax_windows, s.ax_frame = [list(CHROME)], [W, H]
            s.ax_menus, s.ax_app = MENUS_VS, "Visual Studio Code"
            return AX

        MENUS_VS = menus
        s.ax_query = lambda menus=False: ax_query(menus)
        try:
            model.replies.append([{"choices": [{"delta": {"content": "A file."}}]}])
            await say(s, heard, "What is this file?")
            await say(s, heard, "new window")
            acts = [e for e in s.live.trace if e.get("tool") == "act"]
            return acts, learn.root(s.cfg.data_dir)
        finally:
            await s.live_stop()

    acts, folder = run(go())
    assert json.loads((folder / "menus.json").read_text())["Visual Studio Code"][0]["keys"] == "cmd+shift+n"
    assert "cmd+shift+n" in json.dumps(acts) and '"press cmd+n"' not in json.dumps(acts)


# ------------------------------------------------------------------ from a session with Chrome, Kimi and Grok Bot
KIMI = [
    dict(role="AXButton", title="New chat", x=60, y=120, w=120, h=24),
    dict(role="AXButton", title="Kimi 3.2.35 update ready", x=80, y=668, w=150, h=24),
    dict(role="AXButton", title="Plugins", x=20, y=668, w=50, h=24),
    dict(role="AXTextArea", placeholder="Ask anything", x=400, y=600, w=500, h=60),
    dict(role="AXStaticText", title="Good evening", x=500, y=200, w=200, h=30),
]


def test_the_model_is_told_what_is_on_screen_by_name_with_what_the_request_is_about_first(monkeypatch):
    async def go():
        s, heard, model, _ = await learning(monkeypatch)

        async def ax_query(menus=False):
            s.ax_windows, s.ax_frame, s.ax_app = [list(CHROME)], [W, H], "Kimi"
            return KIMI

        s.ax_query = ax_query
        s.live.resolver.ax_query = ax_query
        try:
            model.replies.append([{"choices": [{"delta": {"content": "ok"}}]}])
            await say(s, heard, "There's an update button. Can you update?")
            return local_omni._text_of(model.payloads[-1]["messages"][-1])
        finally:
            await s.live_stop()

    text = run(go())
    line = next(l for l in text.splitlines() if "On screen now" in l)
    assert line.index('button "Kimi 3.2.35 update ready"') < line.index('button "New chat"')
    assert 'textarea "Ask anything"' in line and "Good evening" not in line


def test_a_name_that_is_also_an_app_can_still_be_a_thing_in_the_window(monkeypatch):
    """ "Settings" inside Kimi was refused as "an app on this Mac (System Settings)"."""

    async def go():
        s, heard, model, _ = await learning(monkeypatch)
        try:
            agent = s.live
            agent._apps = lambda: [learn_apps.App("System Settings", True), learn_apps.App("ChatGPT", True)]
            return await agent._an_app_not_a_control("Settings"), await agent._an_app_not_a_control("ChatGPT")
        finally:
            await s.live_stop()

    from freefall import apps as learn_apps

    settings, chatgpt = run(go())
    assert settings is None and chatgpt is not None and "is an app on this Mac" in chatgpt


def test_quitting_is_checked_and_pressed_again_only_while_the_same_app_is_in_front(monkeypatch):
    """Chrome wants cmd+q twice; Freefall pressed once and said "Quit Google Chrome"."""

    async def go(fronts):
        s, heard, model, _ = await learning(monkeypatch)
        seen = iter(fronts)
        pressed = []

        async def ax_query(menus=False):
            s.ax_windows, s.ax_frame = [list(CHROME)], [W, H]
            s.ax_app = next(seen)
            return AX

        async def live_act(lines):
            pressed.extend(lines)
            return [f"{l} (ok)" for l in lines]

        s.ax_query = ax_query
        s.live_act = live_act
        monkeypatch.setattr("freefall.live.agent.asyncio.sleep", _no_sleep)
        try:
            out = await s.live.tool_act(["press cmd+q"])
            return out, pressed
        finally:
            await s.live_stop()

    out, pressed = run(go(["Google Chrome", "Finder"]))  # gone after one press
    assert out["ok"] and pressed == ["press cmd+q"]
    out, pressed = run(go(["Google Chrome", "Google Chrome", "Finder"]))  # wanted it twice
    assert out["ok"] and pressed == ["press cmd+q", "press cmd+q"]
    out, pressed = run(go(["Pages", "Pages", "Pages"]))  # asking about unsaved changes
    assert not out["ok"] and "still open" in out["error"] and pressed == ["press cmd+q", "press cmd+q"]


async def _no_sleep(*a, **k):
    return None
