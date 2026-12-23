"""Opening apps by the name people say, desktops, and Mac keys in Live.

`open "Chrome"` came back open_not_found: the client opens an app only by its
bundle's exact name ("Google Chrome"), in five folders, and the model was
never told what is installed. The brain runs on the same Mac, so it reads the
application folders and translates the name."""

from __future__ import annotations

import asyncio
import os

import pytest

from freefall import apps
from freefall.commands import Command, parse_line
from freefall.live import agent as agent_module
from freefall.live import quick

W, H = 1280, 800
USER_APPS = [
    "Google Chrome", "Safari", "Visual Studio Code", "Microsoft Word", "Microsoft Excel", "zoom.us", "Slack",
    "Telegram", "WhatsApp", "Xcode", "Spotify", "iTerm", "1Password", "ChatGPT",
]  # fmt: skip
SYSTEM_APPS = [
    "Music", "Notes", "Mail", "Calculator", "System Settings", "TextEdit", "Photo Booth", "App Store", "Messages",
    "QuickTime Player", "Preview", "TV",
]  # fmt: skip


@pytest.fixture
def mac(tmp_path):
    """A small Mac: application folders with bundles in them."""

    def make(path):
        os.makedirs(str(tmp_path) + path, exist_ok=True)

    for name in USER_APPS:
        make(f"/Applications/{name}.app")
    for name in SYSTEM_APPS:
        make(f"/System/Applications/{name}.app")
    for name in ("Terminal", "Activity Monitor"):
        make(f"/System/Applications/Utilities/{name}.app")
    make("/Applications/Adobe Photoshop 2026/Adobe Photoshop 2026.app")  # one folder down: open cannot reach it
    make("/System/Library/CoreServices/Finder.app")
    make("/Users/v/Applications/Chrome Apps.localized")
    make("/Applications/.hidden.app")
    return apps.installed(home="/Users/v", root=str(tmp_path))


def test_the_application_folders_are_read_for_names_only(mac):
    names = [a.name for a in mac]
    assert "Google Chrome" in names and "Terminal" in names and ".hidden" not in names
    reach = {a.name: a.reachable for a in mac}
    assert reach["Safari"] and reach["Terminal"] and not reach["Finder"] and not reach["Adobe Photoshop 2026"]
    # The user's own apps come first in what a model is shown, and only ones open can reach.
    listed = apps.listing(mac).split(", ")
    assert listed.index("Google Chrome") < listed.index("Calculator") < listed.index("Terminal")
    assert "Finder" not in listed and "Adobe Photoshop 2026" not in listed
    assert len(apps.listing(mac, chars=40)) <= 40


@pytest.mark.parametrize(
    ("said", "name"),
    [
        ("Safari", "Safari"),
        ("safari.", "Safari"),
        ("chrome", "Google Chrome"),  # a word of its name
        ("the Chrome app", "Google Chrome"),
        ("vs code", "Visual Studio Code"),  # what people call it
        ("VSCode", "Visual Studio Code"),
        ("word", "Microsoft Word"),
        ("excel", "Microsoft Excel"),
        ("settings", "System Settings"),
        ("System Preferences", "System Settings"),  # its name before macOS 13
        ("zoom", "zoom.us"),
        ("calc", "Calculator"),  # the start of its name
        ("whats app", "WhatsApp"),  # one name said as two words
        ("text edit", "TextEdit"),
        ("x code", "Xcode"),
        ("one password", "1Password"),
        ("saffari", "Safari"),  # speech recognition's spelling
        ("telegramm", "Telegram"),
        ("quicktime", "QuickTime Player"),
        ("activity monitor", "Activity Monitor"),
        ("photo booth", "Photo Booth"),
        ("Music", "Music.app"),  # "music" alone is a folder to the client: the bundle is named
        ("finder", "~"),  # no app open reaches: a Finder window is
        ("Downloads", "Downloads"),  # a folder of the home directory stays one
        ("~/Music", "~/Music"),
        ("/Applications", "/Applications"),
    ],
)
def test_the_name_people_say_becomes_the_name_open_needs(mac, said, name):
    assert apps.open_name(said, mac) == (name, None)


def test_an_app_that_is_not_there_is_said_to_be_not_there_with_what_is(mac):
    name, why = apps.open_name("figma", mac)
    assert name is None and "no app called 'figma'" in why and 'type "figma"' in why  # and how Spotlight would open it
    name, why = apps.open_name("chromium", mac)
    assert name is None and "Google Chrome" in why  # installed with a name like it
    # Installed, but where open does not look: say so, with the exact name for Spotlight.
    name, why = apps.open_name("photoshop", mac)
    assert name is None and why.startswith("Adobe Photoshop 2026 is installed") and "cmd+space" in why


def test_two_apps_that_fit_equally_are_nobodys_guess(tmp_path):
    for name in ("Affinity Photo", "Affinity Publi"):
        os.makedirs(f"{tmp_path}/Applications/{name}.app")
    found = apps.installed(home="/Users/v", root=str(tmp_path))
    assert apps.find("affinity", found) is None
    assert apps.find("affinity photo", found).name == "Affinity Photo"


def test_without_a_list_of_apps_names_pass_as_written():
    assert apps.open_name("chrome", []) == ("chrome", None)
    assert apps.installed(root="") == [] or os.uname().sysname == "Darwin"  # off macOS there is nothing to read


# ------------------------------------------------------------------ in Live
async def _live(monkeypatch, mac, **kw):
    from test_live_session_fixes import live

    monkeypatch.setattr(agent_module.apps, "installed", lambda: mac)
    return await live(monkeypatch, **kw)


def test_live_opens_an_app_by_the_name_that_was_said(monkeypatch, mac):
    async def go():
        s, _, _ = await _live(monkeypatch, mac)
        try:
            a = s.live
            ok = [await a._resolve_line(line) for line in ('open "chrome"', 'open "VS Code"', 'open "Finder"')]
            link = await a._resolve_line('open "https://apple.com"')
            missing = await a._resolve_line('open "figma"')
            ran = await a.tool_act(['open "chrome"', "press cmd+t"])
            return ok, link, missing, ran, a.backend._system
        finally:
            await s.live_stop()

    ok, link, missing, ran, system = asyncio.run(go())
    assert [r for r, _ in ok] == ['open "Google Chrome"', 'open "Visual Studio Code"', 'open "~"']
    assert link == ('open "https://apple.com"', None)
    assert missing[0] is None and "no app called 'figma'" in missing[1]
    assert ran["ok"] is True and ran["done"][0].startswith('open "Google Chrome"')
    # A model you host is told what is installed (it stays on this Mac).
    assert "Apps on this Mac" in system and "Google Chrome, " in system and "Visual Studio Code" in system


def test_a_spoken_open_is_translated_too_and_a_missing_app_goes_to_the_model(monkeypatch, mac):
    async def go():
        s, _, _ = await _live(monkeypatch, mac)
        try:
            q = s.live._quick
            return (
                await q("open chrome and go to apple.com"),
                await q("switch to VS Code"),
                await q("open the music folder"),
                await q("open Music"),
                await q("open figma"),
            )
        finally:
            await s.live_stop()

    chain, code, folder, music, missing = asyncio.run(go())
    assert chain == ['open "Google Chrome"', "wait 700", 'open "https://apple.com"']
    assert code == ['open "Visual Studio Code"']
    assert folder == ['open "~/Music"'] and music == ['open "Music.app"']
    assert missing is None


@pytest.mark.parametrize(
    ("said", "lines"),
    [
        ("swipe left", ["press control+right"]),  # a swipe moves the picture: left shows the desktop on the right
        ("swipe right", ["press control+left"]),
        ("next desktop", ["press control+right"]),
        ("go to the previous screen", ["press control+left"]),
        ("switch to the desktop on the left", ["press control+left"]),
        ("swipe left twice", ["press control+right", "press control+right"]),
        ("mission control", ["press control+up"]),
        ("show all windows", ["press control+down"]),
        ("switch apps", ["press cmd+tab"]),
        ("force quit", ["press cmd+option+escape"]),
        ("lock the screen", ["press control+cmd+q"]),
        ("take a screenshot of an area", ["press cmd+shift+4"]),
        ("record the screen", ["press cmd+shift+5"]),
    ],
)
def test_desktops_and_other_keys_that_belong_to_the_mac(said, lines):
    p = quick.plan(said, platform="macos", width=W, height=H)
    assert p.lines == lines and p.system
    assert all(isinstance(parse_line(l, width=W, height=H), Command) for l in p.lines)
    assert quick.plan(said, platform="windows", width=W, height=H) is None  # Mac keys only


def test_finder_keys_mean_it_only_in_the_finder():
    plan = lambda said, app: quick.plan(said, platform="macos", app=app, width=W, height=H)  # noqa: E731
    assert plan("new folder", "Finder").lines == ["press cmd+shift+n"]
    assert plan("get info", "Finder").lines == ["press cmd+i"]
    assert plan("new folder", "Safari") is None and plan("get info", None) is None
    assert not plan("new folder", "Finder").system and not plan("copy", "Finder").system


def test_in_background_mode_a_system_key_is_explained_instead_of_sent(monkeypatch, mac):
    """Sent, it would do nothing, and the user would be told it was done."""

    async def go():
        s, heard, model = await _live(monkeypatch, mac)
        try:
            s.mode = "background"
            said = await s.live._quick("swipe left")
            fine = await s.live._quick("close this tab")
            context = s.live._context()
            s.mode = "drive"
            return said, fine, context, await s.live._quick("swipe left")
        finally:
            await s.live_stop()

    said, fine, context, drive = asyncio.run(go())
    assert said == agent_module.SYSTEM_KEY_IN_BACKGROUND and "Drive mode" in said
    assert fine == ["press cmd+w"] and "background mode" in context and "Spotlight" in context
    assert drive == ["press control+right"]


def test_an_answer_from_the_quick_path_is_shown_and_kept_without_a_model_call(monkeypatch, mac):
    from freefall.live import local_omni
    from test_live_quick import backend, drain, speak

    async def go():
        b, chat = backend(monkeypatch, heard=["swipe left"])

        async def hook(text):
            return "That needs Drive mode."

        b.bind(quick=hook)
        await speak(b)
        return chat.payloads, drain(b), b._history

    payloads, events, history = asyncio.run(go())
    assert payloads == []
    assert [e.text for e in events if e.kind == "transcript_out"] == ["That needs Drive mode."]
    assert [m["role"] for m in history] == ["user", "assistant"] and history[1]["content"] == "That needs Drive mode."
    assert local_omni._is_request(history[0])


# ------------------------------------------------------------------ an app is not a button in the browser
GOOGLE_PAGE = [
    dict(role="AXButton", label="Google apps", x=900, y=120, w=30, h=30),
    dict(role="AXLink", title="Gmail", x=760, y=120, w=40, h=20),
    dict(role="AXTextField", label="Search Google or type a URL", x=100, y=400, w=500, h=40),
]


def test_the_chatgpt_app_is_not_chromes_google_apps_button():
    """ "Open the ChatGPT app" with Chrome in front: the target "ChatGPT app"
    matched the Google apps button on the word "app", it was clicked, and the
    reply said "ChatGPT app opened." The same again for closing it."""
    from freefall.live.resolve import match_ax

    for target in ("ChatGPT app", "the ChatGPT app icon", "close button for ChatGPT app", "Slack application"):
        assert match_ax(target, GOOGLE_PAGE) is None, target
    # The button is still found by its own name, and by the kind word alone.
    for target in ("Google apps", "the Google apps button", "apps"):
        assert match_ax(target, GOOGLE_PAGE)[0]["label"] == "Google apps", target
    # A control that does carry the name still matches.
    named = [*GOOGLE_PAGE, dict(role="AXLink", title="ChatGPT", x=300, y=600, w=80, h=20)]
    assert match_ax("ChatGPT app", named)[0]["title"] == "ChatGPT"


def test_close_an_app_quits_it_and_only_when_it_is_an_app(monkeypatch, mac):
    async def go():
        s, _, _ = await _live(monkeypatch, mac)
        try:
            q = s.live._quick
            return (
                await q("Close the chat GPT app"),
                await q("close Safari"),
                await q("quit zoom"),
                await q("close the door"),
                await q("close the sidebar"),
                await q("close this tab"),
            )
        finally:
            await s.live_stop()

    chatgpt, safari, zoom, door, sidebar, tab = asyncio.run(go())
    assert chatgpt == ['open "ChatGPT"', "wait 700", "press cmd+q"]
    assert safari == ['open "Safari"', "wait 700", "press cmd+q"]
    assert zoom == ['open "zoom.us"', "wait 700", "press cmd+q"]
    assert door is None and sidebar is None  # no such app: the model reads it
    assert tab == ["press cmd+w"]


def test_a_click_on_an_app_by_name_is_answered_with_how_to_open_it(monkeypatch, mac):
    """It kept looking for ChatGPT inside Chrome: it was never told that ChatGPT is an app of its own."""

    async def go():
        s, _, _ = await _live(monkeypatch, mac)
        try:
            a = s.live
            wrong = [await a._resolve_line(line) for line in ('click @"ChatGPT app"', 'double @"the Slack icon"')]
            real = await a._resolve_line('click @"Search button"')  # a control of the window: as ever
            s.state["frontmost_app"] = "ChatGPT"
            inside, err = await a._resolve_line(
                'click @"ChatGPT"'
            )  # in its own window it is no longer "an app, not a control"
            return wrong, real, err
        finally:
            await s.live_stop()

    wrong, real, err = asyncio.run(go())
    for resolved, why in wrong:
        assert resolved is None and "is an app on this Mac" in why and "nothing was clicked" in why
    assert 'open "ChatGPT"' in wrong[0][1] and "press cmd+q" in wrong[0][1] and "Google Chrome's window" in wrong[0][1]
    assert 'open "Slack"' in wrong[1][1]
    assert real == ("click 700 68", None)
    assert "is an app on this Mac" not in (err or "")


def test_only_a_whole_name_makes_a_target_an_app(mac):
    assert apps.named("the ChatGPT app", mac).name == "ChatGPT"
    assert apps.named("chat gpt icon", mac).name == "ChatGPT"
    assert apps.named("VS Code window", mac).name == "Visual Studio Code"
    for control in ("Search button", "chrome menu", "new chat", "notes field", "send", "saffari"):
        assert apps.named(control, mac) is None, control


# ------------------------------------------------------------------ doing something in another app
def test_a_request_for_another_app_opens_it_first_then_the_model_goes_on(monkeypatch, mac):
    """ "Ask ChatGPT a question" with Chrome in front: it could not work out
    where ChatGPT was. The app is opened at once; the model gets the request
    with ChatGPT on screen."""
    from test_live_quick import silence, tone
    from test_live_session_fixes import act

    async def go():
        s, heard, model = await _live(monkeypatch, mac)
        try:
            q = s.live._quick
            lead = await q("Ask ChatGPT what the capital of Peru is.")
            others = [
                await q("search for jazz in Spotify"),
                await q("Open Notes and write a shopping list"),
                await q("ask chat GPT to summarize this"),
            ]
            nothing = [await q("tell me a joke"), await q("what is on the screen"), await q("ask Figma to export this")]
            s.state["frontmost_app"] = "ChatGPT"
            already = await q("Ask ChatGPT what the capital of Peru is.")  # it is in front: the model just does it
            s.state["frontmost_app"] = "Google Chrome"
            # Spoken: the open runs with no model call, then one call does the rest.
            model.replies.append(act(['click @"Search"', 'type "What is the capital of Peru?"'], done=True))
            heard.texts.append("Ask ChatGPT what the capital of Peru is.")
            s.live.metrics.tool_calls.clear()
            s.live.feed_audio(tone(0.5))
            s.live.feed_audio(silence(0.7))
            for _ in range(800):
                await asyncio.sleep(0.01)
                if len(model.payloads) == 1 and not s.live.tasks and not s.live.backend._busy():
                    break
            ran = [c["args"].get("lines") for c in s.live.metrics.tool_calls]
            return lead, others, nothing, already, ran, model.payloads
        finally:
            await s.live_stop()

    lead, others, nothing, already, ran, payloads = asyncio.run(go())
    assert lead == ['open "ChatGPT"'] and lead.more is True
    assert others == [['open "Spotify"'], ['open "Notes"'], ['open "ChatGPT"']]
    assert nothing == [None, None, None] and already is None
    assert ran[0] == ['open "ChatGPT"'] and len(ran) == 2 and len(payloads) == 1
    messages = payloads[0]["messages"]
    assert [m["role"] for m in messages[-4:]] == ["user", "assistant", "tool", "user"]
    note = " ".join(p.get("text", "") for p in messages[-1]["content"] if p["type"] == "text")
    assert "remaining steps" in note and "capital of Peru" in note  # the request, again, with the new screen
    assert "done" not in messages[-3]["tool_calls"][0]["function"]["arguments"]


def test_the_message_field_is_found_when_the_window_has_one_field():
    """The model says "message field"; ChatGPT's own field says "Ask anything"."""
    from freefall.live.resolve import match_ax

    chat = [
        dict(role="AXButton", label="New chat", x=10, y=10, w=30, h=30),
        dict(role="AXTextArea", placeholder="Ask anything", x=300, y=700, w=600, h=40),
        dict(role="AXButton", label="Send", x=910, y=700, w=30, h=30),
    ]
    for target in ("message field", "the text box", "chat input", "the prompt field"):
        found = match_ax(target, chat)
        assert found is not None and found[0]["placeholder"] == "Ask anything", target
    assert match_ax("Ask anything", chat)[0]["placeholder"] == "Ask anything"
    two = [*chat, dict(role="AXTextField", placeholder="Search chats", x=10, y=60, w=200, h=24)]
    assert match_ax("message field", two) is None  # two fields: which one is not this function's guess
    assert match_ax("search field", two)[0]["placeholder"] == "Search chats"
    assert match_ax("the Send button", chat)[0]["label"] == "Send"


def test_a_spoken_yes_answers_the_confirmation_only_when_that_is_turned_on(monkeypatch, mac):
    async def go(on: bool):
        s, _, _ = await _live(monkeypatch, mac, live_voice_confirm=on)
        try:
            answers = []
            s.resolve = lambda key, value: answers.append((key, value))
            before = await s.live._aside("yes")  # nothing is being asked
            s.confirming = "k1"
            taken = [
                await s.live._aside(t)
                for t in ("Yes.", "go ahead", "No", "cancel that", "yes and delete the rest", "open Safari")
            ]
            return before, taken, answers
        finally:
            await s.live_stop()

    assert asyncio.run(go(False)) == (False, [False] * 6, [])
    before, taken, answers = asyncio.run(go(True))
    assert before is False and taken == [True, True, True, True, False, False]
    assert answers == [("k1", True), ("k1", True), ("k1", False), ("k1", False)]


def test_an_answer_to_a_confirmation_is_not_a_new_request(monkeypatch):
    """The action waiting for the answer goes on; its result is still read."""
    from freefall.live import local_omni
    from test_live_quick import backend, drain, settle, speak
    from test_live_session_fixes import act, said

    async def go():
        b, chat = backend(monkeypatch, act(["press enter"]), said("Sent."), heard=["send it", "yes"])
        asked = []

        async def aside(text):
            asked.append(text)
            return text == "yes"

        b.bind(aside=aside)
        await speak(b)
        await settle(b)
        drain(b)
        await speak(b)  # "yes", while the act call waits on the confirmation
        assert len(chat.payloads) == 1 and b._awaiting == {"c1"}  # still the same call, not answered for it
        await b.send_tool_result("c1", "act", {"ok": True, "done": ["press return (ok)"]})
        await settle(b)
        return asked, chat.payloads, b._history

    asked, payloads, history = asyncio.run(go())
    assert asked == ["send it", "yes"] and len(payloads) == 2
    assert [m["role"] for m in history] == ["user", "assistant", "tool", "user", "assistant"]
    assert sum(local_omni._is_request(m) for m in history) == 1  # "yes" is in no message


# ------------------------------------------------------------------ "it just got stuck there"
def test_a_request_that_needed_no_model_is_answered_once_it_ran(monkeypatch):
    """ "Open the ChatGPT app": it ran, and nothing said so. The user's own
    words stayed in the bubble with the cursor blinking, as if it were stuck."""
    from test_live_quick import backend, drain, speak

    async def go(result):
        b, chat = backend(
            monkeypatch, [{"choices": [{"delta": {"content": "I could not."}}]}], heard=["open the chat GPT app"]
        )

        async def hook(text):
            steps = quick.Steps(['open "ChatGPT"'])
            steps.said = quick.summary(steps)
            return steps

        b.bind(quick=hook)
        await speak(b)
        call = next(e for e in drain(b) if e.kind == "tool_call")
        await b.send_tool_result(call.call_id, "act", result)
        if b._reply is not None:
            await b._reply
        return [e.text for e in drain(b) if e.kind == "transcript_out"], len(chat.payloads), b._history[-1]

    said, calls, last = asyncio.run(go({"ok": True, "done": ['open "ChatGPT" (ok)']}))
    assert said == ["Opened ChatGPT."] and calls == 0 and last == {"role": "assistant", "content": "Opened ChatGPT."}
    # It did not run: nothing is claimed, and the model is asked with the error.
    said, calls, _ = asyncio.run(go({"ok": False, "done": [], "error": "open_not_found"}))
    assert said == ["I could not."] and calls == 1


def test_what_was_done_is_said_in_a_few_plain_words():
    assert quick.summary(['open "ChatGPT"']) == "Opened ChatGPT."
    assert quick.summary(['open "ChatGPT"', "wait 700", "press cmd+q"]) == "Quit ChatGPT."
    assert quick.summary(['open "Safari"', "wait 700", 'open "https://www.apple.com/mac"']) == "Opened apple.com."
    assert quick.summary(['open "~/Downloads"']) == "Opened the Downloads folder."
    assert quick.summary(["press cmd+w"]) == "Done."
    behind = quick.summary(['open "ChatGPT"'], background=True)
    assert behind.startswith("Opened ChatGPT.") and "Background mode" in behind and "Drive" in behind
    assert "Background" not in quick.summary(['open "https://apple.com"'], background=True)  # a page does come up


def test_working_in_another_app_is_not_attempted_blind_in_background_mode(monkeypatch, mac):
    async def go():
        s, _, _ = await _live(monkeypatch, mac)
        try:
            s.mode = "background"
            return await s.live._quick("ask ChatGPT what the capital of Peru is"), await s.live._quick("open ChatGPT")
        finally:
            await s.live_stop()

    ask, plain = asyncio.run(go())
    assert isinstance(ask, str) and "Drive mode" in ask and "ChatGPT" in ask
    assert plain == ['open "ChatGPT"'] and "Background mode" in plain.said


def test_a_spoken_turn_that_fails_does_not_leave_live_deaf(monkeypatch, mac):
    """The loop that feeds the microphone to the backend ended on the first
    error in a spoken turn: Live went on showing Listening and heard nothing."""

    async def go():
        s, heard, model = await _live(monkeypatch, mac)
        try:
            a = s.live
            real, calls = a.backend.send_audio, []

            async def flaky(pcm, rate):
                calls.append(len(pcm))
                if len(calls) == 1:
                    raise RuntimeError("boom")
                return await real(pcm, rate)

            a.backend.send_audio = flaky
            a.feed_audio(b"\0\0" * 2400)
            a.feed_audio(b"\0\0" * 2400)
            for _ in range(100):
                await asyncio.sleep(0.01)
                if len(calls) == 2:
                    break
            return len(calls), a.loops[2].done(), a.metrics.errors
        finally:
            await s.live_stop()

    calls, ended, errors = asyncio.run(go())
    assert calls == 2 and not ended and errors and errors[0].startswith("audio: RuntimeError")


# ------------------------------------------------------------------ what was really said (from a session's log)
SAID = [
    # (as the speech recognizer wrote it, what should run without the model; None: the model's)
    ("Can you open Chrome?", ['open "Google Chrome"']),
    ("Open Chrome.", ['open "Google Chrome"']),
    ("Can you open the chat GPT app?", ['open "ChatGPT"']),
    ("Can you go to the chat GPT app now?", ['open "ChatGPT"']),
    ("Can you move over to the chat GPT app?", ['open "ChatGPT"']),
    ("Close the chat GPT app", ['open "ChatGPT"', "wait 700", "press cmd+q"]),
    ("Uh now can you uh close the chat GPT app?", ['open "ChatGPT"', "wait 700", "press cmd+q"]),
    ("Can you open a new tab?", ["press cmd+t"]),
    # Something to do in ChatGPT: it is opened, and the model goes on there.
    ("Ask chat GPT how to install free fall on Mac.", "ChatGPT"),
    ("Open a new chat in chat GPT.", "ChatGPT"),
    # The model's.
    ("What do you see in the browser?", None),
    ("What are the different tabs?", None),
    ("Can you open can you close the chat GPT app?", None),
    ("Can you open a new tab and open an open YouTube?", None),
    ("Go to youtube.com, play a video for me.", "https://youtube.com"),  # the page is opened; which video takes a look
    ("Not within Chrome.", None),
    ("This is the chat GPT app.", None),
    ("Go to the second second reader profile here.", None),
]


@pytest.mark.parametrize(("said", "want"), SAID)
def test_requests_as_they_were_really_spoken(monkeypatch, mac, said, want):
    """Each of these went to the model, which clicked a Dock icon it guessed
    at, or Chrome's Google apps button, or handed it to a planner."""

    async def go():
        s, _, _ = await _live(monkeypatch, mac)
        try:
            return await s.live._quick(said)
        finally:
            await s.live_stop()

    got = asyncio.run(go())
    if isinstance(want, str):
        assert got == [f'open "{want}"'] and got.more is True
    elif want is None:
        assert got is None
    else:
        assert got == want and got.more is False and got.said


def test_a_sound_the_recognizer_spelled_is_not_a_request(monkeypatch):
    """ "Mm-hmm.", "So", "Uh." were sent to the model as requests, and it acted on them."""
    from test_live_quick import backend, drain, speak

    async def go(heard):
        b, chat = backend(monkeypatch, [{"choices": [{"delta": {"content": "ok"}}]}], heard=[heard])
        await speak(b)
        if b._reply is not None:
            await b._reply
        return len(chat.payloads), [e.text for e in drain(b) if e.kind == "transcript_in"]

    for sound in ("Mm-hmm.", "So", "Uh.", "um, uh", "Hmm"):
        assert asyncio.run(go(sound)) == (0, []), sound
    for words in ("No.", "So open Chrome", "Uh container here."):
        assert asyncio.run(go(words))[0] == 1, words


def test_a_ref_written_in_quotes_is_still_the_ref(monkeypatch, mac):
    """`click @"t15"` after find gave t15: looked up as the words "t15", it
    went to the click model, the click landed somewhere else, and the typing
    after it was refused because nothing known had focus."""

    async def go():
        s, _, _ = await _live(monkeypatch, mac)
        try:
            a = s.live
            found = await a.tool_find("Search button")
            quoted = await a._resolve_line(f'click @"{found["ref"]}"')
            bare = await a._resolve_line(f"click @{found['ref']}")
            unknown = await a._resolve_line('click @"t99"')  # no such ref: words like any other
            return found["ref"], quoted, bare, unknown
        finally:
            await s.live_stop()

    ref, quoted, bare, unknown = asyncio.run(go())
    assert quoted == bare == ("click 700 68", None)
    assert unknown[0] is None and "could not find 't99'" in unknown[1]


# ------------------------------------------------------------------ closing a tab or an app
def test_a_close_the_user_spoke_is_its_own_confirmation_only_when_turned_on(monkeypatch, mac):
    """ "Close this tab": the safety check asks about every cmd+w and cmd+q,
    the pill showed `press cmd+w` for three seconds, nobody pressed Now, and
    the tab stayed open. With live_spoken_close the words are the answer."""
    from freefall.commands import parse_line
    from freefall.safety.gate import CLOSE_REASON, Verdict

    def verdict(reason):
        return Verdict("confirm", reason, 0.1, 0.0, "local")

    async def go(on: bool):
        s, _, _ = await _live(monkeypatch, mac, live_spoken_close=on)
        try:
            brain = s.brain().gate
            close_tab, quit_app = parse_line("press cmd+w"), parse_line("press cmd+q")
            lines = await s.live._quick("Close this tab.")
            marked = s.spoken_close is not None
            out = {
                "lines": lines,
                "marked": marked,
                # the line the user asked for, for the question "quits or closes?"
                "asked": brain.spoken_close(close_tab, verdict(CLOSE_REASON + ": cmd+w")),
                # ... once: a second cmd+w is a new question
                "again": brain.spoken_close(close_tab, verdict(CLOSE_REASON + ": cmd+w")),
            }
            await s.live._quick("close chat GPT now")
            out["other_question"] = brain.spoken_close(quit_app, verdict("the focused element is unknown"))
            out["other_line"] = brain.spoken_close(close_tab, verdict(CLOSE_REASON + ": cmd+w"))
            out["quit"] = brain.spoken_close(quit_app, verdict(CLOSE_REASON + ": cmd+q"))
            if s.spoken_close is not None:  # and not for ever
                s.spoken_close = (0.0, ["press cmd+q"])
            out["late"] = brain.spoken_close(quit_app, verdict(CLOSE_REASON + ": cmd+q"))
            return out
        finally:
            await s.live_stop()

    off = asyncio.run(go(False))
    assert off["lines"] == ["press cmd+w"] and not off["marked"]
    assert not any(off[k] for k in ("asked", "again", "other_question", "other_line", "quit", "late"))
    on = asyncio.run(go(True))
    assert on["marked"] and on["asked"] is True and on["again"] is False
    assert on["other_question"] is False and on["other_line"] is False and on["quit"] is True and on["late"] is False


def test_a_close_the_model_chose_still_asks(monkeypatch, mac):
    from freefall.commands import parse_line
    from freefall.safety.gate import CLOSE_REASON, Verdict

    async def go():
        s, _, _ = await _live(monkeypatch, mac, live_spoken_close=True)
        try:
            await s.live._quick("scroll down")  # something else was said
            return s.spoken_close, s.brain().gate.spoken_close(
                parse_line("press cmd+w"), Verdict("confirm", CLOSE_REASON + ": cmd+w", 0.1, 0.0, "local")
            )
        finally:
            await s.live_stop()

    assert asyncio.run(go()) == (None, False)


def test_a_confirmation_nobody_gave_is_said_plainly_and_not_worked_around(monkeypatch):
    """After `press cmd+q (denied: ... (not confirmed))` the model clicked the
    app's name, tried cmd+q again, then hunted for a close button."""
    from freefall.live import local_omni
    from test_live_quick import backend, drain, settle, speak
    from test_live_session_fixes import act, said

    denied = {"ok": False, "done": ["press cmd+q (denied: quits or closes: cmd+q (not confirmed))"]}
    denied["error"] = denied["done"][0]

    async def quick_path():
        b, chat = backend(monkeypatch, said("unused"), heard=["close chat GPT now"])

        async def hook(text):
            steps = quick.Steps(['open "ChatGPT"', "wait 700", "press cmd+q"])
            steps.said = "Quit ChatGPT."
            return steps

        b.bind(quick=hook)
        await speak(b)
        call = next(e for e in drain(b) if e.kind == "tool_call")
        await b.send_tool_result(call.call_id, "act", denied)
        await settle(b)
        return [e.text for e in drain(b) if e.kind == "transcript_out"], len(chat.payloads)

    spoken, calls = asyncio.run(quick_path())
    assert spoken == [local_omni.NOT_CONFIRMED] and calls == 0 and "Now" in spoken[0]

    async def model_path():
        b, chat = backend(monkeypatch, act(["press cmd+q"]), said("It needs your OK."), heard=["get rid of this app"])
        await speak(b)
        await settle(b)
        drain(b)
        await b.send_tool_result("c1", "act", denied)
        await settle(b)
        return local_omni._text_of(chat.payloads[1]["messages"][-1])

    note = asyncio.run(model_path())
    assert note.startswith(local_omni.AFTER_DECLINED) and "another way" in note


def test_the_model_is_told_where_a_mac_window_keeps_its_buttons():
    from freefall.live.agent import live_prompt
    from freefall.live.repair import repair_line

    mac_prompt = live_prompt("macos")
    assert "top LEFT" in mac_prompt and "never at the top right" in mac_prompt and "press cmd+w closes" in mac_prompt
    assert "top LEFT" not in live_prompt("windows")
    # `click @"Inbox" tab`: the kind of thing after the name was "unknown click option 'tab'".
    assert (
        repair_line('click @"L. E. X. Friedman - Google Search" tab')
        == 'click @"L. E. X. Friedman - Google Search tab"'
    )
    assert repair_line('click @"Send" button') == 'click @"Send button"'
    assert repair_line('click @"Send" right') == 'click @"Send" right'  # a mouse button, not a kind of thing


def test_a_name_written_as_the_word_it_sounds_like_is_the_app_that_can_be_opened():
    """ "Open the Claude app" was heard as "Cloud", matched iCloud+ (which
    open cannot reach), and the Spotlight detour typed "iCloud+" into a chat."""
    from freefall import apps
    from freefall.live.agent import _spotlight_paced

    installed = [apps.App(n, True) for n in ("Claude", "ChatGPT", "Google Chrome", "Slack", "Clock")]
    installed.append(apps.App("iCloud+", False))
    assert apps.find("Cloud", installed).name == "Claude"
    assert apps.find("the Cloud app", installed).name == "Claude"
    assert apps.find("iCloud", installed).name == "iCloud+" and apps.find("clock", installed).name == "Clock"
    assert _spotlight_paced(["press cmd+space", 'type "Notes"', "press enter"]) == [
        "press cmd+space",
        "wait 700",
        'type "Notes"',
        "wait 900",
        "press enter",
    ]
    paced = ["press cmd+space", "wait 500", 'type "Notes"', "wait 800", "press enter"]
    assert _spotlight_paced(paced) == paced
    assert _spotlight_paced(['type "hi"', "press enter"]) == ['type "hi"', "press enter"]
