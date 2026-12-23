"""Two things from sessions with a speech model in front of the Live model:

1. names came out as the recognizer's guess ("Lex Friedman", "Anya
   Sorenson") and the model, which never heard the voice, typed them so;
2. the voice in a video playing on the Mac was taken as the user's requests
   ("Speed I think." opened a speed test).
"""

from __future__ import annotations

import asyncio

import pytest
from test_live_quick import _Heard, act, backend, drain, said, settle, speak

from freefall.audio import names
from freefall.config import Config
from freefall.live import local_omni
from freefall.providers.base import ProviderError

NAMES = ["Lex Fridman", "Fridman", "Anya Sorensen", "Freefall", "Skyfall"]


# ------------------------------------------------------------------ names
@pytest.mark.parametrize(
    "heard, meant",
    [
        ("Search Friedman.", "Search Fridman."),
        ("search for lex friedman on youtube", "search for Lex Fridman on youtube"),
        ("Search for Lex Freedman", "Search for Lex Fridman"),
        ("go to the Anya Sorenson profile", "go to the Anya Sorensen profile"),
        ("open free fall", "open Freefall"),
        ("Ask chat GPT how to install free fall on Mac.", "Ask chat GPT how to install Freefall on Mac."),
        ("open sky fall now", "open Skyfall now"),
    ],
)
def test_a_word_that_sounds_like_a_listed_name_is_that_name(heard, meant):
    assert names.correct(heard, NAMES) == meant


@pytest.mark.parametrize(
    "heard",
    [
        "click the Lex Fridman video",  # right already: the word beside it stays
        "the freedom of speech",
        "I am free to fall asleep",
        "the freeman report",
        "because Sri Lanka",
        "open the first video",
        "Speed I think.",
        "close this tab and open a new one",
    ],
)
def test_other_words_are_left_as_they_were_said(heard):
    assert names.correct(heard, NAMES) == heard


def test_no_list_changes_nothing():
    assert names.correct("search for lex friedman", []) == "search for lex friedman"
    assert names.correct("", NAMES) == ""


@pytest.mark.parametrize(
    "heard, meant",
    [
        ("L. E. X. Friedman.", "Lex Friedman."),
        ("Search for L E X", "Search for Lex"),
        ("J E V", "Jev"),
        ("type a b", "type a b"),  # two letters: not a word spelled out
        ("I. e. this one", "I. e. this one"),
    ],
)
def test_a_word_said_letter_by_letter_is_the_word(heard, meant):
    assert names.spelled(heard) == meant


def test_the_names_reach_everything_that_reads_the_transcript(monkeypatch):
    """The request that needs no model and the one that does both get the name."""

    async def run():
        b, chat = backend(monkeypatch, said("ok"), heard=["L. E. X. Friedman.", "who is lex friedman"])
        b.names = NAMES
        seen = []

        async def quick_hook(text):
            seen.append(text)
            return ["wait 1"] if len(seen) == 1 else None

        b.bind(quick=quick_hook)
        await speak(b)
        await speak(b)
        await settle(b)
        return seen, chat.payloads, [e.text for e in drain(b) if e.kind == "transcript_in"]

    seen, payloads, shown = asyncio.run(run())
    assert seen == ["Lex Fridman.", "who is Lex Fridman"] == shown
    assert "who is Lex Fridman" in local_omni._text_of(payloads[-1]["messages"][-1])


def test_a_model_you_host_is_told_the_names(monkeypatch):
    async def loaded(*a, **k):
        return {}

    monkeypatch.setattr(local_omni, "post_json", loaded)
    monkeypatch.setattr(local_omni, "_MEMORY", {})

    async def run():
        b = local_omni.LocalOmniBackend("qwen", names=NAMES, stt=_Heard(), with_audio=True)
        await b.connect("You are Freefall.", [])
        return b._system

    system = asyncio.run(run())
    assert "Lex Fridman, Fridman, Anya Sorensen" in system and "go by what you hear in the audio" in system


# ------------------------------------------------------------------ the audio with the transcript
def audio_parts(payload):
    return [
        i
        for i, m in enumerate(payload["messages"])
        for p in (m["content"] if isinstance(m["content"], list) else [])
        if p["type"] == "input_audio"
    ]


def test_with_both_the_model_gets_the_transcript_and_the_audio_of_the_newest_request_only(monkeypatch):
    async def run():
        b, chat = backend(
            monkeypatch, act(["wait 1"]), said("done"), said("ok"), heard=["search honeysorrow", "thanks"]
        )
        b.with_audio = True
        await speak(b)
        await settle(b)
        await b.send_tool_result("c1", "act", {"ok": True})  # the same request goes on: it still has its audio
        await settle(b)
        await speak(b)
        await settle(b)
        return chat.payloads

    first, second, third = asyncio.run(run())
    assert audio_parts(first) == [len(first["messages"]) - 1]
    assert "search honeysorrow" in local_omni._text_of(first["messages"][-1])
    assert audio_parts(second) == audio_parts(first)  # with the request, not with the tool result
    assert audio_parts(third) == [len(third["messages"]) - 1]  # the earlier request's audio is gone


def test_stt_alone_sends_no_audio_and_a_quick_request_none_either(monkeypatch):
    async def run(with_audio):
        b, chat = backend(monkeypatch, said("ok"), heard=["what is this"])
        b.with_audio = with_audio
        if with_audio:

            async def quick_hook(text):
                return ["wait 1"]

            b.bind(quick=quick_hook)
        await speak(b)
        await settle(b)
        return chat.payloads, b._voice

    payloads, _ = asyncio.run(run(False))
    assert audio_parts(payloads[0]) == []
    payloads, voice = asyncio.run(run(True))
    assert payloads == [] and voice is None


def test_a_server_that_refuses_the_audio_gets_the_transcript_alone_from_then_on(monkeypatch):
    class Refuses:
        def __init__(self):
            self.payloads = []

        async def stream(self, url, *, headers, payload, base_url=""):
            self.payloads.append(payload)
            if audio_parts(payload):
                raise ProviderError("local-omni", "audio input is not supported", status=400)
            yield {"choices": [{"delta": {"content": "ok"}}]}

    async def run():
        b, _ = backend(monkeypatch, heard=["what is this"])
        chat = Refuses()
        monkeypatch.setattr(local_omni, "sse_json", chat.stream)
        b.with_audio = True
        await speak(b)
        await settle(b)
        return chat.payloads, b.with_audio, [e.kind for e in drain(b)]

    payloads, with_audio, kinds = asyncio.run(run())
    assert len(payloads) == 2 and audio_parts(payloads[0]) and not audio_parts(payloads[1])
    assert with_audio is False and "error" not in kinds


def test_both_is_a_setting_and_needs_the_speech_model_here(monkeypatch):
    from freefall.audio import stt as stt_module

    monkeypatch.setattr(stt_module, "make_stt", lambda spec, cfg: _Heard())
    cfg = Config(live_provider="local-omni:qwen", stt="parakeet:v3")
    cfg.local_omni_hears = "both"
    cfg.names = ["Lex Fridman"]
    cfg.live_wake_word = "Freefall"
    b = local_omni.create("qwen", cfg)
    assert b.with_audio and b.names == ["Lex Fridman"] and b.wake_word == "freefall"
    cfg.local_omni_hears = "model"  # no transcript: nothing to look for a wake word in
    b = local_omni.create("qwen", cfg)
    assert not b.with_audio and b.wake_word == ""
    cfg.local_omni_hears = "everything"
    with pytest.raises(ValueError):
        local_omni.create("qwen", cfg)


# ------------------------------------------------------------------ the wake word
@pytest.mark.parametrize(
    "heard, rest",
    [
        ("Freefall, close this tab", "Close this tab"),
        ("Free fall close this tab.", "Close this tab."),
        ("Hey Freefall. Open Chrome", "Open Chrome"),
        ("free-fall open chrome", "Open chrome"),
        ("OK, Free Fall, what is on screen?", "What is on screen?"),
        ("Freefall", ""),
        ("Speed I think.", None),
        ("People say it.", None),
        ("I was in free fall for a minute", None),  # not where it begins
        ("Free to fall asleep", None),
        ("close this tab", None),
    ],
)
def test_a_request_begins_with_the_wake_word(heard, rest):
    assert local_omni._woken(heard, "freefall") == rest


def test_with_a_wake_word_only_what_is_said_to_freefall_is_a_request(monkeypatch):
    async def run():
        heard = ["Speed I think.", "People say it.", "Freefall, what is this?", "Ha ha ha."]
        b, chat = backend(monkeypatch, said("A video."), heard=heard)
        b.wake_word = "freefall"
        asked = []

        async def quick_hook(text):
            asked.append(text)
            return None

        b.bind(quick=quick_hook)
        for _ in heard:
            await speak(b)
            await settle(b)
        return asked, chat.payloads, [e.text for e in drain(b) if e.kind == "transcript_in"], b.ignored

    asked, payloads, shown, ignored = asyncio.run(run())
    assert asked == ["What is this?"] == shown and len(payloads) == 1 and ignored == 3
    assert "Speed" not in str(payloads[0])  # what was ignored is not in the conversation either


def test_stop_and_an_answer_to_a_confirmation_need_no_wake_word(monkeypatch):
    async def run():
        b, chat = backend(monkeypatch, heard=["stop", "yes", "yes"])
        b.wake_word = "freefall"
        asked, answers, confirming = [], [], [False, True, False]

        async def quick_hook(text):
            asked.append(text)
            return []

        async def aside(text):
            answers.append(text)
            return confirming.pop(0)

        b.bind(quick=quick_hook, aside=aside)
        for _ in range(3):
            await speak(b)
            await settle(b)
        return asked, answers, chat.payloads, b.ignored

    asked, answers, payloads, ignored = asyncio.run(run())
    assert asked == ["stop"]  # the stop reached the agent
    assert answers == ["stop", "yes", "yes"]
    assert payloads == [] and ignored == 1  # the second "yes" answered nothing: ignored


def test_a_noise_without_the_wake_word_does_not_end_the_reply_it_cut(monkeypatch):
    async def run():
        b, chat = backend(monkeypatch, said("first"), said("again"), heard=["Freefall, what is this?", "Ha ha ha."])
        b.wake_word = "freefall"
        await speak(b)
        await settle(b)
        b._cut = True  # the laugh cut the reply short
        b._history.pop()
        await speak(b)
        await settle(b)
        return len(chat.payloads)

    assert asyncio.run(run()) == 2


# ------------------------------------------------------------------ noise a recognizer turned into words
def test_stray_words_and_a_recognizers_fillers_reach_no_model_but_answers_and_commands_do(monkeypatch):
    """With music playing, "She", "Sheep." and "Okay." were read as requests:
    the model pressed space and clicked Close and Cancel."""

    async def run():
        heard = ["She", "Sheep.", "Thank you.", "you", "Okay.", "Next.", "What is this?", "Refresh."]
        b, chat = backend(monkeypatch, said("a"), said("b"), heard=heard)
        asked, answers = [], []

        async def quick_hook(text):
            asked.append(text)
            return ["press cmd+r"] if text == "Refresh." else None

        async def aside(text):
            answers.append(text)
            return False

        b.bind(quick=quick_hook, aside=aside)
        for _ in heard:
            await speak(b)
            await settle(b)
        return asked, answers, [local_omni._text_of(p["messages"][-1]) for p in chat.payloads], b.quick_turns

    asked, answers, sent, quick_turns = asyncio.run(run())
    assert "Okay." in answers  # still offered as the answer to a confirmation first
    assert [s.split("\\n")[0] for s in sent] == ["Next.", "What is this?"] and quick_turns == 1


def test_names_are_given_to_a_whisper_server_as_its_vocabulary(monkeypatch):
    from freefall.audio import stt as stt_module

    cfg = Config(stt="whisper-local:whisper-large-v3-turbo")
    cfg.base_urls["whisper-local"] = "http://127.0.0.1:18081/v1"
    cfg.names = ["Claude", "Grok Bot", "Kimi"]
    s = stt_module.make_stt(cfg.stt, cfg)
    assert s.base_url == "http://127.0.0.1:18081/v1" and s.model == "whisper-large-v3-turbo"
    assert s.form()["prompt"] == "Names and apps: Claude, Grok Bot, Kimi."
    assert stt_module.voice_stays_local(cfg)
    cfg.names = []
    assert "prompt" not in stt_module.make_stt(cfg.stt, cfg).form()
    cfg.stt = "openai-compatible:whisper-large-v3-turbo"
    assert not stt_module.voice_stays_local(cfg)  # Live with a transcript refuses this spelling
