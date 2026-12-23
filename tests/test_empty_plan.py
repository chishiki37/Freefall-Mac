"""A stream can have valid events and still give the planner no text (#832)."""

import asyncio

import httpx
import pytest

from freefall.providers import _http
from freefall.providers.openai_compatible import OpenAICompatibleProvider
from test_brain import make

ROLE = 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
BLANK = 'data: {"choices":[{"delta":{"content":" \\t\\n"}}]}\n\n'
COMMAND = 'data: {"choices":[{"delta":{"content":"done \\"ready\\""}}]}\n\n'
USAGE = 'data: {"choices":[],"usage":{"prompt_tokens":7}}\n\n'
EMPTY_AT_LIMIT = 'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
THINKING = 'data: {"choices":[{"delta":{"reasoning_content":"Let me look at the screen"}}]}\n\n'
END = "data: [DONE]\n\n"


def plan(monkeypatch, body, *, stop=False):
    brain, _, backend, _ = make("", verify_done=False)
    brain.provider = OpenAICompatibleProvider("test", None, "https://example.invalid")
    requests = []

    def reply(request):
        requests.append(request)
        if stop:
            brain.killswitch.trigger("user stop")
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            monkeypatch.setattr(_http, "client", lambda base_url: client)
            return await brain.run("read the label")

    result = asyncio.run(run())
    assert len(requests) == 1
    assert not backend.posted
    return result


@pytest.mark.parametrize("body", [END, USAGE, ROLE + END, BLANK + BLANK + END])
def test_empty_plan_stops_without_sending_the_screen_again(monkeypatch, body):
    result = plan(monkeypatch, body)
    assert result.status == "error" and result.failed_model == "openai-compatible:test"
    assert result.error == "the planner returned no text"
    assert result.commands == 0


@pytest.mark.parametrize(
    "body, says",
    [
        (EMPTY_AT_LIMIT, "hit its token limit before any text"),
        (THINKING + EMPTY_AT_LIMIT, "spent its whole reply thinking (25 characters) and hit its token limit"),
        (THINKING + END, "only thought (25 characters)"),
    ],
)
def test_an_empty_plan_says_why(monkeypatch, body, says):
    result = plan(monkeypatch, body)
    assert result.status == "error" and result.commands == 0
    assert result.error.startswith("the planner returned no text: ") and says in result.error


def test_thinking_off_also_sends_the_chat_template_switches():
    # synthetic.new ignores reasoning_effort "none"; these turn thinking off there.
    p = OpenAICompatibleProvider("m", None, "https://example.invalid", reasoning_effort="none")
    assert p.payload([], [], 600)["chat_template_kwargs"] == {"thinking": False, "enable_thinking": False}
    for effort in ("low", ""):
        p = OpenAICompatibleProvider("m", None, "https://example.invalid", reasoning_effort=effort)
        assert "chat_template_kwargs" not in p.payload([], [], 600)


def test_thinking_on_gets_room_to_answer():
    from freefall.providers.openai_compatible import THINKING_ROOM

    # "none" turns thinking off with the template switches: no extra room.
    for effort, room in (("low", THINKING_ROOM), ("high", THINKING_ROOM), ("none", 0), ("", 0)):
        p = OpenAICompatibleProvider("m", None, "https://example.invalid", reasoning_effort=effort)
        assert p.payload([], [], 600)["max_tokens"] == 600 + room


def test_text_can_follow_a_role_and_whitespace_and_end_with_usage(monkeypatch):
    result = plan(monkeypatch, ROLE + BLANK + COMMAND + USAGE + END)
    assert result.status == "done" and result.commands == 1 and result.summary == "ready"


def test_stopping_before_the_first_token_is_not_a_model_failure(monkeypatch):
    result = plan(monkeypatch, END, stop=True)
    assert result.status == "stopped" and result.summary == "user stop"
    assert not result.failed_model


def test_only_a_refusal_of_the_effort_drops_it():
    from freefall.providers.base import ProviderError

    def drops(text, status):
        p = OpenAICompatibleProvider("m", None, "https://example.invalid", reasoning_effort="none")
        return p._drop_rejected_effort(ProviderError(text, status=status)), p.reasoning_effort

    assert drops("HTTP 422 from box.lan: chat_template_kwargs is not allowed", 422) == (True, "")
    assert drops("HTTP 400 from box.lan: reasoning_effort must be low, medium or high", 400) == (True, "")
    # The host is not the reason: only the body counts.
    assert drops("HTTP 400 from thinking.example.com: image too large", 400) == (False, "none")
    assert drops("HTTP 500 from box.lan: thinking failed", 500) == (False, "none")
