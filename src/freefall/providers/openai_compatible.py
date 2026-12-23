"""OpenAI-compatible Chat Completions streaming: Ollama, LM Studio, vLLM, any
server that speaks /v1/chat/completions. OpenRouter subclasses this."""

from __future__ import annotations

from typing import AsyncIterator, Sequence
from urllib.parse import urlsplit

from ..commands import model_space
from ..config import _is_loopback
from ..redact import redact_provider_text
from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

OLLAMA_PORT = 11434
# Thinking off on Ollama. /v1/chat/completions reads `reasoning_effort`
# ("none" turns thinking off; GPT-OSS maps it to "low"); the native /api/chat
# reads `think`. Ollama ignores fields it does not know, so both are sent and
# whichever this Ollama version reads takes effect.
OLLAMA_THINK_OFF = {"reasoning_effort": "none", "think": False}
# Most servers count thinking against max_tokens. A thinking model can spend
# the planner's whole budget thinking and write no command, so an effort that
# asks for thinking ("low", "medium", ...) gets this much more room. "none"
# gets none: with the template switches below, models stop thinking. Only a
# ceiling: a model that thinks less answers just as fast.
THINKING_ROOM = 2048
# Thinking off for chat templates: "thinking" (DeepSeek V3.1+, Kimi) and
# "enable_thinking" (Qwen3, GLM). Many servers (synthetic.new among them)
# ignore reasoning_effort "none" but honor these; llama.cpp and vLLM pass
# them to the template, where a name the template does not use is ignored.
TEMPLATE_THINK_OFF = {"thinking": False, "enable_thinking": False}
# Where servers stream a thinking model's reasoning (never shown or run).
REASONING_FIELDS = ("reasoning_content", "reasoning")


def build_payload(model: str, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
    out: list[dict] = [{"role": m.role, "content": m.content} for m in messages]
    if images:
        if not out or out[-1]["role"] != "user":
            out.append({"role": "user", "content": ""})
        text = out[-1]["content"]
        parts: list[dict] = [{"type": "image_url", "image_url": {"url": f.data_url()}} for f in images]
        if text:
            parts.append({"type": "text", "text": text})
        out[-1]["content"] = parts
    return {
        "model": model,
        "messages": out,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream_options": {"include_usage": True},
    }


class OpenAICompatibleProvider:
    supports_images = True
    supports_audio_in = False
    vendor = "openai-compatible"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str,
        vendor: str | None = None,
        think_off: bool = False,
        reasoning_effort: str = "",
    ):
        if vendor:
            self.vendor = vendor
        # Ollama thinking models spend seconds thinking before the first
        # command line; off unless config keeps it on (is_ollama, create).
        self.think_off = think_off
        # Config reasoning_effort, only from create() below: the OpenRouter,
        # DeepSeek and Vercel subclasses build their own and never send it.
        self.reasoning_effort = reasoning_effort.strip()
        self.model = model
        self.name = f"{self.vendor}:{model}"
        self._key = api_key
        self.base_url = base_url
        self.timing = StreamTiming()
        self.coordinate_space = model_space(model)
        # Why the last reply had no text, in plain words ("" when it had text
        # or there is nothing to say); the brain adds it to its error.
        self.empty_reply_note = ""

    def headers(self) -> dict[str, str]:
        h = {"content-type": "application/json"}
        if self._key:
            h["authorization"] = f"Bearer {self._key}"
        return h

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        p = build_payload(self.model, messages, images, max_tokens)
        if self.think_off:
            p.update(OLLAMA_THINK_OFF)
        elif self.reasoning_effort:
            p["reasoning_effort"] = self.reasoning_effort
            if self.reasoning_effort.lower() == "none":
                p["chat_template_kwargs"] = dict(TEMPLATE_THINK_OFF)
            else:
                p["max_tokens"] = max_tokens + THINKING_ROOM
        return p

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self.base_url:
            raise ProviderError(f"no base URL for {self.vendor}")
        try:
            async for text in self._stream_once(messages, images, max_tokens):
                yield text
        except ProviderError as exc:
            # A server that refuses the configured effort (a model that cannot
            # turn thinking off) still plans the turn, and is never sent that
            # effort again. The refusal comes with the HTTP status, before any
            # text, so nothing is sent twice.
            if not self._drop_rejected_effort(exc):
                raise
            async for text in self._stream_once(messages, images, max_tokens):
                yield text

    def _drop_rejected_effort(self, exc: ProviderError) -> bool:
        """True (and the effort, with its template switches, is dropped) for an
        HTTP 400 or 422 whose body names one of the fields it adds. Only the
        body counts: the error text also names the host, which may say
        "thinking" or "reasoning" for other reasons."""
        if not self.reasoning_effort or self.think_off or exc.status not in (400, 422):
            return False
        body = str(exc).partition(": ")[2].lower()
        if not any(word in body for word in ("reasoning", "chat_template", "thinking")):
            return False
        self.reasoning_effort = ""
        return True

    async def _stream_once(
        self, messages: list[Message], images: Sequence[Frame], max_tokens: int
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        self.empty_reply_note = ""
        wrote = thought = 0
        finish = None
        async for ev in sse_json(
            f"{self.base_url}/chat/completions",
            headers=self.headers(),
            payload=self.payload(messages, images, max_tokens),
            timing=self.timing,
            base_url=self.base_url,
            model_spec=self.name,
        ):
            if "error" in ev:
                err = ev["error"]
                msg = err.get("message", "") if isinstance(err, dict) else str(err)
                raise ProviderError(f"{self.vendor} error: {redact_provider_text(msg)[:200]}")
            for choice in ev.get("choices") or []:
                delta = choice.get("delta") or {}
                finish = choice.get("finish_reason") or finish
                for field in REASONING_FIELDS:
                    if isinstance(delta.get(field), str):
                        thought += len(delta[field])
                text = delta.get("content")
                if text:
                    wrote += len(text.strip())
                    self.timing.mark_token()
                    yield text
                if choice.get("finish_reason") == "length":
                    self.timing.truncated = True
            usage = ev.get("usage")
            if usage:
                self.timing.input_tokens = usage.get("prompt_tokens")
                self.timing.output_tokens = usage.get("completion_tokens")
        self.timing.mark_done()
        if not wrote:
            self.empty_reply_note = empty_reply_note(finish, thought)


def empty_reply_note(finish: str | None, thought: int) -> str:
    """Why a reply had no text, for the brain's error; "" when unknown."""
    if thought and finish == "length":
        return (
            f"the model spent its whole reply thinking ({thought} characters) and hit its token limit. "
            "Set Thinking to Off, or pick a model that can turn thinking off"
        )
    if thought:
        return f"the model only thought ({thought} characters) and wrote no answer"
    if finish == "length":
        return "the reply hit its token limit before any text"
    return ""


def is_ollama(vendor: str, base_url: str) -> bool:
    """The `ollama:` spec, or any compatible spec at Ollama's port on this Mac."""
    if vendor == "ollama":
        return True
    try:
        parts = urlsplit(base_url)
        return parts.port == OLLAMA_PORT and _is_loopback(parts.hostname)
    except ValueError:
        return False


def create(model: str, config, vendor: str = "openai-compatible") -> OpenAICompatibleProvider:
    key_vendor = vendor if vendor in config.key_envs else "openai-compatible"
    base_url = config.base_url(vendor)
    # Ollama: thinking off unless the user asked for it. An effort the user
    # set (the app's Thinking setting sets FREEFALL_REASONING_EFFORT, "" for
    # the server's default) decides instead.
    if "reasoning_effort" in config.named:
        think_off = is_ollama(vendor, base_url) and config.reasoning_effort.lower() == "none"
    else:
        think_off = is_ollama(vendor, base_url) and not config.ollama_think(model)
    return OpenAICompatibleProvider(
        model,
        config.api_key(key_vendor),
        base_url,
        vendor=vendor,
        think_off=think_off,
        reasoning_effort=config.reasoning_effort,
    )
