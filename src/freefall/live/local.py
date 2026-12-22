"""Live mode on a realtime model you host yourself (`local-realtime:<model>`).

Speaks the OpenAI Realtime event shape to a server on this Mac or your own
network, for example oMLX's `/v1/realtime` serving Qwen3-Omni (voice, images
and function calling in one model). Nothing goes to a cloud company: the
microphone and the screen go only to the URL in `base_urls.local-realtime`
(default http://127.0.0.1:8000/v1).

Self-hosted realtime servers implement a smaller part of the protocol than
OpenAI's, so this backend asks for only what they share:

- **Turns are detected here, not on the server.** Many local servers have no
  server VAD (oMLX refuses `turn_detection`). The microphone is checked for
  speech locally; after `silence_ms` of quiet following speech the turn is
  committed (`input_audio_buffer.commit` + `response.create`). Speaking while
  a reply is in progress cancels it (`response.cancel`), as barge-in does on
  the hosted APIs.
- **One screen per turn.** Servers cap the images in one turn (oMLX: 4) and
  may not support `conversation.item.delete`, so frames are not streamed as
  they change. The newest frame is held and sent just before the turn is
  committed and before each tool result, so the model sees the screen as it
  is when it has to act. Full screens only, no crops, no text in image items.
- **No key needed.** If `LOCAL_REALTIME_API_KEY` is set it is sent as a
  bearer token, for servers that ask for one.
- **ws:// on loopback.** An http:// base URL becomes ws://; config.py refuses
  cleartext to any host but this Mac unless FREEFALL_ALLOW_CLEARTEXT_BASE_URL=1.

Tested against oMLX's /v1/realtime. Other servers that follow the OpenAI
Realtime shape with client-side turns should work the same way.
"""

from __future__ import annotations

import asyncio
import json
import ssl
import time
from typing import Any, AsyncIterator, Sequence
from urllib.parse import urlencode

import certifi
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..config import ws_proxy
from ..types import Frame, ToolSpec
from .base import LiveEvent
from .openai import OpenAIRealtimeBackend

VENDOR = "local-realtime"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
# Ignore blips shorter than this before treating sound as the start of a turn.
MIN_SPEECH_MS = 200


class LocalRealtimeBackend(OpenAIRealtimeBackend):
    max_fps = 1.0  # frames are only held here; one is sent per turn
    audio_rate = 24_000
    prefers_crops = False
    lenient = True  # mend loosely written act lines (live/repair.py)
    keep_images = 1
    vendor = VENDOR
    function_call_event = "response.output_item.done"

    def __init__(self, model: str, *, api_key: str | None = None, base_url: str = DEFAULT_BASE_URL, **kw):
        # The parent refuses a missing key; a local server usually takes none.
        super().__init__(model, api_key=api_key or "-", base_url=base_url, **kw)
        self._key = api_key
        self.name = f"{VENDOR}:{model}"
        self.transcribe = None  # local servers do not transcribe the input
        self._pending: Frame | None = None
        self._speaking = False
        self._speech_ms = 0.0
        self._quiet_ms = 0.0
        self._replying = False
        self._local: asyncio.Queue[LiveEvent] = asyncio.Queue()
        self._last_send = time.monotonic()

    @property
    def idle_s(self) -> float:
        return time.monotonic() - self._last_send

    def url(self) -> str:
        base = self.base_url
        if base.startswith("https://"):
            base = "wss://" + base[len("https://") :]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://") :]
        return base + "/realtime?" + urlencode({"model": self.model})

    def session_update(self, system: str, tools: Sequence[ToolSpec]) -> dict:
        session: dict[str, Any] = {
            "type": "realtime",
            "instructions": system,
            "output_modalities": ["audio"] if self.speak else ["text"],
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": None}},
            "tools": [
                {"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters}
                for t in tools
            ],
            "tool_choice": "auto",
        }
        return {"type": "session.update", "session": session}

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        url = self.url()
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        self._cm = connect(
            url,
            ssl=ssl.create_default_context(cafile=certifi.where()) if url.startswith("wss://") else None,
            additional_headers=headers,
            max_size=16 << 20,
            proxy=ws_proxy(url),
        )
        self._ws = await self._cm.__aenter__()
        await self._send(self.session_update(system, tools))
        self._pending = None
        self._speaking = self._replying = False
        self._speech_ms = self._quiet_ms = 0.0

    async def _send(self, payload: dict) -> None:
        await super()._send(payload)
        self._last_send = time.monotonic()

    # ---- turns, detected on this Mac
    async def send_audio(self, pcm: bytes, rate: int) -> None:
        from .agent import voiced

        await super().send_audio(pcm, rate)
        ms = len(pcm) / 2 / rate * 1000
        if voiced(pcm):
            self._quiet_ms = 0.0
            self._speech_ms += ms
            if not self._speaking and self._speech_ms >= MIN_SPEECH_MS:
                self._speaking = True
                if self._replying:  # barge-in
                    await self._send({"type": "response.cancel"})
                await self._local.put(LiveEvent("activity", active=True))
            return
        if not self._speaking:
            self._speech_ms = 0.0
            return
        self._quiet_ms += ms
        if self._quiet_ms >= self.silence_ms:
            self._speaking = False
            self._speech_ms = self._quiet_ms = 0.0
            await self._local.put(LiveEvent("activity", active=False))
            await self._flush_frame()
            await self._send({"type": "input_audio_buffer.commit"})
            await self._respond()

    async def _respond(self) -> None:
        self._replying = True
        self._asked = time.monotonic()
        await self._send({"type": "response.create"})

    # ---- one screen per turn
    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        if "crop" in frame.meta:
            return False
        self._pending = frame
        self.frames_sent += 1
        return True

    async def _flush_frame(self) -> None:
        frame, self._pending = self._pending, None
        if frame is None:
            return
        await self._send(
            {
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [self.image_content(frame)]},
            }
        )

    async def send_text(self, text: str) -> None:
        # Local servers take user messages as audio or images only (oMLX
        # refuses input_text). Notes such as "delegated task ended" are
        # dropped rather than ending the session with an error.
        return None

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        await self._send(
            {
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": call_id, "output": json.dumps(result)},
            }
        )
        await self._flush_frame()  # the screen after the action
        await self._respond()

    async def events(self) -> AsyncIterator[LiveEvent]:
        """Server events and the turn events detected here, in arrival order."""
        server = super().events()
        recv: asyncio.Task | None = None
        local: asyncio.Task | None = None
        try:
            while True:
                recv = recv or asyncio.ensure_future(anext(server))
                local = local or asyncio.ensure_future(self._local.get())
                done, _ = await asyncio.wait({recv, local}, return_when=asyncio.FIRST_COMPLETED)
                if local in done:
                    yield local.result()
                    local = None
                if recv in done:
                    try:
                        ev = recv.result()
                    except StopAsyncIteration:
                        return
                    recv = None
                    if ev.kind in ("turn_complete", "interrupted"):
                        self._replying = False
                    yield ev
                    if ev.kind == "closed":
                        return
        except ConnectionClosed:
            yield LiveEvent("closed")
        finally:
            for t in (recv, local):
                if t is not None and not t.done():
                    t.cancel()


def create(model: str, config, **kw) -> LocalRealtimeBackend:
    if not model:
        raise ValueError("local-realtime needs a model name: local-realtime:<model id on your server>")
    return LocalRealtimeBackend(
        model,
        api_key=config.api_key(VENDOR),
        base_url=config.base_url(VENDOR) or DEFAULT_BASE_URL,
        **kw,
    )


def stays_on_this_mac(spec: str | None, config) -> bool:
    """True when `spec` is a self-hosted Live model (local-realtime or
    local-omni) whose server listens on this Mac's loopback interface (a
    literal 127.0.0.0/8 or ::1, the same rule as the local Whisper server).
    Then Live may run while the voice stays on this Mac: the microphone never
    leaves the machine."""
    from ..audio.stt import LocalURLError, loopback_url
    from ..config import split_spec
    from .local_omni import DEFAULT_BASE_URL as OMNI_URL
    from .local_omni import VENDOR as OMNI

    defaults = {VENDOR: DEFAULT_BASE_URL, OMNI: OMNI_URL}
    vendor = split_spec(spec)[0] if spec else ""
    if vendor not in defaults:
        return False
    try:
        loopback_url(config.base_url_unchecked(vendor) or defaults[vendor])
    except LocalURLError:
        return False
    return True
