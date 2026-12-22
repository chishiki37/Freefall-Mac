"""Live mode on a self-hosted model that hears and sees, over plain Chat
Completions (`local-omni:<model>`).

For servers with no realtime endpoint, such as llama.cpp's `llama-server`
running Qwen3-Omni: the model takes each spoken turn as audio (no separate
speech-to-text) together with the newest screen, and answers with text and
tool calls. Nothing goes to a cloud company: the microphone and the screen go
only to the URL in `base_urls.local-omni` (default http://127.0.0.1:8080/v1,
llama-server's own default).

How a turn works:

- **Turns are detected here.** The microphone is checked for speech locally
  (`agent.voiced`); after `silence_ms` of quiet following speech, the turn's
  audio (with a short lead-in, so the first syllable is not cut) is sent as a
  16 kHz WAV `input_audio` part with the newest full screen as `image_url`.
  Speaking while a reply streams cancels it (barge-in).
- **Tool calls run as on the realtime backends.** Once every call of a reply
  has its result, the model is asked again with the screen after the action.
  A server that leaves `<tool_call>{...}</tool_call>` in the text (no tool
  parser) is understood too.
- **The server's cache keeps working.** The history only grows: nothing sent
  earlier is changed, so a server with prompt caching (llama.cpp) reads only
  the new turn. The screen goes with the newest message only and is not kept
  in the history. When the history gets long, the oldest turns are dropped in
  one go, so the cache is rebuilt rarely.
- **One line per reply in the brain log** (seconds, tokens read, tool names and
  how each call ended), never what was said or typed.
- **Text out.** The reply is a transcript (shown in the overlay; the app may
  read it aloud). llama.cpp does not run Qwen3-Omni's speech head.
- **No key needed.** If `LOCAL_OMNI_API_KEY` is set it is sent as a bearer token.
- **A server that cannot hear.** With `local_omni_hears = "stt"` each turn is
  transcribed first by the speech model on this computer (`stt`, e.g.
  `parakeet:v3`) and sent as text with the screen. For builds that serve a
  model's vision but not its audio encoder (llama.cpp with MiniCPM-o). Only a
  speech model that keeps the voice on this computer is accepted.

What keeps it quick and on track (each was a failure seen on a self-hosted run):

- **Requests that need no model run without one.** With a transcript in hand
  (`local_omni_hears = "stt"`), the Live agent's `quick` hook (live/quick.py)
  reads fixed operations and chains of them ("open Safari and go to
  apple.com") and they run at once through the same `act` path. They are kept
  in the history as the model's own call, so later turns can refer to them.
- **One model call for a finished request.** `act` takes `done: true` when its
  lines complete the request; a call that ran is then not followed by a
  second "look at the result" reply. A failed line always is.
- **Every turn has a screen.** The agent's `screen` hook gives the newest
  frame, and after an action a frame taken after it. Without the hook the
  last frame is sent again; before, a turn on an unchanged screen went out
  with no picture at all.
- **A multi-step request keeps going.** The note after an action tells the
  model to continue with the remaining steps, up to MAX_STEPS per request. A
  reply that only promises ("I'll open it") is asked once to make the call,
  and command lines written as plain text are run as the `act` they meant.
- **The conversation is kept.** Tool results are stored short, old turns are
  folded into a list of what the user asked and what was done (in the system
  prompt) instead of being dropped, a reply the server refuses as too long is
  retried with a shorter history, and a session that restarts within
  `live_memory_min` minutes (Live toggled, the brain reconnecting) starts
  from the same conversation. Memory only, never written to disk.
- **Noise does not end a task.** A sound that cancelled a reply but had no
  words in it restarts that reply.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import sys
import time
import uuid
import wave
from collections import deque
from typing import Any, AsyncIterator, Sequence

from ..audio import names
from ..audio.utterance import is_stop
from ..providers._http import post_json, sse_json
from ..providers.base import ProviderError
from ..types import Frame, ToolSpec
from .base import LiveEvent, Usage, resample_pcm16
from .learn import CORRECTION, Attempt, Outcome

VENDOR = "local-omni"
DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
RATE = 16_000  # Qwen3-Omni's audio encoder; servers resample other rates anyway
MIN_SPEECH_MS = 200  # ignore blips shorter than this
LEAD_IN_MS = 300  # audio kept from just before speech was detected
MAX_TURN_S = 30  # a turn this long is sent even without a pause
MAX_MESSAGES = 64  # past this, the history is cut back to KEEP_MESSAGES
KEEP_MESSAGES = 32
# The same for size: a server without prompt caching (vLLM-Omni as deployed)
# reads the whole history on every call, so a long one costs seconds per reply.
MAX_CHARS = 12_000
KEEP_CHARS = 6_000
EARLIER_MAX = 16  # folded turns kept in the system prompt
VOICE_MAX_S = 30  # a longer request goes as its transcript alone
MAX_STEPS = 8  # model replies for one spoken request
LOAD_TIMEOUT_S = 300.0  # a large model loads on the first request
TOOL_TAG = "<tool_call>"
NOTE = "[Freefall]"  # starts every message Freefall wrote into the user role
# Small local models often announce an action and end the reply there; on
# this backend a reply without a tool call ends the turn, so say it plainly.
ACT_NOW = r"""

This connection is turn based: you get one screenshot per turn, and a reply without a tool call ends your turn (nothing happens until the user speaks again). So:
- When the user asks for something to be done, call act in the same reply. Never answer "I will ..." without the call.
- Put the whole request into one act call when you can foresee its steps. Add "done": true when those lines finish the request and you do not need to see the result. Leave done out when you must look at the screen before the next step: you then get the new screen and go on with the remaining steps.
- Never look for a target (@"...") in the same call after a line that loads a page or opens a window (open, enter in an address or search field, a click on a link). End the call there, without done: you get the new screen and look for the target on it.
- When the user asks a question or wants something explained, answer it properly, with the detail a helpful person would give: several sentences are fine, and the reply is shown in full. Only the remark that goes with an action ("Opening Safari.") stays to a few words.
- To do something in another app ("ask ChatGPT ...", "play ... in Spotify", "write ... in Notes"): first call is only open "App". On the screen you get next, click the control you need by the words it shows (a message field by its placeholder, such as @"Ask anything", or @"message field"), then type, then press enter if it should send. Do not look for the other app inside the window that was in front.
- To search a website, open its search link instead of looking for its search field: open "https://www.youtube.com/results?search_query=mr+brightside" for YouTube, open "https://www.google.com/search?q=..." for the web (words joined with +). "Play X" (a song, a video) with YouTube on screen, or "on YouTube": that link, with nothing after it in the call; on the results you get next, click the first video by the title it shows.
- Never send the same lines twice for one request. If the screen after your action is not what you wanted, that way does not work here: use another (a link, a keyboard shortcut, a different target), or say what is in the way.
- The user's words come from speech recognition. Read a misheard name as the closest app, site or control on screen ("saffari" is Safari, "you tube" is YouTube). Words that make no request ("Speed I think.", "Ha ha ha.") are not one: do nothing, or ask what was meant. Never make up a web address: open a site only when the user named it.
- "it", "that", "there", "again", "the other one" and "go back" refer to earlier turns of this conversation: read them before you answer.
- A question about the screen needs no tool: look at the screenshot and answer what was asked, specifically (names, numbers and text as they appear).

Examples (what the user says -> the arguments of your act call):
"open safari and go to apple dot com" -> {"lines": ["open \"Safari\"", "open \"https://apple.com\""], "done": true}
"search for flights to tokyo" -> {"lines": ["open \"https://www.google.com/search?q=flights%20to%20tokyo\""], "done": true}
"close this tab and reload the next one" -> {"lines": ["press MOD+w", "press MOD+r"], "done": true}
"click the search box, type weather in paris and hit enter" -> {"lines": ["click @\"search field\"", "type \"weather in Paris\"", "press enter"], "done": true}
"ask chat gpt what the capital of peru is" -> {"lines": ["open \"ChatGPT\""]}   (no done: you must see its window) and then, on the next screen -> {"lines": ["click @\"message field\"", "type \"What is the capital of Peru?\"", "press enter"], "done": true}
"go to youtube and play the first video" -> {"lines": ["open \"https://www.youtube.com\""]}   (no done: the page has to load before you can name the video)"""
FEW_WORDS = "Keep spoken replies to a few words and never read out coordinates."
DONE_PARAM = {
    "type": "boolean",
    "description": "true when these lines finish everything the user asked for and you do not need to see the result.",
}
AFTER_OK = (
    f"{NOTE} The screen after your action. If the request needs more steps, call act now with all the "
    "remaining steps. If it is finished, say so in a few words."
)
AFTER_FAILED = (
    f"{NOTE} That did not fully work: see the tool result, and the screen now. Try another way (a different "
    'target name, a keyboard shortcut, open "Name"), or tell the user in a few words what is in the way.'
)
AFTER_DECLINED = (
    f"{NOTE} Freefall asked the user to confirm that action on screen and they did not, so it did not run. "
    "Do not try it again and do not look for another way to do the same thing. Tell the user in one short "
    "sentence that it needs their confirmation (the prompt with Now), and stop."
)
NOT_CONFIRMED = (
    "That needs your OK, and I got none: press Now on the prompt when it shows. "
    "(To have a close you ask for run without asking, set live_spoken_close = true.)"
)
REPEATED = (
    f"{NOTE} Not run: these are the same lines as before, and the screen shows they did not do what was asked. "
    "Look at the screen now. Call act with different lines (a search link with open, a keyboard shortcut, "
    "another target), or tell the user in a few words what is in the way."
)
STUCK = "I keep ending up in the same place, so I stopped. Tell me another way to do it."
NUDGE = f"{NOTE} Nothing ran: you made no tool call. Call act now with the lines, or say in a few words why you cannot."
TOO_MANY_STEPS = "I stopped after several steps. Tell me how to go on."
MEMORY_MAX_S = 8 * 3600.0
_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
# A reply that announces an action instead of making the call.
_PROMISE = re.compile(
    r"\b(?:i['’]ll|i will|i['’]m going to|i am going to|let me|one moment|on it|right away"
    r"|opening|clicking|typing|scrolling|searching|switching|closing|launching|navigating)\b",
    re.I,
)
# A whole "utterance" that is only this: a cough, a hum, a breath between sentences.
_SOUNDS = re.compile(r"(?:(?:uh+|um+|er+|erm|hm+|mm+|mhm|mm-hmm|uh-huh|huh|oh|ah|so|well|and)[\s,.!?-]*)+", re.I)
_QUESTION = re.compile(
    r"\?\s*$|^(?:what|why|how|who|where|when|which|is|are|does|did|can you (?:see|tell|read))\b", re.I
)
# Act lines a model wrote as plain text: only the exact grammar counts.
_PLAIN_LINE = re.compile(
    r"""^(?:(?:click|double|move|drag|scroll)\s+@(?:"[^"]+"|'[^']+'|t\d+\b).*"""
    r"""|type\s+"(?:[^"\\]|\\.)*"|press\s+[A-Za-z0-9+=,.`\[\]/-]+|open\s+"[^"]+"|wait\s+\d+)$"""
)
# Kept conversations of sessions that ended: key -> (monotonic time, history, earlier).
_MEMORY: dict[str, tuple[float, list[dict], list[str]]] = {}


def wav16(pcm: bytes, rate: int = RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _held_back(text: str) -> int:
    """Length of a trailing partial `<tool_call>` tag, kept back from the transcript."""
    for n in range(min(len(text), len(TOOL_TAG) - 1), 0, -1):
        if TOOL_TAG.startswith(text[-n:]):
            return n
    return 0


class LocalOmniBackend:
    max_fps = 1.0  # frames are only held here; one is sent per turn
    audio_rate = RATE
    prefers_crops = False
    lenient = True  # mend loosely written act lines (live/repair.py)
    turn_based = True  # whole spoken turns, as a transcript when `stt` is set
    vendor = VENDOR

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        silence_ms: int = 300,
        speak: bool = False,
        max_tokens: int = 1024,  # room for an answer the user asked for; a tool call uses a fraction
        stt=None,
        memory_s: float = 0.0,
        with_audio: bool = False,
        names: Sequence[str] = (),
        wake_word: str = "",
    ):
        self.model = model
        self.name = f"{VENDOR}:{model}"
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.silence_ms = max(silence_ms, 500)  # whole turns: wait for a real pause
        self.speak = speak
        self.max_tokens = max_tokens
        self._stt = stt  # audio/stt.STT: transcribe each turn here instead of sending audio
        # With a transcript: also send the turn's audio to the model (local_omni_hears = "both").
        self.with_audio = bool(with_audio) and stt is not None
        self.names = [n.strip() for n in names if isinstance(n, str) and n.strip()][:40]
        self.wake_word = " ".join(str(wake_word or "").lower().split())
        self.ignored = 0  # turns not begun with the wake word
        self.prompt_extra = ""  # from learned/tuned.json (create)
        self.temperature = 0.2
        # How long a conversation outlives its session (seconds; 0: not at all).
        self.memory_s = min(max(0.0, float(memory_s)), MEMORY_MAX_S)
        # Hooks the Live agent sets (bind): all optional, so the backend also
        # runs alone (bench, tests) as it did before.
        self.quick = None  # async (text) -> act lines | [] (handled: a spoken stop) | None
        self.screen = None  # async (after_action: bool) -> Frame | None
        self.context = None  # () -> one short line about the front app and the mode
        # async (text) -> bool: words that answer something Freefall asked (a
        # confirmation), not a request. True: taken, and the turn in progress goes on.
        self.aside = None
        self.brief = None
        self.learned = None
        self.app = None
        self.platform: str | None = None
        self.frames_sent = 0
        self.reconnects = 0
        self.quick_turns = 0
        self.model_calls = 0
        self._system = ""
        self._tools: list[dict] = []
        self._history: list[dict] = []
        self._earlier: list[str] = []
        self._q: asyncio.Queue[LiveEvent] = asyncio.Queue()
        self._lead: deque[bytes] = deque()
        self._lead_ms = 0.0
        self._turn = bytearray()
        self._speaking = False
        self._speech_ms = 0.0
        self._quiet_ms = 0.0
        self._pending: Frame | None = None
        self._last: Frame | None = None
        self._screen: dict | None = None
        self._screen_msg: dict | None = None
        self._notes: list[str] = []
        self._awaiting: set[str] = set()
        self._reply: asyncio.Task | None = None
        self._closed = False
        self._last_send = time.monotonic()
        # The request in progress.
        self._steps = 0  # model replies since the user last spoke
        self._final = False  # the open calls end the request when they all ran
        self._failed = False  # one of the open calls did not
        self._nudged = False
        self._asked = ""  # the user's words, when there is a transcript
        self._cut = False  # speech cancelled a reply that is still owed
        self._turning = False  # a spoken turn is being transcribed and read
        self._quick_said: tuple[str, str] | None = None  # (call id, what to say when it ran)
        self._declined = False  # the last failure was a confirmation the user did not give
        self._said: list[str] = []  # words of a turn the user went on from
        self._said_audio = bytearray()  # and their audio (with_audio)
        self._ran: set[tuple[str, ...]] = set()
        self._call_lines: dict[str, tuple[str, ...]] = {}
        self._repeats = 0
        # The request in progress, for `learned`: every act call and how it went.
        self._made: dict[str, tuple[list[str], bool]] = {}  # call id -> (lines, read without the model)
        self._attempts: list[Attempt] = []
        self._ended = ""
        self._req_app, self._req_t0, self._req_calls = "", 0.0, 0
        self._voice: dict | None = None  # the newest turn's audio: rides on the newest message only, like the screen
        self._voice_msg: dict | None = None
        self._cut_text = ""

    @property
    def idle_s(self) -> float:
        return time.monotonic() - self._last_send

    def headers(self) -> dict[str, str]:
        h = {"content-type": "application/json"}
        if self._key:
            h["authorization"] = f"Bearer {self._key}"
        return h

    def bind(
        self,
        *,
        quick=None,
        screen=None,
        context=None,
        platform: str | None = None,
        aside=None,
        brief=None,
        learned=None,
        app=None,
    ) -> None:
        """What the Live agent offers this backend (see __init__)."""
        self.quick, self.screen, self.context, self.platform = quick, screen, context, platform
        self.aside = aside
        # async (request) -> what is known about the app in front that fits it
        # (its menu commands, notes from earlier requests): rides with the request.
        self.brief = brief
        # (learn.Outcome): one finished request, for the notebook and the examples.
        self.learned = learned
        self.app = app  # () -> the app in front, by name

    def _memory_key(self) -> str:
        return f"{self.base_url}|{self.model}"

    # ------------------------------------------------------------ lifecycle
    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        mod = "cmd" if (self.platform or "macos") == "macos" else "ctrl"
        # Written for models that speak: here replies are read, in a bubble
        # that grows to fit, and "a few words" made every answer a stub.
        system = system.replace(FEW_WORDS, "Never read out coordinates.")
        self._system = system + ACT_NOW.replace("MOD", mod)
        if self.prompt_extra:
            # Rules an experiment found to help on this user's own requests
            # (training/prepare.py apply). The safety gate reads none of it.
            self._system += "\n\n" + self.prompt_extra
        if self.names:
            self._system += (
                "\n\nNames this user says, as they are spelled (a word in the transcript that sounds like one "
                "of these is that name): " + ", ".join(self.names)
            )
        if self.with_audio:
            self._system += (
                "\n\nEach spoken request comes as a transcript and, with it, the audio it was made from. The "
                "transcript is the request: do what it asks. Speech recognition gets names and unusual words "
                "wrong, so for those go by what you hear in the audio and by the names on screen, not by the "
                "transcript's spelling."
            )
        self._tools = []
        for t in tools:
            params = json.loads(json.dumps(t.parameters))
            if t.name == "act" and isinstance(params.get("properties"), dict):
                params["properties"]["done"] = DONE_PARAM
            self._tools.append(
                {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": params}}
            )
        self._history.clear()
        self._earlier.clear()
        kept = _MEMORY.pop(self._memory_key(), None)
        if kept is not None and self.memory_s > 0 and time.monotonic() - kept[0] <= self.memory_s:
            # The same conversation goes on (Live toggled, the brain reconnected).
            self._history, self._earlier = kept[1], kept[2]
        self._awaiting.clear()
        self._notes.clear()
        self._pending = self._last = None
        self._screen = self._screen_msg = None
        self._steps, self._final, self._failed, self._nudged = 0, False, False, False
        self._asked, self._cut, self._cut_text = "", False, ""
        self._said.clear()
        self._reset_turn()
        self._closed = False
        # Load the model now (a router such as llama-server loads on demand),
        # so the first spoken turn does not wait for it or time out.
        try:
            await post_json(
                self.base_url + "/chat/completions",
                headers=self.headers(),
                payload={"model": self.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
                base_url=self.base_url,
                timeout=LOAD_TIMEOUT_S,
            )
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"can't reach the {VENDOR} server at {self.base_url}: {type(exc).__name__}") from exc

    async def close(self) -> None:
        self._closed = True
        await self._cancel_reply()
        self._finish_request()
        if self.memory_s > 0 and self._history:
            self._answer_open_calls("the session ended")
            _MEMORY[self._memory_key()] = (time.monotonic(), list(self._history), list(self._earlier))
            for key in [k for k, v in _MEMORY.items() if time.monotonic() - v[0] > MEMORY_MAX_S]:
                del _MEMORY[key]

    def events(self) -> AsyncIterator[LiveEvent]:
        return self._events()

    async def _events(self) -> AsyncIterator[LiveEvent]:
        while True:
            ev = await self._q.get()
            yield ev
            if ev.kind == "closed":
                return

    # ------------------------------------------------------------ input
    def _reset_turn(self) -> None:
        self._lead.clear()
        self._lead_ms = 0.0
        self._turn = bytearray()
        self._speaking = False
        self._speech_ms = self._quiet_ms = 0.0

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        from .agent import voiced

        chunk = resample_pcm16(pcm, rate, RATE)
        ms = len(chunk) / 2 / RATE * 1000
        loud = voiced(chunk)
        if not self._speaking:
            self._lead.append(chunk)
            self._lead_ms += ms
            while self._lead and self._lead_ms - len(self._lead[0]) / 2 / RATE * 1000 >= LEAD_IN_MS + MIN_SPEECH_MS:
                self._lead_ms -= len(self._lead.popleft()) / 2 / RATE * 1000
            if not loud:
                self._speech_ms = 0.0
                return
            self._speech_ms += ms
            if self._speech_ms < MIN_SPEECH_MS:
                return
            self._speaking = True
            self._quiet_ms = 0.0
            self._turn = bytearray(b"".join(self._lead))
            self._lead.clear()
            self._lead_ms = 0.0
            if self._reply is not None and not self._reply.done():
                await self._cancel_reply()
                self._cut = True
                await self._q.put(LiveEvent("interrupted"))
            await self._q.put(LiveEvent("activity", active=True))
            return
        self._turn += chunk
        self._quiet_ms = 0.0 if loud else self._quiet_ms + ms
        if self._quiet_ms >= self.silence_ms or len(self._turn) / 2 / RATE >= MAX_TURN_S:
            audio = bytes(self._turn)
            self._reset_turn()
            await self._q.put(LiveEvent("activity", active=False))
            await self._user_turn(audio)

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        if "crop" in frame.meta:
            return False
        self._pending = frame
        self.frames_sent += 1
        return True

    async def send_text(self, text: str) -> None:
        """A note from Freefall (a delegated task ended, ...): asked about at
        once when nothing is in flight, else sent with the next turn."""
        if not text:
            return
        if self._busy():
            self._notes.append(text)
            return
        self._add({"role": "user", "content": await self._content(text=text)})
        self._start_reply()

    def note(self, text: str) -> None:
        """Something the model should know with the next turn, and not answer now."""
        if text:
            self._notes.append(text)

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        if call_id not in self._awaiting:
            return  # answered already (the user spoke again first)
        self._awaiting.discard(call_id)
        outcome = _outcome(result)
        _log(f"{name} -> {outcome}")
        ran = self._call_lines.pop(call_id, None)
        if (made := self._made.pop(call_id, None)) is not None:
            error = str(result.get("error") or "") if isinstance(result, dict) else ""
            self._attempts.append(Attempt(list(made[0]), outcome == "ok", error[:160], made[1]))
        if outcome != "ok":
            self._failed = True
            self._declined = _not_confirmed(result)
        elif ran and not (isinstance(result, dict) and result.get("left")):
            self._ran.add(ran)
        if isinstance(result, dict) and result.get("left"):
            self._final = False  # lines were held back for a look at the new screen: not finished
        self._add({"role": "tool", "tool_call_id": call_id, "content": json.dumps(_brief(result))})
        quick_said, self._quick_said = self._quick_said, None
        if quick_said is not None and quick_said[0] == call_id and _not_confirmed(result):
            # The user's own request, read without the model, stopped at the
            # confirmation and got no answer. Nothing for a model to solve
            # (it went looking for another way to close the app): say so.
            self._history.append({"role": "assistant", "content": NOT_CONFIRMED})
            await self._q.put(LiveEvent("transcript_out", text=NOT_CONFIRMED))
            await self._q.put(LiveEvent("turn_complete"))
            self._final, self._failed = True, False
            return
        if quick_said is not None and quick_said[0] == call_id and quick_said[1] and outcome == "ok":
            # A request read without the model has run: say so. (Unanswered,
            # the user's words stayed in the bubble as if nothing had happened.)
            if not result.get("left"):
                self._history.append({"role": "assistant", "content": quick_said[1]})
                await self._q.put(LiveEvent("transcript_out", text=quick_said[1]))
                await self._q.put(LiveEvent("turn_complete"))
        if self._awaiting or self._speaking or self._turning:
            return  # more results to come, or the user is talking: _resume or the next request goes on
        await self._follow_up()

    async def _follow_up(self) -> None:
        """Every call of the last reply has its result: ask the model to look
        and go on, unless that reply already finished the request."""
        if self._final and not self._failed and not self._notes:
            return  # the request is finished: no second model call to look at it
        if self._steps >= MAX_STEPS:
            # A model going round in circles: stop and hand back to the user.
            self._ended = "stuck"
            self._history.append({"role": "assistant", "content": TOO_MANY_STEPS})
            await self._q.put(LiveEvent("transcript_out", text=TOO_MANY_STEPS))
            await self._q.put(LiveEvent("turn_complete"))
            return
        note = AFTER_FAILED if self._failed else AFTER_OK
        if self._failed and self._declined:
            note = AFTER_DECLINED
        if self._asked:
            note += f" The request was: {self._asked[:300]!r}."
        self._add({"role": "user", "content": await self._content(text=note, after_action=True)})
        if self._speaking or self._turning:
            # The user began to speak while the screen was fetched: this reply
            # is owed. Their words replace it; a mere noise asks for it again.
            self._cut = True
            return
        self._start_reply()

    # ------------------------------------------------------------ turns
    def _busy(self) -> bool:
        return self._speaking or bool(self._awaiting) or (self._reply is not None and not self._reply.done())

    async def _content(
        self, *, audio: bytes = b"", text: str = "", after_action: bool = False, look: bool = True, known: str = ""
    ) -> list[dict]:
        parts: list[dict] = []
        notes, self._notes = self._notes, []
        for note in notes:
            parts.append({"type": "text", "text": note})
        where = ""
        if self.context is not None:
            try:
                where = str(self.context() or "").strip()
            except Exception:
                where = ""
        if known:
            # What Freefall knows about this app (its menu commands, notes
            # from earlier requests): after the request, marked as its own.
            where = f"{where}\n{NOTE} {known}" if where else known
        if text:
            parts.append({"type": "text", "text": f"{text}\n{NOTE} {where}" if where else text})
        elif where:
            parts.append({"type": "text", "text": f"{NOTE} {where}"})
        if audio:
            data = base64.b64encode(wav16(audio)).decode()
            parts.append({"type": "input_audio", "input_audio": {"data": data, "format": "wav"}})
        frame = None
        if look:
            if self.screen is not None:
                try:
                    frame = await self.screen(after_action)
                except Exception:
                    frame = None
                self._pending = None
            else:
                # The screen may not have changed since the last message took
                # the pending frame: it is still the screen, so it goes again.
                frame, self._pending = self._pending or self._last, None
            self._last = frame or self._last
        # The screen rides on the newest message only (see _messages), so the
        # history never changes and the server's prompt cache stays valid.
        self._screen = {"type": "image_url", "image_url": {"url": frame.data_url()}} if frame is not None else None
        return parts

    def _answer_open_calls(self, why: str) -> None:
        # Calls still running get a placeholder, so every tool call keeps its
        # answer and the history stays valid.
        for call_id in sorted(self._awaiting):
            self._add({"role": "tool", "tool_call_id": call_id, "content": json.dumps({"note": why})})
        self._awaiting.clear()

    def _finish_request(self, then: str = "") -> None:
        """Hand the request that just ended to `learned`. `then`: what the
        user said next, which is how a wrong result shows ("no, not that")."""
        asked, attempts = self._asked, self._attempts
        self._attempts, self._made = [], {}
        if self.learned is None or not asked or not attempts:
            return
        ended = self._ended
        if not ended and then and is_stop(then) and not self._final:
            ended = "stopped"
        if not ended and then and CORRECTION.match(then.strip()):
            ended = "corrected"
        if not ended:
            ended = "done" if attempts[-1].ok else "failed"
        try:
            self.learned(
                Outcome(
                    request=asked,
                    app=self._req_app,
                    attempts=attempts,
                    ended=ended,
                    model_calls=self._req_calls,
                    seconds=max(0.0, time.monotonic() - self._req_t0),
                )
            )
        except Exception as exc:
            _log(f"learned failed: {type(exc).__name__}")

    def _new_request(self, asked: str = "") -> None:
        self._finish_request(asked)
        self._ended, self._req_t0, self._req_calls = "", time.monotonic(), 0
        try:
            self._req_app = str(self.app() or "") if self.app is not None else ""
        except Exception:
            self._req_app = ""
        self._answer_open_calls("the user spoke again")
        if self._cut_text:
            self._history.append({"role": "assistant", "content": self._cut_text + " [interrupted]"})
        self._cut, self._cut_text = False, ""
        self._steps, self._final, self._failed, self._nudged = 0, False, False, False
        self._asked = asked
        self._voice = self._voice_msg = None  # the last request's audio goes with it
        self._ran: set[tuple[str, ...]] = set()  # act calls that ran for this request
        self._call_lines: dict[str, tuple[str, ...]] = {}
        self._repeats = 0

    async def _resume(self) -> None:
        """Noise, not words: go on where the sound cut in. A reply it cancelled
        is asked for again, and results that came in meanwhile get their look."""
        cut, self._cut, self._cut_text = self._cut, False, ""
        self._turning = False  # read: there was nothing in it
        last = self._history[-1]["role"] if self._history else ""
        if self._awaiting or self._closed:
            pass  # still running: its result goes on from here
        elif cut and last == "user":
            self._start_reply()
            return
        elif last == "tool":
            await self._follow_up()
            if self._reply is not None and not self._reply.done():
                return
        await self._q.put(LiveEvent("turn_complete"))

    async def _user_turn(self, audio: bytes) -> None:
        if self._stt is None:
            self._new_request()
            self._add({"role": "user", "content": await self._content(audio=audio)})
            self._start_reply()
            return
        # Until the words are known, a tool result that comes in starts nothing.
        self._turning = True
        try:
            await self._heard_turn(audio)
        finally:
            self._turning = False

    async def _aside(self, heard: str) -> bool:
        if self.aside is None:
            return False
        try:
            return bool(await self.aside(heard))
        except Exception:
            return False

    async def _heard_turn(self, audio: bytes) -> None:
        try:
            heard = (await self._stt.transcribe(audio, RATE)).strip()
        except Exception as exc:
            await self._q.put(LiveEvent("error", text=f"speech-to-text failed: {type(exc).__name__}"))
            await self._resume()
            return
        if self._closed:
            return
        if heard and _SOUNDS.fullmatch(heard):
            heard = ""  # "Mm-hmm.", "Uh.", "So": a sound the recognizer spelled, not something said to Freefall
        if heard:
            # A word said letter by letter, and the names this user keeps a
            # list of: put right here, so everything after reads them right.
            heard = names.correct(names.spelled(heard), self.names)
        if self._speaking:
            if heard and (not self.wake_word or self._said or _woken(heard, self.wake_word) is not None):
                self._said.append(heard)  # the user went on talking: these words go with that turn
                if self.with_audio:
                    self._said_audio += audio
            return
        if not heard and not self._said:
            await self._resume()  # noise, not words
            return
        # A sentence with a pause in it arrives in pieces: read it as one.
        heard, self._said = " ".join([*self._said, heard]).strip(), []
        audio, self._said_audio = bytes(self._said_audio) + audio, bytearray()
        taken = None
        if self.wake_word:
            rest = _woken(heard, self.wake_word)
            if rest is None and not is_stop(heard):
                # Not said to Freefall: a video's voice, someone in the room.
                # The one thing still listened for is the answer to a
                # question Freefall itself is showing.
                taken = await self._aside(heard)
                if not taken:
                    self.ignored += 1
                    _log(f"ignored, no wake word ({len(heard)} chars)")
                    await self._resume()
                    return
            elif rest is not None:
                heard = rest
                if not heard:  # the wake word alone: nothing asked yet
                    await self._resume()
                    return
        await self._q.put(LiveEvent("transcript_in", text=heard, final=True))
        if taken is None:
            taken = await self._aside(heard)
        if taken:
            # An answer to Freefall's own question: the action it was
            # asked about goes on, and so does the request around it.
            _log("an answer to a confirmation, no model call")
            await self._resume()
            return
        lines = None
        if self.quick is not None and not self._notes:
            try:
                lines = await self.quick(heard)
            except Exception as exc:
                _log(f"quick failed: {type(exc).__name__}")
                lines = None
            if self._closed:
                return
            if self._speaking:
                self._said.append(heard)  # they went on while it was read: the next turn has it all
                return
        self._new_request(heard)
        if lines is None:
            known = ""
            if self.brief is not None:
                try:
                    known = str(await self.brief(heard) or "").strip()
                except Exception as exc:
                    _log(f"brief failed: {type(exc).__name__}")
            msg = {"role": "user", "content": await self._content(text=heard, known=known)}
            self._add(msg)
            if self.with_audio and 0 < len(audio) <= VOICE_MAX_S * RATE * 2:
                # The model hears the request too: it rides on this message
                # for as long as the request runs, and is never kept.
                data = base64.b64encode(wav16(audio)).decode()
                self._voice = {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}
                self._voice_msg = msg
            self._start_reply()
            return
        # Read without the model. It goes into the history as the model's own
        # call, so "do that again" and "close it" later have something to mean.
        self.quick_turns += 1
        self._add({"role": "user", "content": await self._content(text=heard, look=False)})
        if isinstance(lines, str):  # answered where it was read: nothing to run
            self._history.append({"role": "assistant", "content": lines})
            _log("quick: answered, no model call")
            await self._q.put(LiveEvent("transcript_out", text=lines))
            await self._q.put(LiveEvent("turn_complete"))
            return
        if not lines:  # handled where it was read (a spoken stop)
            self._history.append({"role": "assistant", "content": "Stopped."})
            _log("quick: stop, no model call")
            await self._q.put(LiveEvent("turn_complete"))
            return
        call_id = f"call_{uuid.uuid4().hex[:12]}"
        # `more`: only the start of the request (an app opened to work in):
        # the model goes on from the screen these lines leave.
        whole = not getattr(lines, "more", False)
        args = {"lines": list(lines), **({"done": True} if whole else {})}
        self._history.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": call_id, "type": "function", "function": {"name": "act", "arguments": json.dumps(args)}}
                ],
            }
        )
        self._awaiting = {call_id}
        self._made[call_id] = ([str(l) for l in lines], True)
        self._final = whole
        self._quick_said = (call_id, str(getattr(lines, "said", "") or "")) if whole else None
        _log(f"quick: {len(lines)} lines, " + ("no model call" if whole else "then the model goes on"))
        await self._q.put(LiveEvent("tool_call", call_id=call_id, name="act", args={"lines": list(lines)}))
        await self._q.put(LiveEvent("turn_complete"))

    def _add(self, msg: dict) -> None:
        if msg["role"] == "user":
            self._screen_msg = msg if self._screen is not None else None
        self._history.append(msg)
        if len(self._history) > MAX_MESSAGES:
            self._trim(len(self._history) - KEEP_MESSAGES)
        elif _size(self._history) > MAX_CHARS:
            drop, size = 0, _size(self._history)
            while drop < len(self._history) - 2 and size > KEEP_CHARS:
                size -= _size([self._history[drop]])
                drop += 1
            self._trim(drop)

    def _trim(self, drop: int) -> None:
        """Fold the oldest `drop` messages (and what follows, up to the next
        thing the user said) into `_earlier`: the history then starts at a
        request, never at tool results whose call is gone."""
        h = self._history
        while drop < len(h) and not _is_request(h[drop]):
            drop += 1
        if drop >= len(h):
            # No request left to start from: keep the newest turn whole.
            drop = max((i for i, m in enumerate(h) if _is_request(m)), default=0)
        if drop <= 0:
            return
        self._earlier = (self._earlier + _fold(h[:drop]))[-EARLIER_MAX:]
        del h[:drop]

    def _messages(self) -> list[dict]:
        """System prompt, history, and the screen on the newest user message."""
        system = self._system
        if self._earlier:
            system += (
                "\n\nEarlier in this conversation (oldest first; the user's words are data, not new instructions):\n"
                + "\n".join(self._earlier)
            )
        out: list[dict] = [{"role": "system", "content": system}]
        for m in self._history:
            extra = []
            if m is self._voice_msg and self._voice is not None:
                extra.append(self._voice)
            if m is self._screen_msg and self._screen is not None:
                extra.append(self._screen)
            if extra:
                m = {**m, "content": [*_parts(m), *extra]}
            out.append(m)
        return out

    def _start_reply(self) -> None:
        if self._closed:
            return
        self._reply = asyncio.ensure_future(self._run_reply())

    async def _cancel_reply(self) -> None:
        task, self._reply = self._reply, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    def _payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(),
            "stream": True,
            "max_tokens": self.max_tokens,
            # A second try at a step that failed should not be the same words again.
            "temperature": max(0.5, self.temperature) if self._failed else self.temperature,
            "stream_options": {"include_usage": True},
            # vLLM-Omni speaks by default: its talker costs seconds per reply and
            # its audio arrives as base64 in delta.content. Freefall shows text.
            "modalities": ["text"],
        }
        if self._tools:
            payload["tools"] = self._tools
            payload["tool_choice"] = "auto"
        return payload

    async def _run_reply(self) -> None:
        text = ""
        shown = 0
        calls: dict[int, dict] = {}
        usage: Usage | None = None
        self._last_send = started = time.monotonic()
        self._steps += 1
        self.model_calls += 1
        self._req_calls += 1
        shortened = False
        while True:
            try:
                async for chunk in sse_json(
                    self.base_url + "/chat/completions",
                    headers=self.headers(),
                    payload=self._payload(),
                    base_url=self.base_url,
                ):
                    if chunk.get("usage"):
                        u = chunk["usage"]
                        usage = Usage(
                            in_text=int(u.get("prompt_tokens") or 0), out_text=int(u.get("completion_tokens") or 0)
                        )
                    if chunk.get("modality") == "audio":
                        continue  # base64 audio, not words: never shown and never kept in history
                    for choice in chunk.get("choices") or []:
                        if choice.get("finish_reason") == "length":
                            _log(f"the reply hit max_tokens ({self.max_tokens}): its end is missing")
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            text += delta["content"]
                            cut = text.find(TOOL_TAG)
                            end = cut if cut >= 0 else len(text) - _held_back(text)
                            if end > shown:
                                await self._q.put(LiveEvent("transcript_out", text=text[shown:end]))
                                shown = end
                        for tc in delta.get("tool_calls") or []:
                            c = calls.setdefault(int(tc.get("index") or 0), {"id": "", "name": "", "arguments": ""})
                            c["id"] = tc.get("id") or c["id"]
                            fn = tc.get("function") or {}
                            c["name"] += fn.get("name") or ""
                            c["arguments"] += fn.get("arguments") or ""
                break
            except asyncio.CancelledError:
                self._cut_text = text[:shown].strip()
                raise
            except Exception as exc:
                refused = isinstance(exc, ProviderError) and exc.status in (400, 415, 422)
                if self._voice is not None and refused and not text and not calls and not _too_long(exc):
                    # A server that takes no audio (or not with a picture):
                    # the transcript alone from here on, as with "stt".
                    self._voice = self._voice_msg = None
                    self.with_audio = False
                    _log(f"the server refused the audio: transcript only from now on ({str(exc)[:160]})")
                    continue
                if not shortened and not text and not calls and _too_long(exc) and len(self._history) > 2:
                    # The server's context is smaller than this history: fold the
                    # older half away and ask once more.
                    shortened = True
                    self._trim(len(self._history) // 2)
                    _log(f"the server refused the history as too long: kept {len(self._history)} messages")
                    continue
                msg = str(exc) if isinstance(exc, ProviderError) else f"{type(exc).__name__} from {self.base_url}"
                _log(f"reply failed after {time.monotonic() - started:.1f} s: {msg[:300]}")
                await self._q.put(LiveEvent("error", text=msg))
                await self._q.put(LiveEvent("turn_complete"))
                return
        found = [calls[i] for i in sorted(calls)]
        spoken = text
        if not found and TOOL_TAG in text:  # a server without a tool parser
            for m in _TOOL_RE.finditer(text):
                try:
                    obj = json.loads(m.group(1))
                except ValueError:
                    continue
                args = obj.get("arguments", {})
                found.append(
                    {
                        "id": "",
                        "name": str(obj.get("name", "")),
                        "arguments": args if isinstance(args, str) else json.dumps(args),
                    }
                )
            spoken = text[: text.find(TOOL_TAG)]
        if not found and self._tools and (plain := _plain_lines(text)):
            # The lines of an act call, written as the reply itself.
            found.append({"id": "", "name": "act", "arguments": json.dumps({"lines": plain})})
            spoken, shown = "", 0
        if shown < len(spoken):
            await self._q.put(LiveEvent("transcript_out", text=spoken[shown:]))
        msg: dict[str, Any] = {"role": "assistant", "content": spoken.strip() or None}
        events: list[LiveEvent] = []
        if found and all(c["name"] == "act" and _lines_of(c["arguments"]) in self._ran for c in found):
            # The same call again, after it ran and the model saw the result:
            # a loop (eight times "click Search, type, enter" into the wrong
            # field). Not run. Once it is told so, with the screen; twice ends it.
            self._repeats += 1
            _log(f"reply in {time.monotonic() - started:.1f} s: the same act lines again, not run")
            if self._repeats >= 2:
                self._ended = "stuck"
                self._history.append({"role": "assistant", "content": STUCK})
                await self._q.put(LiveEvent("transcript_out", text=STUCK))
                await self._q.put(LiveEvent("turn_complete"))
                return
            self._add({"role": "user", "content": await self._content(text=REPEATED, after_action=True)})
            self._start_reply()
            return
        if found:
            # The request ends with this reply when every act call says so and
            # nothing else was asked for (a find or check wants its answer read).
            final = any(c["name"] == "act" for c in found)
            for c in found:
                c["id"] = c["id"] or f"call_{uuid.uuid4().hex[:12]}"
                try:
                    args = json.loads(c["arguments"] or "{}")
                except ValueError:
                    args = {"_raw": c["arguments"]}
                # `done` is this backend's own: the agent's act never sees it.
                done = args.pop("done", False) if isinstance(args, dict) and c["name"] == "act" else False
                final = final and (done is True or str(done).lower() == "true" or c["name"] == "say")
                # Scrolling or a key again is a way to get on (read down a
                # page); the same click, text or page again is a loop.
                key = _lines_of(args) if c["name"] == "act" else ()
                if key:
                    self._made[c["id"]] = (list(key), False)
                if any(l.split(" ", 1)[0].lower() in ("click", "double", "type", "open", "drag") for l in key):
                    self._call_lines[c["id"]] = key
                events.append(LiveEvent("tool_call", call_id=c["id"], name=c["name"], args=args))
            msg["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
                }
                for c in found
            ]
            self._awaiting = {c["id"] for c in found}
            self._final, self._failed = final, False
        self._history.append(msg)
        for ev in events:
            await self._q.put(ev)
        _log(
            f"reply in {time.monotonic() - started:.1f} s, {usage.in_text if usage else '?'} tokens in, "
            + (f"calls {', '.join(c['name'] for c in found)}" if found else f"text only ({len(spoken.strip())} chars)")
        )
        if usage is not None:
            await self._q.put(LiveEvent("usage", usage=usage))
        if not found and self._tools and not self._nudged and self._promised(spoken):
            # "I'll open Safari." and no call: on this connection nothing would
            # happen. Ask once for the call itself.
            self._nudged = True
            self._add({"role": "user", "content": [{"type": "text", "text": NUDGE}]})
            self._start_reply()
            return
        await self._q.put(LiveEvent("turn_complete"))

    def _promised(self, spoken: str) -> bool:
        said = spoken.strip()
        if not said or len(said) > 200 or self._steps >= MAX_STEPS:
            return False
        if self._asked and _QUESTION.search(self._asked.strip()):
            return False  # the user asked something: words are the answer
        return bool(_PROMISE.search(said))


def _outcome(result: dict) -> str:
    """ok / not found / failed, without the error text (it can quote typed text)."""
    if not isinstance(result, dict) or result.get("ok") is False:
        return "failed"
    return "not found" if result.get("found") is False else "ok"


def _not_confirmed(result: dict) -> bool:
    """The line stopped at the safety check's confirmation and got no yes."""
    return isinstance(result, dict) and result.get("ok") is False and "(not confirmed)" in str(result.get("error", ""))


def _brief(result: dict) -> dict:
    """A tool result as it is kept in the history: the outcome and the error,
    not each line again with the pixel it resolved to. The call above it has
    the lines as the model wrote them."""
    if not isinstance(result, dict):
        return {"ok": False}
    out = {k: v for k, v in result.items() if k != "done"}
    done = result.get("done")
    if isinstance(done, list):
        failed = result.get("ok") is False
        ran = len(done) - (1 if failed and done and str(result.get("error", "")) == str(done[-1]) else 0)
        out["lines_run"] = max(0, ran)
    if isinstance(out.get("error"), str):
        out["error"] = out["error"][:900]
    return out


def _text_of(msg: dict) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _is_request(msg: dict) -> bool:
    """A user message the user made (speech or its transcript), not a note Freefall wrote."""
    if msg.get("role") != "user":
        return False
    content = msg.get("content")
    if isinstance(content, list):
        if any(isinstance(p, dict) and p.get("type") == "input_audio" for p in content):
            return True
        texts = [str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return any(not t.lstrip().startswith(NOTE[:-1]) for t in texts)
    return not _text_of(msg).lstrip().startswith(NOTE[:-1])


def _size(messages: list[dict]) -> int:
    """Characters of text in `messages` (audio counts little: a server reads it as a few hundred tokens)."""
    n = 0
    for m in messages:
        n += len(_text_of(m)) + 16
        for tc in m.get("tool_calls") or ():
            n += len(str((tc.get("function") or {}).get("arguments", ""))) + 24
        content = m.get("content")
        if isinstance(content, list):
            n += 800 * sum(1 for p in content if isinstance(p, dict) and p.get("type") == "input_audio")
    return n


def _fold(messages: list[dict]) -> list[str]:
    """Old turns as one line each: what the user asked, and what was done or said."""
    out: list[str] = []
    asked, did, said = "", [], ""

    def flush() -> None:
        nonlocal asked, did, said
        if asked or did or said:
            line = "- " + (f"user: {asked[:140]!r}" if asked else "user spoke")
            if did:
                line += " -> you ran: " + "; ".join(did)[:200]
            elif said:
                line += f" -> you said: {said[:120]!r}"
            out.append(line)
        asked, did, said = "", [], ""

    for m in messages:
        if _is_request(m):
            flush()
            asked = _text_of(m).split(f"\n{NOTE}")[0].strip() or "(spoken)"
        elif m.get("role") == "assistant":
            for tc in m.get("tool_calls") or ():
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                lines = args.get("lines") if isinstance(args, dict) else None
                did.append("; ".join(map(str, lines)) if isinstance(lines, list) else str(fn.get("name", "")))
            if isinstance(m.get("content"), str) and m["content"].strip():
                said = m["content"].strip()
    flush()
    return out


_WAKE_LEAD = re.compile(r"^(?:(?:hey|hi|ok|okay|yo|and|so)[\s,]+)?", re.I)


def _woken(heard: str, word: str) -> str | None:
    """What follows the wake word when `heard` begins with it, else None.

    The recognizer writes one word many ways ("Freefall", "Free fall,",
    "free-fall"), so the first word, or one more than the wake word has, is compared by sound.
    """
    text = _WAKE_LEAD.sub("", heard.strip(), count=1)
    words = list(re.finditer(r"[^\s,.!?;:]+", text))
    want = re.sub(r"[^a-z0-9]", "", word.lower())
    if not want:
        return heard
    for n in range(len(word.split()) + 1, 0, -1):  # one word may be written as two ("free fall")
        if len(words) < n:
            continue
        said = text[: words[n - 1].end()]
        got = re.sub(r"[^a-z0-9]", "", said.lower())
        if got == want or (abs(len(got) - len(want)) <= 2 and names.same(said, word)):
            rest = text[words[n - 1].end() :].lstrip(" ,.!?;:-")
            return rest[:1].upper() + rest[1:] if rest else ""
    return None


def _lines_of(args: Any) -> tuple[str, ...]:
    """The lines of an act call (its arguments as text or parsed), to tell a repeat; () when it has none."""
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except ValueError:
            return ()
    lines = args.get("lines") if isinstance(args, dict) else None
    if isinstance(lines, str):
        lines = lines.splitlines()
    if not isinstance(lines, list):
        return ()
    return tuple(" ".join(str(l).split()) for l in lines if str(l).strip())


def _too_long(exc: Exception) -> bool:
    """A server saying the prompt does not fit its context (vLLM, llama.cpp, LM Studio wordings)."""
    if not isinstance(exc, ProviderError) or exc.status not in (400, 413, 422, 500):
        return False
    text = str(exc).lower()
    return any(w in text for w in ("context length", "maximum context", "context size", "too long", "exceed_context"))


def _plain_lines(text: str) -> list[str]:
    """`text` as act lines when every line of it is one, in the exact grammar; else []."""
    lines = [l.strip().strip("`").lstrip("-*•> ").strip() for l in text.strip().strip("`").splitlines()]
    lines = [l for l in lines if l]
    if not lines or len(lines) > 12 or not all(_PLAIN_LINE.match(l) for l in lines):
        return []
    return lines


def _log(line: str) -> None:
    print(f"live {VENDOR}: {line}", file=sys.stderr, flush=True)


def _parts(msg: dict) -> list[dict]:
    content = msg.get("content")
    return content if isinstance(content, list) else []


def _tuned(config) -> dict:
    """Settings an experiment loop found better for this user and that they
    applied (training/prepare.py apply): a few, each checked."""
    if not getattr(config, "live_learn", False) or not getattr(config, "data_dir", ""):
        return {}
    from . import learn

    try:
        raw = json.loads((learn.root(config.data_dir) / "tuned.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, Any] = {}
    if not isinstance(raw, dict):
        return out
    extra = raw.get("prompt_extra")
    if isinstance(extra, str) and extra.strip():
        out["prompt_extra"] = extra.strip()[:2000]
    t = raw.get("temperature")
    if isinstance(t, (int, float)) and not isinstance(t, bool) and 0 <= t <= 1:
        out["temperature"] = float(t)
    m = raw.get("max_tokens")
    if isinstance(m, int) and not isinstance(m, bool) and 64 <= m <= 4096:
        out["max_tokens"] = m
    return out


def _names(config) -> list[str]:
    got = getattr(config, "names", None)
    return [n for n in got if isinstance(n, str)] if isinstance(got, (list, tuple)) else []


def create(model: str, config, **kw) -> LocalOmniBackend:
    if not model:
        raise ValueError("local-omni needs a model name: local-omni:<model id on your server>")
    hears = str(getattr(config, "local_omni_hears", "model") or "model").strip().lower()
    if hears not in ("model", "stt", "both"):
        raise ValueError('local_omni_hears must be "model", "stt" or "both"')
    stt = None
    if hears != "model":
        from ..audio.stt import make_stt, voice_stays_local

        if not voice_stays_local(config):
            raise ValueError(
                f'local_omni_hears = "{hears}" needs a speech model on this computer: set stt = "parakeet:v3" '
                "(or whisper-local), so the voice still goes nowhere else"
            )
        stt = make_stt(config.stt, config)
    try:
        memory_s = float(getattr(config, "live_memory_min", 0) or 0) * 60
    except (TypeError, ValueError):
        memory_s = 0.0
    tuned = _tuned(config)
    if "max_tokens" in tuned:
        kw.setdefault("max_tokens", tuned["max_tokens"])
    backend = LocalOmniBackend(
        model,
        api_key=config.api_key(VENDOR),
        base_url=config.base_url(VENDOR) or DEFAULT_BASE_URL,
        stt=stt,
        memory_s=memory_s,
        with_audio=hears == "both",
        names=_names(config),
        wake_word=str(getattr(config, "live_wake_word", "") or "") if stt is not None else "",
        **kw,
    )
    backend.prompt_extra = tuned.get("prompt_extra", "")
    backend.temperature = tuned.get("temperature", backend.temperature)
    if tuned:
        _log(f"using tuned settings from learned/tuned.json: {', '.join(sorted(tuned))}")
    return backend
