"""Click grounding on a MiniCPM-o model you host (`grounder = "minicpm:<model>"`).

For llama.cpp's `llama-server` running MiniCPM-o 4.5 or a click fine-tune of
it (Echo Vision 1, or your own). When the accessibility tree cannot find a
described target, Live's `find` asks this model where it is. Nothing goes to a
cloud company: the frame and the target text go only to `base_urls.minicpm`
(default http://127.0.0.1:8081/v1; cleartext http is refused off loopback, so
reach another machine through an SSH tunnel or https).

The request is the one the click fine-tunes were trained on (ported from
github.com/deegolol/echo, MIT, `src/freefall/live/swoop.py`):

- the frame as a JPEG at most 1280 px wide, then `Click point for: <target>`;
- the answer is `XXX YYY`, two three-digit numbers on a 000-999 grid, or
  `none`; a llama.cpp grammar allows nothing else, and decoding is greedy;
- thinking is turned off in the chat template.

A server that has a LoRA adapter loaded gets it switched on for these
requests only (`lora` in the body), so the same server can plan without it.
A server that refuses the `grammar` field (not llama.cpp) is asked once more
without it and the first two numbers of the reply are used.

Not ported yet: Echo's second, zoomed pass. It needs a native-resolution crop
from the client, and Freefall's frames are already scaled to 1280 px.
"""

from __future__ import annotations

import base64
import math
import re
from io import BytesIO

from ..providers._http import client, post_json
from ..providers.base import ProviderError
from ..types import Frame

VENDOR = "minicpm"
DEFAULT_BASE_URL = "http://127.0.0.1:8081/v1"
PROMPT = "Click point for: {target}"
WIDTH = 1280
GRID = 1000
GRAMMAR = 'root ::= "none" | [0-9]{3} " " [0-9]{3}'
TIMEOUT_S = 8.0
_ANSWER = re.compile(r"\s*([0-9]{1,3})\s+([0-9]{1,3})\s*")
_LOOSE = re.compile(r"(?<![0-9])([0-9]{1,3})[^0-9]+([0-9]{1,3})(?![0-9])")


def image_part(frame: Frame) -> dict:
    """The frame as the model saw it in training: at most 1280 px wide, JPEG."""
    if frame.width <= WIDTH:
        return {"type": "image_url", "image_url": {"url": frame.data_url()}}
    from PIL import Image

    with Image.open(BytesIO(frame.jpeg)) as im:
        im = im.convert("RGB").resize(
            (WIDTH, max(1, round(frame.height * WIDTH / frame.width))), Image.Resampling.LANCZOS
        )
        buf = BytesIO()
        im.save(buf, "JPEG", quality=90)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def build_payload(model: str, frame: Frame, target: str, *, lora: bool, grammar: bool = True) -> dict:
    body: dict = {
        "messages": [
            {
                "role": "user",
                "content": [
                    image_part(frame),
                    {"type": "text", "text": PROMPT.format(target=target.strip().rstrip("."))},
                ],
            }
        ],
        "max_tokens": 12,
        "temperature": 0,
        "cache_prompt": True,
        "logprobs": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if model:
        body["model"] = model
    if grammar:
        body["grammar"] = GRAMMAR
    if lora:
        body["lora"] = [{"id": 0, "scale": 1.0}]
    return body


def parse_answer(text: str, *, strict: bool = True) -> tuple[float, float] | None:
    """`XXX YYY` -> the cell centres as 0..1 fractions; None for `none` or anything else."""
    m = _ANSWER.fullmatch(text or "") if strict else _LOOSE.search(text or "")
    if not m:
        return None
    return (int(m.group(1)) + 0.5) / GRID, (int(m.group(2)) + 0.5) / GRID


def digit_confidence(choice: dict) -> float | None:
    """Probability of the least certain coordinate token, None when the server sent no usable logprobs."""
    answer = ((choice.get("message") or {}).get("content") or "").strip()
    if not re.fullmatch(r"[0-9]{3} [0-9]{3}", answer):
        return None
    expected = answer.replace(" ", "")
    scores: list[float] = []
    digits = ""
    for entry in reversed((choice.get("logprobs") or {}).get("content") or []):
        token = re.sub(r"[^0-9]", "", str(entry.get("token", "")))
        if not token:
            continue
        lp = entry.get("logprob")
        if not isinstance(lp, (int, float)) or not lp <= 0:
            return None
        scores.append(float(lp))
        digits = token + digits
        if len(digits) >= len(expected):
            return math.exp(min(scores)) if digits == expected else None
    return None


class MiniCPMGrounder:
    """Same shape as ProviderGrounder: `await locate(target, frame)` -> frame pixels or None."""

    race = True  # free to ask: the resolver runs it alongside the accessibility lookup

    def __init__(self, spec: str, config, *, post=post_json):
        _, _, rest = spec.partition(":")
        if rest.startswith(("http://", "https://")):  # Echo's form: minicpm:http://host:port/v1
            from ..config import check_base_url

            check_base_url(VENDOR, rest)
            self.model, self.base_url = "", rest.rstrip("/")
        else:
            self.model = rest
            self.base_url = (config.base_url(VENDOR) or DEFAULT_BASE_URL).rstrip("/")
        self._key = config.api_key(VENDOR)
        self._post = post
        self._lora: bool | None = None
        self._grammar = True
        self.name = spec if self.model else VENDOR  # never a URL in logs
        self.spec = spec
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.last_confidence: float | None = None

    def headers(self) -> dict[str, str]:
        h = {"content-type": "application/json"}
        if self._key:
            h["authorization"] = f"Bearer {self._key}"
        return h

    async def _has_lora(self) -> bool:
        """Whether the server has an adapter loaded (llama-server's GET /lora-adapters). Asked once."""
        if self._lora is None:
            self._lora = False
            root = self.base_url[: -len("/v1")] if self.base_url.endswith("/v1") else self.base_url
            try:
                resp = await client(self.base_url).get(root + "/lora-adapters", headers=self.headers(), timeout=3.0)
                adapters = resp.json() if resp.status_code == 200 else []
                self._lora = isinstance(adapters, list) and len(adapters) > 0
            except Exception:
                self._lora = False  # a merged or base model, or not llama.cpp
        return self._lora

    async def _ask(self, frame: Frame, target: str) -> dict:
        lora = await self._has_lora()
        url = self.base_url + "/chat/completions"
        try:
            return await self._post(
                url,
                headers=self.headers(),
                payload=build_payload(self.model, frame, target, lora=lora, grammar=self._grammar),
                base_url=self.base_url,
                timeout=TIMEOUT_S,
            )
        except ProviderError as exc:
            if not (self._grammar and exc.status in (400, 422) and "grammar" in str(exc).lower()):
                raise
            self._grammar = False  # not llama.cpp: free text from now on
            return await self._post(
                url,
                headers=self.headers(),
                payload=build_payload(self.model, frame, target, lora=lora, grammar=False),
                base_url=self.base_url,
                timeout=TIMEOUT_S,
            )

    async def locate(self, target: str, frame: Frame) -> tuple[int, int] | None:
        self.calls += 1
        self.last_confidence = None
        try:
            data = await self._ask(frame, target)
        except Exception:
            return None  # the resolver reports "not found"; a grounder never stops a turn
        usage = data.get("usage") or {}
        self.input_tokens += int(usage.get("prompt_tokens") or 0)
        self.output_tokens += int(usage.get("completion_tokens") or 0)
        choices = data.get("choices") or []
        if not choices:
            return None
        text = (choices[0].get("message") or {}).get("content") or ""
        point = parse_answer(text, strict=self._grammar)
        if point is None:
            return None
        self.last_confidence = digit_confidence(choices[0])
        x = min(frame.width - 1, max(0, round(point[0] * frame.width)))
        y = min(frame.height - 1, max(0, round(point[1] * frame.height)))
        return x, y


def make_grounder(spec: str, config):
    """The grounder for a `grounder = ...` spec: this one for `minicpm:`, else any provider."""
    if spec.partition(":")[0].lower() == VENDOR:
        return MiniCPMGrounder(spec, config)
    from .resolve import ProviderGrounder

    return ProviderGrounder(spec, config)
