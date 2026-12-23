"""Click grounding on a self-hosted MiniCPM-o model (live/minicpm.py)."""

import asyncio
import math
from io import BytesIO

import pytest
from PIL import Image

from freefall.config import Config
from freefall.live import minicpm
from freefall.live.resolve import ProviderGrounder
from freefall.providers.base import ProviderError
from freefall.types import Frame


def frame(w=1280, h=800):
    buf = BytesIO()
    Image.new("RGB", (w, h), (200, 200, 200)).save(buf, "JPEG")
    return Frame(jpeg=buf.getvalue(), width=w, height=h, t=0.0)


def reply(text, logprob=-0.01):
    tokens = [{"token": ch, "logprob": logprob} for ch in text]
    return {
        "choices": [{"message": {"content": text}, "logprobs": {"content": tokens}}],
        "usage": {"prompt_tokens": 700, "completion_tokens": 4},
    }


class Server:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def __call__(self, url, *, headers, payload, base_url="", timeout=None):
        self.calls.append({"url": url, "headers": headers, "payload": payload, "base_url": base_url})
        out = self.replies.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def grounder(server, spec="minicpm:minicpm-o-4.5", lora=False, cfg=None):
    g = minicpm.MiniCPMGrounder(spec, cfg or Config(), post=server)
    g._lora = lora  # skip the /lora-adapters probe
    return g


def test_the_request_is_the_one_the_click_models_were_trained_on():
    server = Server(reply("500 250"))
    g = grounder(server)
    assert asyncio.run(g.locate("Send button.", frame())) == (641, 200)
    call = server.calls[0]
    assert call["url"] == "http://127.0.0.1:8081/v1/chat/completions"
    body = call["payload"]
    image, text = body["messages"][0]["content"]
    assert image["type"] == "image_url" and image["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert text == {"type": "text", "text": "Click point for: Send button"}
    assert body["grammar"] == minicpm.GRAMMAR and body["temperature"] == 0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["model"] == "minicpm-o-4.5" and "lora" not in body
    assert "authorization" not in call["headers"]
    assert (g.calls, g.input_tokens, g.output_tokens) == (1, 700, 4)
    assert g.last_confidence == pytest.approx(math.exp(-0.01))


def test_none_and_malformed_answers_are_not_found():
    for text in ("none", "", "click 12 40", "5000 200"):
        assert asyncio.run(grounder(Server(reply(text))).locate("x", frame())) is None


def test_points_stay_inside_the_frame_and_use_cell_centres():
    assert asyncio.run(grounder(Server(reply("999 999"))).locate("x", frame(1280, 800))) == (1279, 799)
    assert asyncio.run(grounder(Server(reply("000 000"))).locate("x", frame(1000, 1000))) == (0, 0)
    assert asyncio.run(grounder(Server(reply("123 456"))).locate("x", frame(1000, 1000))) == (124, 456)


def test_a_wide_frame_is_sent_at_1280_and_the_point_maps_back():
    server = Server(reply("500 500"))
    assert asyncio.run(grounder(server).locate("x", frame(2560, 1600))) == (1281, 801)
    import base64

    url = server.calls[0]["payload"]["messages"][0]["content"][0]["image_url"]["url"]
    with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as im:
        assert im.size == (1280, 800)


def test_a_loaded_adapter_is_switched_on_for_click_requests_only():
    server = Server(reply("100 100"))
    asyncio.run(grounder(server, lora=True).locate("x", frame()))
    assert server.calls[0]["payload"]["lora"] == [{"id": 0, "scale": 1.0}]


def test_a_server_without_grammars_is_asked_again_in_free_text():
    refused = ProviderError("HTTP 400 from 127.0.0.1: unknown field grammar", status=400)
    server = Server(refused, reply("The point is 250, 750."), reply("click 100 200"))
    g = grounder(server)
    assert asyncio.run(g.locate("x", frame(1000, 1000))) == (250, 750)
    assert "grammar" in server.calls[0]["payload"] and "grammar" not in server.calls[1]["payload"]
    assert asyncio.run(g.locate("y", frame(1000, 1000))) == (100, 200)
    assert "grammar" not in server.calls[2]["payload"]  # remembered


def test_a_failed_request_is_not_found_instead_of_an_error():
    assert asyncio.run(grounder(Server(ProviderError("HTTP 500", status=500))).locate("x", frame())) is None
    assert asyncio.run(grounder(Server(TimeoutError())).locate("x", frame())) is None


def test_the_url_comes_from_config_and_cleartext_off_loopback_is_refused(monkeypatch):
    monkeypatch.delenv("FREEFALL_ALLOW_CLEARTEXT_BASE_URL", raising=False)
    cfg = Config()
    cfg.base_urls["minicpm"] = "http://127.0.0.1:18080/v1"
    assert grounder(Server(), cfg=cfg).base_url == "http://127.0.0.1:18080/v1"
    cfg.base_urls["minicpm"] = "http://192.168.1.20:8081/v1"
    with pytest.raises(ValueError):
        minicpm.MiniCPMGrounder("minicpm:m", cfg)
    with pytest.raises(ValueError):
        minicpm.MiniCPMGrounder("minicpm:http://192.168.1.20:8081/v1", Config())
    echo_form = minicpm.MiniCPMGrounder("minicpm:http://127.0.0.1:8081/v1", Config())
    assert (echo_form.model, echo_form.base_url, echo_form.name) == ("", "http://127.0.0.1:8081/v1", "minicpm")


def test_a_key_is_sent_only_when_set(monkeypatch):
    monkeypatch.setenv("MINICPM_API_KEY", "k-123")
    server = Server(reply("100 100"))
    asyncio.run(grounder(server).locate("x", frame()))
    assert server.calls[0]["headers"]["authorization"] == "Bearer k-123"


def test_confidence_is_the_weakest_digit_and_none_without_logprobs():
    choice = reply("123 456")["choices"][0]
    choice["logprobs"]["content"][2]["logprob"] = -2.0
    assert minicpm.digit_confidence(choice) == pytest.approx(math.exp(-2.0))
    assert minicpm.digit_confidence({"message": {"content": "123 456"}}) is None
    assert minicpm.digit_confidence(reply("none")["choices"][0]) is None


def test_make_grounder_picks_by_vendor(monkeypatch):
    assert isinstance(minicpm.make_grounder("minicpm:minicpm-o-4.5", Config()), minicpm.MiniCPMGrounder)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert isinstance(minicpm.make_grounder("gemini-computer-use:gemini-3.5-flash-lite", Config()), ProviderGrounder)


class _Grounder:
    name = "minicpm:test"

    def __init__(self, point, delay=0.05, race=True):
        self.point, self.delay, self.race, self.calls = point, delay, race, 0

    async def locate(self, target, f):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return self.point


def _resolver(grounder, elements):
    from freefall.live.resolve import Resolver

    async def ax_query():
        return elements

    return Resolver(ax_query, grounder, lambda: frame())


def test_a_free_grounder_is_asked_alongside_accessibility_not_after_its_wait():
    import time

    async def run(grounder):
        t0 = time.perf_counter()
        found = await _resolver(grounder, [dict(role="AXButton", label="Back", x=5, y=5, w=40, h=20)]).find(
            "Send button"
        )
        return found, time.perf_counter() - t0

    found, took = asyncio.run(run(_Grounder((300, 200))))
    assert (found.x, found.y) == (300, 200) and found.via.startswith("grounder:")
    assert took < 0.6, took  # was: the full 1.5 s accessibility wait, then the grounder

    # A grounder that is not free (a hosted one) keeps the old order.
    paid = _Grounder((300, 200), race=False)
    found, took = asyncio.run(run(paid))
    assert (found.x, found.y) == (300, 200) and took >= 1.5 and paid.calls == 1


def test_accessibility_still_wins_when_it_matches_and_a_miss_is_still_a_miss():
    async def run(grounder, elements, target):
        return await _resolver(grounder, elements).find(target, wait_s=0.4)

    slow = _Grounder((300, 200), delay=5)
    found = asyncio.run(run(slow, [dict(role="AXButton", label="Send", x=40, y=60, w=20, h=10)], "Send button"))
    assert found.via == "ax" and slow.calls <= 1  # dropped, whether or not it had started
    nothing = _Grounder(None)
    assert asyncio.run(run(nothing, [dict(role="AXButton", label="Back", x=5, y=5, w=40, h=20)], "Send")) is None
    assert nothing.calls == 1  # not asked a second time
