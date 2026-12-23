"""Labelled screens for the click model (live/collect.py, training/screens.py)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from test_live_session_fixes import AX, CHROME, H, W, live, run

from freefall.live import collect, learn
from freefall.types import Frame

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import screens  # noqa: E402

SCREEN = [
    dict(role="AXButton", title="Reload this page", x=90, y=60, w=24, h=24),
    dict(role="AXTextField", placeholder="Search", value="my private query", x=300, y=58, w=400, h=22),
    dict(role="AXButton", label="Close", x=10, y=10, w=14, h=14),
    dict(role="AXButton", label="Close", x=900, y=10, w=14, h=14),  # two of a name: no label for either
    dict(role="AXLink", title="Sign in", x=1100, y=60, w=60, h=20),
    dict(role="AXLink", title="Off screen", x=-200, y=300, w=220, h=20),
    dict(role="AXGroup", title="A container", x=0, y=0, w=600, h=400),
    dict(role="AXButton", x=50, y=50, w=20, h=20),  # no name: nothing to ask for it by
]


def frame(seq=1):
    return Frame(jpeg=b"\xff\xd8jpeg", width=1280, height=800, t=1.0, seq=seq)


def test_a_screen_is_saved_with_its_named_controls_and_never_what_is_in_them(tmp_path):
    c = collect.Collector(tmp_path)
    image = c.sample("Safari", frame(), SCREEN, [1280, 800], now=1_800_000_000)
    meta = json.loads(image.with_suffix(".json").read_text())
    assert image.read_bytes() == b"\xff\xd8jpeg" and oct(image.stat().st_mode & 0o777) == "0o600"
    assert [k["name"] for k in meta["controls"]] == ["Reload this page", "Search", "Close", "Close", "Sign in"]
    assert "private" not in image.with_suffix(".json").read_text()
    assert c.sample("Safari", frame(2), SCREEN, [1280, 800]) is None and c.skipped == {"the same screen as before": 1}


def test_screens_that_must_not_be_kept_are_not(tmp_path):
    c = collect.Collector(tmp_path, skip=["Messages"])
    login = [*SCREEN, dict(role="AXSecureTextField", title="Password", x=300, y=300, w=200, h=22)]
    named = [*SCREEN, dict(role="AXTextField", placeholder="Enter your password", x=300, y=300, w=200, h=22)]
    assert c.sample("Safari", frame(), login, [1280, 800]) is None
    assert c.sample("Safari", frame(), named, [1280, 800]) is None
    assert c.sample("Messages", frame(), SCREEN, [1280, 800]) is None
    assert c.sample("1Password", frame(), SCREEN, [1280, 800]) is None
    assert c.sample("Safari", frame(), SCREEN, [1440, 900]) is None  # the controls are for another frame size
    assert c.sample("Safari", frame(), SCREEN[:2], [1280, 800]) is None
    assert c.sample("Safari", None, SCREEN, [1280, 800]) is None
    assert not list(tmp_path.glob("*.jpg")) and sum(c.skipped.values()) == 7


def test_the_oldest_screens_go_when_the_folder_is_full(tmp_path):
    c = collect.Collector(tmp_path, max_bytes=20)
    for i in range(30):
        moved = [dict(e, x=e["x"] + 20 * i) if e.get("title") == "Reload this page" else e for e in SCREEN]
        c.sample("Safari", frame(i), moved, [1280, 800], now=1_800_000_000 + i)
    left = list(tmp_path.glob("*.jpg"))
    assert 0 < len(left) < 30 and all(p.with_suffix(".json").exists() for p in left)


def test_examples_are_one_per_uniquely_named_control_and_screens_never_straddle_the_split(tmp_path):
    c = collect.Collector(tmp_path / "screens")
    for i in range(40):
        moved = [dict(e, y=e["y"] + 16 * i) if e.get("title") == "Sign in" else e for e in SCREEN]
        c.sample("Safari", frame(i), moved, [1280, 800], now=1_800_000_000 + i)
    got = screens.samples(tmp_path / "screens")
    assert len(got) == 40
    ex = screens.examples(got[0])
    assert sorted(e["instruction"].split(" ")[0] for e in ex) == ["Reload", "Search", "Sign"]  # not the two "Close"
    reload = next(e for e in ex if e["instruction"].startswith("Reload"))
    assert (
        reload["bbox"] == [90, 60, 24, 24] and reload["point"] == [102, 72] and reload["point_norm"] == [0.0797, 0.09]
    )
    out = screens.export(tmp_path / "screens", tmp_path / "clicks")
    assert out["screens"] == 40 and out["train"] + out["val"] == 120 and out["val_screens"] >= 1
    read = lambda n: {json.loads(l)["image"] for l in (tmp_path / "clicks" / f"{n}.jsonl").read_text().splitlines()}  # noqa: E731
    assert not read("train") & read("val") and all((tmp_path / "clicks" / i).exists() for i in read("val"))


def test_the_click_model_is_scored_by_whether_its_point_lands_in_the_control(tmp_path):
    class Grounder:
        async def locate(self, target, frame):
            return {"Reload this page": (100, 70), "Search": (10, 10)}.get(
                target.removesuffix(" button").removesuffix(" field")
            )

    c = collect.Collector(tmp_path / "screens")
    c.sample("Safari", frame(), SCREEN, [1280, 800])
    screens.export(tmp_path / "screens", tmp_path / "clicks")
    rows = []
    for part in ("train", "val"):
        rows += [json.loads(l) for l in (tmp_path / "clicks" / f"{part}.jsonl").read_text().splitlines()]
    out = asyncio.run(screens.evaluate(rows, Grounder(), tmp_path / "clicks"))
    assert out["examples"] == 3 and out["hit_rate"] == round(1 / 3, 4) and out["answered"] == round(2 / 3, 4)


def test_live_saves_screens_only_when_asked_to_and_not_while_acting(monkeypatch):
    async def go(on):
        s, heard, model = await live(monkeypatch, live_collect=on, live_collect_every_s=3600.0)
        named = [dict(e) for e in SCREEN]

        async def ax_query(menus=False):
            s.ax_windows, s.ax_frame = [list(CHROME)], [W, H]
            return named

        s.ax_query = ax_query
        try:
            agent = s.live
            if not on:
                return agent.collector, None, learn.root(s.cfg.data_dir)
            s.acting = True
            busy = await agent.collect_once()
            s.acting = False
            saved = await agent.collect_once()
            return busy, saved, learn.root(s.cfg.data_dir)
        finally:
            await s.live_stop()

    collector, _, folder = run(go(False))
    assert collector is None and not (folder / "screens").exists()
    busy, saved, folder = run(go(True))
    assert busy is None and saved is not None and saved.parent == folder / "screens"
    assert AX is not None
