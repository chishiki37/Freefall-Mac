"""training/: the data and the score of the tuning loop, against a stand-in
for the model server (no model is run here)."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from freefall.config import Config
from freefall.live import learn, local_omni

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import prepare  # noqa: E402


@pytest.fixture
def kit(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEFALL_DATA_DIR", str(tmp_path / "home"))
    for name in ("DATA", "RESULTS", "BEST"):
        monkeypatch.setattr(
            prepare, name, tmp_path / {"DATA": "data", "RESULTS": "results.tsv", "BEST": "best.json"}[name]
        )
    monkeypatch.setattr(prepare, "CATALOG", tmp_path / "no-catalog.jsonl")
    return tmp_path


CATALOG = Path(__file__).resolve().parents[1] / "training" / "catalog.jsonl"


def test_the_catalog_is_thousands_of_requests_freefall_can_run_and_matches_its_generator():
    import make_catalog

    rows = [json.loads(l) for l in CATALOG.read_text().splitlines()]
    assert rows == make_catalog.rows()  # the file in the repository is what the generator writes
    assert len(rows) >= 5000 and len({r["group"] for r in rows}) >= 1000 and len({r["app"] for r in rows}) >= 35
    assert all(prepare._runnable(l) for r in rows for l in r["lines"])
    assert len({(r["request"].lower(), r["app"]) for r in rows}) == len(rows)
    quiet = [r for r in rows if not r["lines"]]
    assert len(quiet) >= 90 and {r["category"] for r in quiet} == {"noise", "question"}
    by = {(r["request"].lower().rstrip("."), r["app"]): r["lines"] for r in rows}
    assert by[("new tab", "Safari")] == ["press cmd+t"]
    assert by[("new incognito window", "Google Chrome")] == ["press cmd+shift+n"]
    assert by[("build", "Xcode")] == ["press cmd+b"]


def test_with_the_catalog_no_action_is_in_both_training_and_validation(kit, monkeypatch):
    monkeypatch.setattr(prepare, "CATALOG", CATALOG)
    got = prepare.build()
    assert got["from_catalog"] >= 5000 and got["val"] == prepare.VAL_MAX and got["train"] >= 3000
    train = [json.loads(l) for l in (kit / "data" / "train.jsonl").read_text().splitlines()]
    val = [json.loads(l) for l in (kit / "data" / "val.jsonl").read_text().splitlines()]
    groups = lambda part: {r["group"] for r in part if r.get("group")}  # noqa: E731
    assert not groups(train) & groups(val)
    assert len([r for r in val if r["source"] == "seed"]) >= 5  # the hand-written ones stay in
    assert sum(1 for r in val if not r["lines"]) >= 12  # enough that acting on noise shows
    assert len(groups(val)) == sum(1 for r in val if r.get("group"))  # one wording per action


def test_results_for_an_older_validation_set_are_put_aside(kit, monkeypatch):
    prepare.build()
    (kit / "results.tsv").write_text("time\tscore\n")
    (kit / "best.json").write_text("{}")
    assert prepare.build()["old_results_put_aside"] is False  # the same set: they stay
    monkeypatch.setattr(prepare, "CATALOG", CATALOG)
    assert prepare.build()["old_results_put_aside"] is True
    assert not (kit / "results.tsv").exists() and list(kit.glob("results.before-*.tsv"))


def test_the_catalog_is_checked_against_the_menus_read_from_the_users_own_apps(kit, monkeypatch, capsys):
    import check_catalog

    cat = kit / "catalog.jsonl"
    rows = [
        {"request": "New Tab.", "app": "Safari", "lines": ["press cmd+t"], "category": "app", "group": "a"},
        {
            "request": "show downloads",
            "app": "Safari",
            "lines": ["press cmd+option+l"],
            "category": "app",
            "group": "b",
        },
        {"request": "build", "app": "Xcode", "lines": ["press cmd+b"], "category": "app", "group": "c"},
    ]
    cat.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(prepare, "CATALOG", cat)
    folder = kit / "home" / "learned"
    folder.mkdir(parents=True)
    menus = {
        "Safari": [
            {"path": "File > New Tab", "keys": "cmd+t"},
            {"path": "View > Show Downloads", "keys": "cmd+shift+j"},
        ]
    }
    (folder / "menus.json").write_text(json.dumps(menus))
    monkeypatch.setattr(sys, "argv", ["check_catalog.py", "--fix"])
    check_catalog.main()
    out = capsys.readouterr().out
    assert (
        "1 catalog requests agree" in out
        and "DIFFERS  Safari" in out
        and "not checked (no menus read yet): Xcode" in out
    )
    fixed = [json.loads(l) for l in cat.read_text().splitlines()]
    assert fixed[1]["lines"] == ["press cmd+shift+j"] and fixed[0]["lines"] == ["press cmd+t"]


def test_two_spellings_of_one_action_are_the_same_answer():
    same = prepare.norm
    assert same(['open "https://www.youtube.com/results?search_query=Mr.+Brightside"']) == same(
        ['open "https://www.youtube.com/results?search_query=Mr.%20Brightside"']
    )
    assert same(["press shift+cmd+t"]) == same(["press cmd+shift+t"]) == same(["press command+shift+T"])
    assert same(['open "Safari"', "wait 700", "press cmd+q"]) == same(['open "safari"', "press cmd+q"])
    assert same(["press cmd+w"]) != same(["press cmd+q"])
    # A search finds the same with or without "the"; typed text is right with or without a capital and a full stop.
    assert same(['open "https://www.google.com/search?q=the+weather+in+Lisbon"']) == same(
        ['open "https://www.google.com/search?q=weather%20in%20Lisbon"']
    )
    assert same(['open "https://www.google.com/search?q=weather+in+Lisbon"']) != same(
        ['open "https://www.google.com/search?q=weather+in+Tokyo"']
    )
    assert same(['type "let me check and get back to you"']) == same(['type "Let me check and get back to you."'])
    assert same(['type "yes"']) != same(['type "no"'])
    assert same(['open "https://www.reddit.com"']) != same(['open "https://www.reddit.com/search/?q=cats"'])


def test_only_requests_that_ended_well_become_examples_and_the_split_never_moves(kit):
    folder = kit / "home" / "learned"
    folder.mkdir(parents=True)
    rows = [
        {
            "request": "make the text bigger",
            "app": "Notes",
            "attempts": [{"lines": ["press cmd+plus"], "ok": True}],
            "ended": "done",
        },
        {
            "request": "open the thing",
            "app": "Notes",
            "attempts": [{"lines": ['click @"x"'], "ok": True}],
            "ended": "corrected",
        },
        {"request": "send it", "app": "Mail", "attempts": [{"lines": ["press enter"], "ok": False}], "ended": "failed"},
    ]
    (folder / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = prepare.build()
    assert (
        got["from_live"] == 1
        and got["from_seed"] >= 40
        and got["train"] + got["val"] == got["from_live"] + got["from_seed"]
    )
    first = (kit / "data" / "val.jsonl").read_text()
    prepare.build()
    assert (kit / "data" / "val.jsonl").read_text() == first
    row = json.loads((kit / "data" / "train.jsonl").read_text().splitlines()[0])
    assert row["messages"][0]["role"] == "system" and row["messages"][-1]["role"] == "assistant"
    assert row["tools"][0]["function"]["name"] == "act"


def test_the_score_rewards_right_answers_punishes_wrong_actions_and_slowness():
    a = {"request": "close this tab", "lines": ["press cmd+w"]}
    noise = {"request": "Ha ha ha.", "lines": []}
    perfect = prepare.score([(a, ["press cmd+w"], 1.0), (noise, [], 1.0)])
    assert perfect["accuracy"] == 1.0 and perfect["precision"] == 1.0 and perfect["score"] == 1.0
    slow = prepare.score([(a, ["press cmd+w"], 8.0), (noise, [], 8.0)])
    assert slow["accuracy"] == 1.0 and slow["score"] == pytest.approx(0.8 + 0.2 * 0.25)
    acted_on_noise = prepare.score([(a, ["press cmd+w"], 1.0), (noise, ['open "https://speedtest.net"'], 1.0)])
    assert acted_on_noise["accuracy"] == 0.5 and acted_on_noise["precision"] == 0.5
    asked_instead = prepare.score([(a, [], 1.0), (noise, [], 1.0)])
    assert asked_instead["accuracy"] == 0.5 and asked_instead["precision"] == 0.0
    garbage = prepare.score([(a, ["do the thing please"], 1.0)])
    assert garbage["invalid_lines"] == 1.0 and garbage["score"] == pytest.approx(0.2 * 0.5)


class _Server(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append(body)
        text = body["messages"][-1]["content"][0]["text"].lower()
        lines = ["press cmd+w"] if "close this tab" in text else []
        msg: dict = {"role": "assistant", "content": None if lines else "What do you mean?"}
        if lines:
            args = json.dumps({"lines": lines, "done": True})
            msg["tool_calls"] = [{"id": "c", "type": "function", "function": {"name": "act", "arguments": args}}]
        out = json.dumps({"choices": [{"message": msg}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_an_experiment_is_scored_logged_and_kept_only_when_it_is_the_best(kit, monkeypatch):
    val = [
        {"request": "close this tab", "app": "Safari", "context": "front app: Safari", "lines": ["press cmd+w"]},
        {"request": "Ha ha ha.", "app": "Safari", "context": "", "lines": []},
        {"request": "open a new tab", "app": "Safari", "context": "", "lines": ["press cmd+t"]},
    ]
    monkeypatch.setattr(prepare, "val_set", lambda: val)
    server = HTTPServer(("127.0.0.1", 0), _Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        settings = {"model": "m", "base_url": f"http://127.0.0.1:{server.server_port}/v1", "prompt_extra": "Be brief."}
        first = prepare.evaluate(settings, note="baseline")
        second = prepare.evaluate(settings, note="the same again")
    finally:
        server.shutdown()
    assert first["accuracy"] == pytest.approx(2 / 3, abs=1e-3) and first["precision"] == 1.0 and first["kept"] is True
    assert second["kept"] is False  # not better than the best so far
    sent = _Server.seen[0]
    assert sent["messages"][0]["content"].endswith("Be brief.") and sent["tools"][0]["function"]["name"] == "act"
    assert sent["messages"][-1]["content"][1]["type"] == "image_url"  # a screen-sized picture, as in Live
    assert len((kit / "results.tsv").read_text().splitlines()) == 3
    assert json.loads((kit / "best.json").read_text())["note"] == "baseline"

    path = prepare.apply()
    assert json.loads(path.read_text())["prompt_extra"] == "Be brief."


def test_live_uses_applied_settings_and_only_the_ones_it_knows(monkeypatch, tmp_path):
    from freefall.audio import stt as stt_module

    monkeypatch.setattr(stt_module, "make_stt", lambda spec, cfg: object())
    folder = learn.root(tmp_path)
    folder.mkdir(parents=True)
    (folder / "tuned.json").write_text(
        json.dumps(
            {
                "prompt_extra": "Prefer links.",
                "temperature": 0.1,
                "max_tokens": 9,
                "model": "other",
                "base_url": "http://x",
            }
        )
    )
    cfg = Config(live_provider="local-omni:qwen", stt="parakeet:v3", data_dir=str(tmp_path))
    cfg.local_omni_hears = "stt"
    b = local_omni.create("qwen", cfg)
    assert b.prompt_extra == "Prefer links." and b.temperature == 0.1
    assert b.max_tokens == 1024 and b.model == "qwen"  # out of range, and never the model or the server
    cfg.live_learn = False
    assert local_omni.create("qwen", cfg).prompt_extra == ""


def test_generated_wordings_do_not_put_a_request_to_do_in_front_of_a_name():
    rows = [json.loads(l)["request"].lower() for l in CATALOG.read_text().splitlines()]
    for bad in (
        "could you next",
        "can you next",
        "i want to next",
        "go ahead and new",
        "can you bold",
        "please previous",
    ):
        assert not [r for r in rows if r.startswith(bad)], bad


def test_the_training_script_names_the_text_models_attention_and_nothing_else():
    import re

    import train_lora

    names = [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.layers.11.self_attn.o_proj",
        "thinker.model.layers.3.self_attn.v_proj",
    ]
    others = [
        "model.audio_tower.layers.0.self_attn.q_proj",
        "model.visual.blocks.0.attn.qkv",
        "model.visual.layers.0.self_attn.k_proj",
        "model.language_model.layers.0.mlp.gate",
        "talker.model.layers.0.self_attn.q_proj",
    ]
    assert all(re.fullmatch(train_lora.TARGETS, n) for n in names)
    assert not any(re.fullmatch(train_lora.TARGETS, n) for n in others)
    call = {"id": "c", "type": "function", "function": {"name": "act", "arguments": '{"lines": ["press cmd+t"]}'}}
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": [{"type": "text", "text": "new tab"}]}]
    row = {
        "messages": [*msgs, {"role": "assistant", "content": None, "tool_calls": [call]}],
        "tools": [{"type": "function", "function": {"name": "act"}}],
    }
    tok = train_lora._StandInTokenizer(600)
    prompt, whole = train_lora.render(tok, row)
    assert whole.startswith(prompt) and "<tools>" in prompt and '<tool_call>\n{"name": "act"' in whole[len(prompt) :]
    ex = train_lora.encode(tok, row, 10_000)
    assert ex["labels"][0] == -100 and ex["labels"][-1] != -100 and len(ex["labels"]) == len(ex["input_ids"])
