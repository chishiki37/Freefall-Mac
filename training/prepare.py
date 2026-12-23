"""The fixed half of the tuning loop: the data and the score. Do not edit
while experiments run (training/program.md): every experiment is compared on
exactly this.

    python training/prepare.py data        # build train.jsonl / val.jsonl from what Live logged
    python training/prepare.py apply       # hand the best settings found to Freefall

`evaluate(settings)` is what an experiment calls (training/experiment.py). It
sends each validation request to your server the way Live does (Freefall's
own prompt and tools, a screen-sized picture, the app in front) and scores
the reply:

- accuracy:  requests answered with exactly the right lines (or, for noise,
             with no action), out of all requests;
- precision: of the requests the model acted on, those it acted on rightly
             (a wrong action costs more than asking: this is the number that
             says how far to trust it);
- latency:   median and 90th-percentile seconds per reply;
- score:     0.45 accuracy + 0.35 precision + 0.20 speed, where speed is
             TARGET_S / median, at most 1; halved if more than 5 % of the
             lines it wrote are not lines Freefall can run.

One number, higher is better, so that a loop can keep or discard a change.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from freefall.commands import Command, parse_line  # noqa: E402
from freefall.live import local_omni  # noqa: E402
from freefall.live.agent import live_prompt, live_tools  # noqa: E402

DATA = HERE / "data"
SEED = HERE / "seed.jsonl"
CATALOG = HERE / "catalog.jsonl"  # make_catalog.py: thousands of generated requests across common apps
RESULTS = HERE / "results.tsv"
BEST = HERE / "best.json"
TARGET_S = 2.0  # a reply this fast gets full marks for speed
W_ACCURACY, W_PRECISION, W_SPEED = 0.45, 0.35, 0.20
VAL_SHARE = 0.25
MIN_VAL = 20
VAL_MAX = 150  # one experiment is one pass over these: about ten minutes at four seconds a reply
TIMEOUT_S = 60.0
# What a tuned setup may change in Freefall itself (prepare.py apply -> learned/tuned.json).
APPLIED = ("prompt_extra", "temperature", "max_tokens")


def learned_dir() -> Path:
    return Path(os.environ.get("FREEFALL_DATA_DIR") or Path.home() / ".freefall").expanduser() / "learned"


# ------------------------------------------------------------------ data
def _norm_line(line: str) -> str:
    """One act line in a form two spellings of the same action share."""
    s = " ".join(str(line).split())
    m = re.match(r'^open\s+"(https?://[^"]+)"$', s, re.I)
    if m:
        link = unquote(m.group(1).replace("+", " ")).lower().rstrip("/")
        if "?" in link or "/search/" in link:
            # A search: "the weather in Lisbon" and "weather in Lisbon" find the same thing.
            head, sep, query = link.rpartition("=") if "=" in link else link.rpartition("/")
            link = head + sep + " ".join(w for w in query.split() if w not in ("the", "a", "an"))
        return f'open "{link}"'
    m = re.match(r'^type\s+"(.*)"$', s, re.I)
    if m:
        # What is typed is right with or without a capital and a full stop.
        return 'type "' + m.group(1).lower().rstrip(".!? ") + '"'
    m = re.match(r"^press\s+(\S+)$", s, re.I)
    if m:
        keys = m.group(1).lower().replace("command", "cmd").replace("ctrl", "control").replace("return", "enter")
        keys = keys.replace("plus", "=")  # the same key
        *mods, key = keys.split("+")
        return "press " + "+".join([*sorted(mods), key])
    if re.match(r"^wait\s+\d+$", s, re.I):
        return ""  # a pause is not what makes an answer right or wrong
    return s.lower()


def norm(lines) -> tuple[str, ...]:
    return tuple(n for n in (_norm_line(l) for l in lines or []) if n)


def _rows(path: Path):
    if not path.exists():
        return
    for raw in path.read_text("utf-8").splitlines():
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("request"), str):
            yield row


def examples() -> list[dict]:
    """Every usable example: the seed set, and each request Live finished
    well (its last action ran, the user did not say it was wrong)."""
    out: dict[tuple, dict] = {}
    for row in _rows(SEED):
        ex = {
            "request": row["request"],
            "app": row.get("app", ""),
            "context": row.get("context") or (f"front app: {row['app']}" if row.get("app") else ""),
            "lines": list(row.get("lines") or []),
            "source": "seed",
        }
        out[(ex["request"].lower(), ex["app"].lower())] = ex
    for row in _rows(CATALOG):
        ex = {
            "request": row["request"],
            "app": row.get("app", ""),
            "context": f"front app: {row['app']}" if row.get("app") else "",
            "lines": list(row.get("lines") or []),
            "source": "catalog",
            "group": row.get("group", ""),
            "category": row.get("category", ""),
        }
        out.setdefault((ex["request"].lower(), ex["app"].lower()), ex)  # a hand-written one wins
    for name in ("examples.1.jsonl", "examples.jsonl"):
        for row in _rows(learned_dir() / name):
            tries = [a for a in row.get("attempts") or [] if isinstance(a, dict)]
            if row.get("ended") != "done" or not tries or not tries[-1].get("ok"):
                continue
            lines = [l for a in tries if a.get("ok") for l in a.get("lines") or []]
            ex = {
                "request": row["request"],
                "app": row.get("app", ""),
                "context": row.get("context", ""),
                "lines": lines,
                "source": "live",
            }
            out[(ex["request"].lower(), ex["app"].lower())] = ex  # a later run of the same request wins
    return list(out.values())


def _hash(text: str) -> float:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Train and validation, decided by a hash: an example never moves
    between them as more are logged. A generated example goes by its action
    (`group`), so no wording of an action in validation has another wording
    in training. Validation keeps everything you really said and the
    hand-written set, and fills up to VAL_MAX with generated ones, one
    wording per action first, so the score covers many actions and not one
    action many times."""
    train, val, spare = [], [], []
    for ex in rows:
        held = _hash(ex.get("group") or ex["request"].lower()) < VAL_SHARE
        if not held:
            train.append(ex)
        elif ex["source"] == "catalog":
            spare.append(ex)
        else:
            val.append(ex)
    spare.sort(key=lambda ex: _hash(ex["request"].lower() + "|" + ex["app"]))
    seen: set[str] = set()
    firsts = [ex for ex in spare if not (ex["group"] in seen or seen.add(ex["group"]))]
    # A tenth of the set is things that are no request: acting on them is
    # what precision is there to catch.
    quiet = [ex for ex in firsts if not ex["lines"]][: VAL_MAX // 10]
    rest = [ex for ex in firsts if ex["lines"]]
    val += quiet
    val += rest[: max(0, VAL_MAX - len(val))]
    return train, val


def messages(ex: dict, settings: dict | None = None, *, picture: bool = True) -> list[dict]:
    """The request as Live sends it: Freefall's prompt, then the words, the
    app in front and a screen-sized picture."""
    settings = settings or {}
    system = live_prompt("macos", delegate=False).replace(local_omni.FEW_WORDS, "Never read out coordinates.")
    system += local_omni.ACT_NOW.replace("MOD", "cmd")
    if extra := str(settings.get("prompt_extra") or "").strip():
        system += "\n\n" + extra
    text = ex["request"] + (f"\n{local_omni.NOTE} {ex['context']}" if ex.get("context") else "")
    content: list[dict] = [{"type": "text", "text": text}]
    if picture and settings.get("picture", True):
        content.append({"type": "image_url", "image_url": {"url": _blank(int(settings.get("picture_width", 1280)))}})
    shots = []
    for shot in settings.get("examples") or []:  # few-shot turns an experiment adds
        shots.append({"role": "user", "content": str(shot["request"])})
        shots.append({"role": "assistant", "content": None, "tool_calls": [_call(shot["lines"])]})
        shots.append({"role": "tool", "tool_call_id": "shot", "content": '{"ok": true}'})
    return [{"role": "system", "content": system}, *shots, {"role": "user", "content": content}]


def _call(lines: list[str]) -> dict:
    args = json.dumps({"lines": lines, "done": True})
    return {"id": "shot", "type": "function", "function": {"name": "act", "arguments": args}}


_BLANKS: dict[int, str] = {}


def _blank(width: int) -> str:
    """A plain picture the size of a screen: the evaluation has no real
    screenshots, but a reply's time depends on there being one."""
    if width not in _BLANKS:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (width, width * 10 // 16), (236, 236, 236)).save(buf, "JPEG", quality=60)
        _BLANKS[width] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return _BLANKS[width]


def tools() -> list[dict]:
    out = []
    for t in live_tools(delegate=False):
        params = json.loads(json.dumps(t.parameters))
        if t.name == "act":
            params.setdefault("properties", {})["done"] = local_omni.DONE_PARAM
        out.append(
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": params}}
        )
    return out


def build() -> dict:
    rows = examples()
    train, val = split(rows)
    DATA.mkdir(exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        with (DATA / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for ex in part:
                msgs = messages(ex, picture=False)
                if ex["lines"]:
                    msgs.append({"role": "assistant", "content": None, "tool_calls": [_call(ex["lines"])]})
                else:
                    msgs.append({"role": "assistant", "content": "I did not catch a request in that."})
                f.write(json.dumps({"messages": msgs, "tools": tools(), **ex}, ensure_ascii=False) + "\n")
    # The scores in results.tsv are for one validation set: when it changes,
    # they are put aside, and the next experiment starts a new list.
    stamp = hashlib.sha256("\n".join(sorted(ex["request"] + "|" + ex["app"] for ex in val)).encode()).hexdigest()[:16]
    mark = DATA / "val.id"
    moved = False
    if mark.exists() and mark.read_text().strip() != stamp:
        for old in (RESULTS, BEST):
            if old.exists():
                old.replace(old.with_name(f"{old.stem}.before-{time.strftime('%Y%m%d-%H%M%S')}{old.suffix}"))
                moved = True
    elif not mark.exists() and RESULTS.exists():
        for old in (RESULTS, BEST):
            if old.exists():
                old.replace(old.with_name(f"{old.stem}.before-{time.strftime('%Y%m%d-%H%M%S')}{old.suffix}"))
                moved = True
    mark.write_text(stamp)
    return {
        "train": len(train),
        "val": len(val),
        "from_live": sum(1 for r in rows if r["source"] == "live"),
        "from_seed": sum(1 for r in rows if r["source"] == "seed"),
        "from_catalog": sum(1 for r in rows if r["source"] == "catalog"),
        "old_results_put_aside": moved,
    }


def val_set() -> list[dict]:
    path = DATA / "val.jsonl"
    if not path.exists():
        build()
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------------ the score
def predicted(reply: dict) -> list[str]:
    """The act lines of one chat completion (a tool call, or lines as text)."""
    msg = ((reply.get("choices") or [{}])[0]).get("message") or {}
    lines: list[str] = []
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") or {}
        if fn.get("name") != "act":
            continue
        lines += list(local_omni._lines_of(fn.get("arguments") or "{}"))
    if not lines and isinstance(msg.get("content"), str):
        text = msg["content"]
        for m in local_omni._TOOL_RE.finditer(text):
            try:
                obj = json.loads(m.group(1))
            except ValueError:
                continue
            if obj.get("name") == "act":
                lines += list(local_omni._lines_of(obj.get("arguments") or {}))
        lines = lines or local_omni._plain_lines(text)
    return lines


_SERVED: dict[str, str] = {}


def served(base: str, model: str) -> str:
    """`model`, or for "auto" the first model the server at `base` lists."""
    if model != local_omni.AUTO:
        return model
    if base not in _SERVED:
        with urllib.request.urlopen(base.rstrip("/") + "/models", timeout=15) as r:  # noqa: S310 (your own server)
            _SERVED[base] = str(json.loads(r.read())["data"][0]["id"])
    return _SERVED[base]


def ask(ex: dict, settings: dict) -> tuple[list[str], float]:
    base = str(settings.get("base_url") or os.environ.get("LOCAL_OMNI_BASE_URL") or "http://127.0.0.1:18080/v1")
    payload = {
        "model": served(base, str(settings["model"])),
        "messages": messages(ex, settings),
        "tools": tools(),
        "temperature": float(settings.get("temperature", 0.2)),
        "max_tokens": int(settings.get("max_tokens", 1024)),
        "stream": False,
    }
    if not settings.get("think", True):
        # As Live asks its own model: answer without thinking first.
        payload["chat_template_kwargs"] = dict(local_omni.THINK_OFF)
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:  # noqa: S310 (your own server)
        reply = json.loads(r.read())
    return predicted(reply), time.monotonic() - t0


def _runnable(line: str) -> bool:
    """A line in the grammar Live's act takes (a target by name, or a line Freefall's parser accepts)."""
    line = " ".join(str(line).split())
    if local_omni._PLAIN_LINE.match(line):
        return True
    return isinstance(parse_line(line), Command)


def score(rows: list[tuple[dict, list[str], float]]) -> dict:
    """The numbers for (example, lines the model wrote, seconds) triples."""
    n = len(rows)
    if not n:
        return {"score": 0.0, "n": 0}
    right = acted = acted_right = written = invalid = 0
    for ex, lines, _ in rows:
        want, got = norm(ex["lines"]), norm(lines)
        ok = want == got
        right += ok
        if got:
            acted += 1
            acted_right += ok
        for line in lines:
            written += 1
            invalid += not _runnable(line)
    times = sorted(t for _, _, t in rows)
    median = statistics.median(times)
    accuracy = right / n
    precision = acted_right / acted if acted else 0.0
    speed = min(1.0, TARGET_S / median) if median > 0 else 1.0
    total = W_ACCURACY * accuracy + W_PRECISION * precision + W_SPEED * speed
    bad = invalid / written if written else 0.0
    if bad > 0.05:
        total *= 0.5
    return {
        "score": round(total, 4),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "median_s": round(median, 3),
        "p90_s": round(times[min(n - 1, int(n * 0.9))], 3),
        "invalid_lines": round(bad, 4),
        "n": n,
    }


def _detail(rows: list[tuple[dict, list[str], float]]) -> None:
    """Where the score comes from: accuracy by kind of request (to stderr),
    and every request with what was wanted and what the model wrote
    (data/last_run.jsonl), so a miss can be read."""
    kinds: dict[str, list[int]] = {}
    DATA.mkdir(exist_ok=True)
    with (DATA / "last_run.jsonl").open("w", encoding="utf-8") as f:
        for ex, lines, seconds in rows:
            ok = norm(ex["lines"]) == norm(lines)
            kind = ex.get("category") or ex.get("source") or "other"
            got = kinds.setdefault(kind, [0, 0])
            got[0] += ok
            got[1] += 1
            row = {"ok": ok, "kind": kind, "app": ex.get("app", ""), "request": ex["request"]}
            f.write(
                json.dumps(
                    {**row, "wanted": ex["lines"], "got": lines, "seconds": round(seconds, 2)}, ensure_ascii=False
                )
                + "\n"
            )
    for kind, (right, n) in sorted(kinds.items(), key=lambda kv: -kv[1][1]):
        print(f"  {kind:12} {right:3}/{n:<3} right", file=sys.stderr)
    print(
        f"  every request with what was wanted and what came back: {DATA / 'last_run.jsonl'}",
        file=sys.stderr,
        flush=True,
    )


def evaluate(settings: dict, *, note: str = "", limit: int | None = None) -> dict:
    """Run the validation set with `settings`, print and log the numbers,
    and keep them as best.json when the score is the highest so far."""
    val = val_set()[:limit]
    rows, errors = [], 0
    started = time.monotonic()
    for i, ex in enumerate(val, 1):
        try:
            lines, seconds = ask(ex, settings)
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            errors += 1
            lines, seconds = [f"error {type(exc).__name__}"], TIMEOUT_S
            print(f"  request {i}: no answer from the server ({type(exc).__name__}: {str(exc)[:120]})", file=sys.stderr)
            if errors >= 3 and errors == i:
                # Nothing has answered yet: the server or the tunnel is down.
                # Stop now, with nothing logged, instead of waiting a minute per request.
                raise SystemExit(
                    f"the model server at {settings.get('base_url')} is not answering "
                    f"(model {settings.get('model')!r}). Check the tunnel to the Spark, then run this again."
                ) from None
        rows.append((ex, lines, seconds))
        if i == 1 or i % 10 == 0 or i == len(val):
            # Progress goes to stderr: the last line of stdout stays the one result line.
            spent = time.monotonic() - started
            left = spent / i * (len(val) - i)
            print(
                f"  {i}/{len(val)} requests, {spent:.0f} s so far, about {left / 60:.0f} min left",
                file=sys.stderr,
                flush=True,
            )
    out = score(rows)
    out["errors"] = errors
    _detail(rows)
    best = json.loads(BEST.read_text()) if BEST.exists() else {}
    kept = errors == 0 and out["n"] >= 1 and out["score"] > float(best.get("score", -1))
    new = not RESULTS.exists()
    with RESULTS.open("a", encoding="utf-8") as f:
        if new:
            f.write("time\tscore\taccuracy\tprecision\tmedian_s\tp90_s\tinvalid\tn\terrors\tkept\tnote\n")
        f.write(
            "\t".join(
                str(x)
                for x in (
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    out["score"],
                    out.get("accuracy"),
                    out.get("precision"),
                    out.get("median_s"),
                    out.get("p90_s"),
                    out.get("invalid_lines"),
                    out["n"],
                    errors,
                    "yes" if kept else "no",
                    " ".join(note.split())[:200],
                )
            )
            + "\n"
        )
    if kept:
        BEST.write_text(json.dumps({**out, "settings": settings, "note": note}, indent=1, ensure_ascii=False))
    out["kept"] = kept
    print(json.dumps(out))
    return out


def apply() -> Path:
    """Give Freefall the best settings found: only the ones in APPLIED, into
    the data folder, where Live reads them at its next start."""
    best = json.loads(BEST.read_text())
    tuned = {k: best["settings"][k] for k in APPLIED if k in best.get("settings", {})}
    tuned["score"], tuned["from"] = best.get("score"), "training/best.json"
    folder = learned_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "tuned.json"
    path.write_text(json.dumps(tuned, indent=1, ensure_ascii=False))
    os.chmod(path, 0o600)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("what", choices=["data", "apply"])
    a = p.parse_args()
    if a.what == "data":
        got = build()
        print(json.dumps(got))
        if got["val"] < MIN_VAL:
            print(f"note: {got['val']} validation examples; scores move a lot below {MIN_VAL}. Use Live more first.")
        if got["old_results_put_aside"]:
            print(
                "note: the validation set changed, so the earlier results were renamed (results.before-...). Run the baseline again."
            )
    else:
        print(f"wrote {apply()}: restart Freefall to use it")


if __name__ == "__main__":
    main()
