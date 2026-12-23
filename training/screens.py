"""The labelled screens Live has collected (live_collect = true): make a
training set for the click model, and measure the click model you have.

    python training/screens.py stats
    python training/screens.py export            # -> training/data/clicks/{train,val}.jsonl + images
    python training/screens.py eval --limit 300  # how often does the click model hit the control?

A sample is a screenshot and the name, kind and rectangle of each control
on it, as macOS accessibility reported them (live/collect.py). One example
is made per control whose name is the only one like it on that screen (two
"Close" buttons cannot be told apart by name, so neither is used):

    {"image": "...jpg", "width": 1280, "height": 800, "app": "Safari",
     "instruction": "Reload this page", "role": "AXButton",
     "bbox": [x, y, w, h], "point": [cx, cy], "point_norm": [0.42, 0.07]}

That is the shape GUI-grounding trainers take (an instruction, an image, a
box or a point); `point_norm` is what Freefall's click model answers with.

`eval` asks the click model configured in Freefall (`grounder = ...`) for
each validation example and counts a hit when its point lands inside the
control's rectangle: the share is the number to beat with any fine-tuned
model. Screens are split by screen, never by control, so no screenshot is
on both sides.

What the labels are, and are not: accessibility is right about names and
rectangles nearly always, but apps do report controls that are covered by
another window or scrolled out of view inside the frame. Expect a few
percent of labels that no click could reach.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import prepare  # noqa: E402

OUT = HERE / "data" / "clicks"
VAL_SHARE = 0.15
WORDS = {
    "AXButton": "button", "AXLink": "link", "AXTextField": "field", "AXTextArea": "text area", "AXSearchField": "search field",
    "AXComboBox": "field", "AXCheckBox": "checkbox", "AXRadioButton": "option", "AXPopUpButton": "menu button",
    "AXMenuButton": "menu button", "AXMenuItem": "menu item", "AXMenuBarItem": "menu", "AXTab": "tab", "AXTabButton": "tab",
    "AXSlider": "slider", "AXToolbarButton": "button",
}  # fmt: skip


def folder() -> Path:
    return prepare.learned_dir() / "screens"


def samples(root: Path | None = None) -> list[dict]:
    root = root or folder()
    out = []
    for meta in sorted(root.glob("*.json")):
        try:
            row = json.loads(meta.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if (
            isinstance(row, dict)
            and (root / str(row.get("image", ""))).exists()
            and isinstance(row.get("controls"), list)
        ):
            row["path"] = str(root / row["image"])
            out.append(row)
    return out


def examples(sample: dict) -> list[dict]:
    """One example per control whose name is unique on its screen."""
    names = Counter(c["name"].lower() for c in sample["controls"])
    w, h = int(sample["width"]), int(sample["height"])
    out = []
    for c in sample["controls"]:
        if names[c["name"].lower()] != 1 or len(c["name"]) < 2:
            continue
        x, y, bw, bh = c["box"]
        cx, cy = x + bw / 2, y + bh / 2
        row = {"image": sample["image"], "width": w, "height": h, "app": sample.get("app", ""), "role": c["role"]}
        row.update(bbox=[x, y, bw, bh], point=[round(cx), round(cy)], point_norm=[round(cx / w, 4), round(cy / h, 4)])
        # Two ways of asking for the same control, chosen by its name so the set is the same every time.
        kind = WORDS.get(c["role"], "")
        plain = int(hashlib.sha256(c["name"].encode()).hexdigest()[:2], 16) % 2 == 0 or not kind
        row["instruction"] = c["name"] if plain or kind in c["name"].lower() else f"{c['name']} {kind}"
        out.append(row)
    return out


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    train, val = [], []
    for s in rows:
        held = int(hashlib.sha256(s["image"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < VAL_SHARE
        (val if held else train).append(s)
    return train, val


def export(root: Path | None = None, out: Path | None = None) -> dict:
    out = out or OUT
    got = samples(root)
    train, val = split(got)
    (out / "images").mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, part in (("train", train), ("val", val)):
        n = 0
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for s in part:
                shutil.copyfile(s["path"], out / "images" / s["image"])
                for ex in examples(s):
                    ex["image"] = "images/" + ex["image"]
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    n += 1
        counts[name] = n
    return {"screens": len(got), "train_screens": len(train), "val_screens": len(val), **counts}


def hit(point, bbox) -> bool:
    x, y, w, h = bbox
    return point is not None and x <= point[0] <= x + w and y <= point[1] <= y + h


async def evaluate(rows: list[dict], grounder, root: Path) -> dict:
    """Ask the click model for each example; a hit is a point inside the control."""
    from freefall.types import Frame

    by_role: dict[str, list[int]] = {}
    hits = answered = 0
    for i, ex in enumerate(rows, 1):
        frame = Frame(jpeg=(root / ex["image"]).read_bytes(), width=ex["width"], height=ex["height"], t=0.0)
        point = await grounder.locate(ex["instruction"], frame)
        ok = hit(point, ex["bbox"])
        hits += ok
        answered += point is not None
        got = by_role.setdefault(ex["role"], [0, 0])
        got[0] += ok
        got[1] += 1
        if i == 1 or i % 25 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}: {hits} hits so far", file=sys.stderr, flush=True)
    n = len(rows)
    return {
        "examples": n,
        "hit_rate": round(hits / n, 4) if n else 0.0,
        "answered": round(answered / n, 4) if n else 0.0,
        "by_kind": {k: f"{a}/{b}" for k, (a, b) in sorted(by_role.items(), key=lambda kv: -kv[1][1])},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("what", choices=["stats", "export", "eval"])
    p.add_argument("--limit", type=int, default=300)
    a = p.parse_args()
    got = samples()
    if not got:
        raise SystemExit(
            f"no screens in {folder()} yet: set live_collect = true in the config and use Live for a while"
        )
    if a.what == "stats":
        n = sum(len(examples(s)) for s in got)
        apps = Counter(s.get("app", "") for s in got).most_common(12)
        size = sum(Path(s["path"]).stat().st_size for s in got) / 1e6
        print(
            json.dumps({"screens": len(got), "examples": n, "megabytes": round(size, 1), "apps": dict(apps)}, indent=1)
        )
    elif a.what == "export":
        print(json.dumps(export()))
    else:
        from freefall.config import load_config
        from freefall.live.minicpm import make_grounder

        cfg = load_config()
        if not cfg.grounder:
            raise SystemExit("no click model is configured (grounder = ... in the config)")
        export()
        rows = [json.loads(l) for l in (OUT / "val.jsonl").read_text("utf-8").splitlines()][: a.limit]
        if not rows:
            raise SystemExit("no validation examples yet: collect more screens")
        print(json.dumps(asyncio.run(evaluate(rows, make_grounder(cfg.grounder, cfg), OUT))))


if __name__ == "__main__":
    main()
