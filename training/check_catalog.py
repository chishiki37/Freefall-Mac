"""Compare catalog.jsonl with the menus Freefall has read from your own apps.

    python training/check_catalog.py            # list the disagreements
    python training/check_catalog.py --fix      # and write your Mac's keys into catalog.jsonl

The tables in make_catalog.py were written by hand. Your apps are the
authority: with live_learn on, Freefall writes down each app's menu bar
(commands and keys) the first time the app is in front
(~/.freefall/learned/menus.json). For every catalog action whose wording is
a menu command's name in that app, this says whether the keys agree. Apps
Freefall has not seen yet are listed as unchecked: bring each to the front
once with Live on.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import prepare  # noqa: E402
from freefall.live.learn import Menus  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fix", action="store_true", help="replace disagreeing keys in catalog.jsonl with your apps' own")
    a = p.parse_args()
    path = prepare.learned_dir() / "menus.json"
    try:
        read = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        raise SystemExit(
            f"no menus read yet ({path}): use Live with live_learn on, with each app in front once"
        ) from None
    menus = Menus()
    for app, cmds in read.items():
        menus.learn(app, cmds)
    rows = [json.loads(l) for l in prepare.CATALOG.read_text("utf-8").splitlines() if l.strip()]
    wrong: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    agree = 0
    unseen = set()
    for row in rows:
        if row.get("category") != "app" or len(row["lines"]) != 1 or not row["lines"][0].startswith("press "):
            continue
        if not menus.commands(row["app"]):
            unseen.add(row["app"])
            continue
        said = row["request"].rstrip(".?!")
        cmd = menus.find(row["app"], said)
        if cmd is None or not cmd.keys:
            continue  # worded differently from the menu: nothing to compare
        mine = f"press {cmd.keys}"
        if prepare.norm([mine]) == prepare.norm(row["lines"]):
            agree += 1
        else:
            wrong[(row["app"], row["lines"][0], mine)].append(row["request"])
            if a.fix:
                row["lines"] = [mine]
    print(f"{agree} catalog requests agree with your apps' menus")
    for (app, had, mine), asks in sorted(wrong.items()):
        print(f"DIFFERS  {app}: catalog {had!r}, your app {mine!r}  (e.g. {asks[0]!r})")
    if unseen:
        print("not checked (no menus read yet):", ", ".join(sorted(unseen)))
    if a.fix and wrong:
        prepare.CATALOG.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        print(
            f"wrote your apps' keys for {sum(map(len, wrong.values()))} requests; run `python training/prepare.py data` again"
        )


if __name__ == "__main__":
    main()
