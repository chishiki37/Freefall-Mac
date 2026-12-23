"""Which model should Live use? Runs the same validation requests against
each server below and prints one row per model. Nothing is kept or changed:
no results.tsv row, no best.json.

    python training/compare.py            # every request in the validation set
    python training/compare.py 40         # the first 40, for a quick look

Edit MODELS to the servers you have. "auto" asks the server which model it
serves. `think: False` asks the model to answer without thinking first, which
is how Live calls its own model; the planner for longer jobs thinks.
"""

from __future__ import annotations

import sys
import time
import urllib.error

import experiment
import prepare

MODELS: dict[str, dict] = {
    "Qwen3-Omni (now)": {"model": "qwen3-omni-30b-a3b", "base_url": "http://127.0.0.1:18080/v1"},
    "Qwen3.8-Flash-Next": {"model": "auto", "base_url": "http://127.0.0.1:18082/v1", "think": False},
    "Qwen3.8-Flash-Next, thinking": {"model": "auto", "base_url": "http://127.0.0.1:18082/v1", "max_tokens": 4096},
    "GLM-5.3-Flash": {"model": "auto", "base_url": "http://127.0.0.1:18083/v1", "think": False},
    "GLM-5.3-Flash, thinking": {"model": "auto", "base_url": "http://127.0.0.1:18083/v1", "max_tokens": 4096},
}


def run(name: str, settings: dict, val: list[dict]) -> dict | None:
    rows, failed = [], 0
    for i, ex in enumerate(val, 1):
        try:
            lines, seconds = prepare.ask(ex, settings)
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as exc:
            failed += 1
            if failed >= 3 and failed == i:
                print(f"  {name}: not answering ({type(exc).__name__}: {str(exc)[:100]}), skipped", file=sys.stderr)
                return None
            lines, seconds = [f"error {type(exc).__name__}"], prepare.TIMEOUT_S
        rows.append((ex, lines, seconds))
        if i % 10 == 0 or i == len(val):
            print(f"  {name}: {i}/{len(val)}", file=sys.stderr, flush=True)
    out = prepare.score(rows)
    out["errors"] = failed
    return out


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    val = prepare.val_set()[:limit]
    print(f"{len(val)} requests per model\n")
    table = []
    for name, own in MODELS.items():
        settings = {**experiment.SETTINGS, **own}
        t0 = time.monotonic()
        out = run(name, settings, val)
        if out is not None:
            table.append((name, out, time.monotonic() - t0))
    print(
        f"\n{'model':<32}{'score':>7}{'right':>8}{'precise':>9}{'median':>9}{'slowest 10%':>13}{'bad lines':>11}{'errors':>8}"
    )
    for name, o, _ in sorted(table, key=lambda r: -r[1]["score"]):
        print(
            f"{name:<32}{o['score']:>7.3f}{o.get('accuracy', 0):>8.1%}{o.get('precision', 0):>9.1%}"
            f"{o.get('median_s', 0):>8.1f}s{o.get('p90_s', 0):>12.1f}s{o.get('invalid_lines', 0):>11.1%}{o['errors']:>8}"
        )


if __name__ == "__main__":
    main()
