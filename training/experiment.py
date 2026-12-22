"""The half of the tuning loop that changes: one experiment.

Edit SETTINGS (and nothing in prepare.py), run

    python training/experiment.py "what this experiment tries"

and read the last line it prints: {"score": ..., "accuracy": ..., "precision":
..., "median_s": ..., "kept": true|false}. A higher score than any before is
kept as training/best.json; every run is a row in training/results.tsv.

What may change here:

- prompt_extra: rules added after Freefall's own prompt. The cheapest thing
  to try and often the one that pays: say what the misses have in common.
- examples: a few worked requests placed before the real one (each costs
  tokens, so time: add only what moves accuracy).
- temperature, max_tokens.
- picture, picture_width: whether a screen-sized picture rides along, and
  how wide. Smaller is faster. Live always sends one, so turning it off only
  tells you what the picture costs.
- model: the name your server answers to. After fine-tuning
  (training/train_lora.py) serve the merged model under a new name and put
  that name here: the same validation set then says whether training helped.
"""

from __future__ import annotations

import sys

import prepare

SETTINGS: dict = {
    "model": "qwen3-omni-30b-a3b",
    "base_url": "http://127.0.0.1:18080/v1",
    "temperature": 0.2,
    "max_tokens": 1024,
    "picture": True,
    "picture_width": 1280,
    "prompt_extra": "",
    "examples": [
        # {"request": "close this tab", "lines": ["press cmd+w"]},
    ],
}

if __name__ == "__main__":
    prepare.evaluate(SETTINGS, note=" ".join(sys.argv[1:]) or "baseline")
