# Program: make Freefall's Live model more accurate, more precise and faster

You are running experiments on a voice assistant that turns a spoken request
into lines Freefall runs on a Mac (`open "Safari"`, `press cmd+t`,
`click @"Search"`). The model is Qwen3-Omni on the user's own server. This
file is your whole brief. It follows the pattern of Karpathy's autoresearch:
a fixed scorer, one file you change, a fixed budget per experiment, keep
what improves the score and discard what does not.

## The loop

1. Read `training/results.tsv` and `training/best.json` (if they exist) and
   `training/experiment.py`.
2. If there is no row yet, run the baseline once, unchanged:
   `python training/experiment.py baseline`
3. Form one hypothesis. Change `SETTINGS` in `training/experiment.py` for
   it: one idea per experiment, so the result means something.
4. Run `python training/experiment.py "<the idea in a few words>"`. One run
   is one pass over the validation set; it is the whole budget of an
   experiment. Do not rerun the same settings hoping for a better number.
5. Read the last line printed. `kept: true`: commit `experiment.py` with the
   idea and the score as the message. `kept: false`: `git checkout
   training/experiment.py`.
   (With 150 validation requests a run takes about ten minutes.)
6. Go to 3. Stop after 30 experiments, or when 8 in a row were discarded,
   and write `training/REPORT.md`: what was tried, what was kept, the best
   numbers against the baseline, and what you would try next.

## The score (fixed, in prepare.py)

`score = 0.45 accuracy + 0.35 precision + 0.20 speed`

- accuracy: requests answered with exactly the right lines; for noise ("Ha
  ha ha."), with no action.
- precision: of the requests it acted on, those it acted on rightly. A
  wrong action is worse than none: never buy accuracy with it.
- speed: 2.0 s / median reply time, at most 1. Every token you add to the
  prompt costs time on every request; an example that fixes one request and
  slows the other forty is a loss.
- More than 5 % of lines that Freefall cannot run halves the score.

## What you may change

Only `training/experiment.py`: `prompt_extra`, `examples`, `temperature`,
`max_tokens`, `picture`, `picture_width`, and `model` (only to a model name
the user's server already answers to).

After each run, `training/data/last_run.jsonl` holds every validation
request with what was wanted and what the model wrote, and the run prints
how many were right per kind of request. Read the misses to find what they
have in common; never copy a request or its answer from there into
`prompt_extra` or `examples`.

Good first hypotheses, cheapest first: a lower `max_tokens`; a narrower
picture; one rule in `prompt_extra` that names what the misses share (print
the misses to see them: compare `prepare.predicted` with each example's
`lines`); two or three `examples` for the kind of request missed most.

## What you may not do

- Do not edit `prepare.py`, `seed.jsonl` or anything in `data/`, and do not
  rebuild the data mid-run: the score would stop meaning the same thing.
- Do not put validation requests, or their answers, into `prompt_extra` or
  `examples`. That is the answer key. Use `data/train.jsonl` for examples.
- Do not touch anything outside `training/`. In particular nothing under
  `src/freefall/safety`, no confirmation setting, no config file.
- Do not start, stop or reconfigure the model server, and do not run
  `train_lora.py`: training needs the server down and is the user's call.
- No network except the model server in `SETTINGS["base_url"]`.
- If the server does not answer, stop and say so. Do not record errors as
  results.

## Fine-tuning (a separate track the user starts)

`train_lora.py` trains an adapter on `data/train.jsonl` and writes a merged
model. When the user serves it under a new name, set `SETTINGS["model"]` to
that name and run one experiment: the same validation set says whether the
training helped. Keep it only if the score beats the best untrained setup.
