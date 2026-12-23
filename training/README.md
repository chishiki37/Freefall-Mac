# Tuning Freefall's Live model on your own use

Two ways to make the model you host better at *your* apps, sharing one
scorer so they can be compared:

1. **An experiment loop** (no training): an AI coding agent tries changes to
   the prompt, the examples and the request settings, scores each on a fixed
   validation set, and keeps what improves. Minutes per experiment. This is
   the pattern of Karpathy's autoresearch, pointed at this assistant instead
   of at a training script.
2. **Fine-tuning** (LoRA): trains small adapters on the requests Live has
   logged. Hours, needs the server stopped, and only worth it with a few
   hundred real examples.

## Where the data comes from

With `live_learn = true` (the default), Live writes one line per finished
request to `~/.freefall/learned/examples.jsonl`: what you said, the app in
front, the lines that ran and how it ended ("done", "corrected" when your
next words were "no, not that", "stuck", "failed"). Only requests that ended
well become examples. `seed.jsonl` adds some fifty hand-written ones so
there is something to score on the first day.

`catalog.jsonl` adds about 5,300 generated requests for about 1,170
distinct actions: the shortcuts of 40 common Mac apps (browsers, Finder,
Mail, Notes, Slack, VS Code, Xcode, Office, Zoom, Figma, Spotify ...),
system keys, opening and quitting apps, 60 sites, searches by link (Google,
YouTube, Amazon, Wikipedia, Maps, Reddit, GitHub), clicks on named buttons,
typing, and a hundred things that are no request at all. Read the top of
`make_catalog.py` for what it is and is not:

- the keys were written by hand from each app's documented shortcuts and
  **not checked on your Mac**. `python training/check_catalog.py` compares
  them with the menus Freefall has read from your own apps
  (`~/.freefall/learned/menus.json`, filled as you use Live) and `--fix`
  writes your apps' keys in;
- the wordings are generated, a few per action, not recordings of anyone.

    python training/make_catalog.py      # only after editing its tables
    python training/prepare.py data      # -> data/train.jsonl, data/val.jsonl

Validation holds everything you really said and the hand-written set, and is
filled up to 150 with generated requests, one wording per action, a tenth of
them non-requests. No action has one wording in training and another in
validation. When the validation set changes, earlier results are renamed
(`results.before-...`): run the baseline again.

A request is put in train or in validation by a hash of its words, so it
never moves between them as the log grows.

## The score

`score = 0.45 accuracy + 0.35 precision + 0.20 speed` (see prepare.py):

| | |
|---|---|
| accuracy | requests answered with exactly the right lines (noise: with no action) |
| precision | of the requests it acted on, those it acted on rightly |
| speed | 2.0 s / median reply time, at most 1 |

Also reported: 90th-percentile time and the share of lines Freefall cannot
run (above 5 % halves the score).

What the score does not see: the screen. Requests are sent with a plain
picture of screen size, so replies take about as long as in Live, but
anything that depends on *what is on screen* (which result to click) is not
measured. It measures whether the model turns words into the right action.

## Running the loop

    cd ~/Freefall-Mac
    source .venv/bin/activate
    python training/prepare.py data
    python training/experiment.py baseline        # one row in results.tsv

Then start a coding agent (Claude Code or another) in this folder and tell
it: "Read training/program.md and start." It edits only
`training/experiment.py`, runs it, keeps or discards, and writes
`training/REPORT.md` at the end. The tunnel to the Spark has to be up; do
not use Live while it runs (the two would share the server and the times
would be wrong).

    python training/prepare.py apply     # best prompt_extra / temperature / max_tokens -> Freefall

`apply` writes `~/.freefall/learned/tuned.json`; Live reads it at its next
start (and logs that it did). Delete the file to go back.

## Fine-tuning

What has been tried: `python training/train_lora.py --dry-run` builds a
tiny random model with Qwen3-Omni's architecture, trains the adapters on
real rows of `data/train.jsonl`, saves, merges and reloads. It passes (and
found one real mistake on the way: the adapters were aimed at a path this
version of the library does not use). That proves the script's code path.

What has not been tried, because there was no GPU and no access to the
model where this was written:

- that the 30B model trains inside the Spark's memory. Stop the model
  server first: the two do not fit together;
- how long a step takes. Rows are about 3,500 tokens (Freefall's prompt and
  tools are in every one), so start with `--limit 40` and read the
  "s a step" it prints before committing to a full run;
- that the model's chat template writes tools the way your server does.
  `--show` prints one example as the model will read it;
- that your vLLM-Omni loads the merged folder as it is.

On the Mac:

    python training/prepare.py data
    scp -r training <spark>:~/freefall-training

On the Spark, with the model server stopped, in a Python environment that
has torch for its GPU:

    cd ~/freefall-training
    pip install "transformers>=4.57" peft accelerate
    python train_lora.py --dry-run                    # a minute: is everything installed?
    python train_lora.py --show                       # one example, as the model reads it
    python train_lora.py --limit 40 --out out/try     # timing: read "s a step"
    python train_lora.py --out out/freefall-lora --merge out/freefall-merged

Then serve `out/freefall-merged` under a new name the way you serve the
model now, set `SETTINGS["model"]` in `experiment.py` to that name, and run
`python training/experiment.py "fine-tuned"`. The same 150 requests decide:
keep the tuned model only if it beats the best untrained setup, and try it
in Live before trusting the number (the score does not see the screen).

A stopped run keeps its adapters (saved every 500 steps in `--out`).
NVIDIA's NeMo AutoModel has a maintained Qwen3-Omni fine-tuning recipe; if
this script fights you on the real model, that is the better road.

## The click model: screens that label themselves

The click model (`grounder = ...`) finds a control on a screenshot. A model
trained on Windows screenshots has not seen a Mac. Your Mac can make its own
training data: accessibility reports each control's name and rectangle, so a
screenshot plus that list is a labelled example for every named control.

    live_collect = true          # in ~/.config/freefall/config.toml; off by default
    # live_collect_skip = ["Messages", "Mail"]   # apps never to save

While Live is on, a screen is saved every few seconds when it has changed,
under `~/.freefall/learned/screens/` (2 GB at most, oldest first out). Not
saved: what is typed into a field, any screen with a password field,
password managers, apps on the skip list, frames Freefall is holding back.
Screenshots show whatever else was on screen, and stay on this Mac.

    python training/screens.py stats
    python training/screens.py eval      # how often does your click model hit the control?
    python training/screens.py export    # training/data/clicks/{train,val}.jsonl + images

`eval` is the number to have before any fine-tuning: the share of controls
your current click model lands inside, on your own screens, by kind of
control. `export` writes instruction / image / box / point rows, the shape
GUI-grounding trainers take. Training the click model itself is not in this
repository: it depends on that model's own training code, which was not
available to check.
