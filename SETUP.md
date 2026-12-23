# Freefall on a Mac with every model on your own hardware

Voice control of a Mac where nothing goes to a cloud provider: you talk, it
sees the screen, and it clicks, types and scrolls.

| Piece | Runs on | Job |
|---|---|---|
| Freefall app (this repository) | Mac | Captures voice and screen, runs the safety checks, sends clicks and keys |
| Parakeet v3 | Mac | Turns speech into text |
| Echo Vision 1 | Mac, port 8081 | Finds where to click when the app's accessibility data has no match |
| Qwen3-Omni 30B | A machine with a large GPU (here: an NVIDIA DGX Spark), port 8091 | Reads the request and the screen, and decides what to do |
| SSH tunnel | Mac to that machine | Makes the model appear at `127.0.0.1:18080` on the Mac |

Before you install:

- This is a modified build of the open-source [Freefall](https://github.com/walidboulanouar/freefall)
  (MIT). The changes are listed in [MAC-LOCAL.md](MAC-LOCAL.md). It has been
  run on one Mac. Expect several seconds per action and some wrong clicks.
- Echo Vision 1 is licensed for research and non-commercial use only. Read
  its model page before using it.
- The app gets Accessibility and Screen Recording access: it can click and
  type anywhere on the Mac. Keep its confirmation prompts switched on.

Throughout, replace `USER@GPUHOST` with your own SSH user and the address of
the machine that runs Qwen.

## What you need

**Mac.** Apple silicon, 16 GB of memory or more, macOS 14 or later, about
10 GB of free disk. Xcode or the Command Line Tools (`xcode-select
--install`), Homebrew, and `uv` (`brew install uv`; the Python that ships
with Xcode is too old).

**GPU machine.** These steps were written on one DGX Spark, where Qwen3-Omni
takes about 75 GB of GPU memory, nearly the whole machine. Docker with the
NVIDIA runtime (`--gpus all` working), `curl`, Git, Python 3, the Hugging
Face `hf` command, at least 70 GiB of free disk, and an SSH login the Mac
can use. On other hardware the memory settings in step 1.3 will need
changing.

## 1. Serve Qwen3-Omni

Qwen3-Omni 30B runs under vLLM-Omni and listens only on the machine's own
loopback address. The Mac reaches it through SSH, so the port, which has no
authentication, is never exposed on the network. Stop other GPU workloads
first.

**1.1 Download the model** (the BF16 checkpoint is about 66 GiB):

```bash
mkdir -p ~/qwen3-omni-30b ~/models/Qwen3-Omni-30B-A3B-Instruct
export PATH="$HOME/.local/bin:$PATH"
hf download Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --local-dir "$HOME/models/Qwen3-Omni-30B-A3B-Instruct"
```

**1.2 Build the serving image** (the stock image plus one package):

```bash
docker build -t vllm/vllm-omni:v0.34.0-freefall - <<'EOF'
FROM vllm/vllm-omni:v0.34.0
RUN pip install --no-cache-dir silero-vad
EOF
```

**1.3 Save the deployment config** as
`~/qwen3-omni-30b/qwen3_spark_single_gpu.yaml`. The three
`gpu_memory_utilization` values are tuned for a single DGX Spark: lower
values ran out of cache memory and higher ones ran out of GPU memory.

```yaml
async_chunk: false
connectors:
  connector_of_shared_memory:
    name: SharedMemoryConnector
    extra:
      initial_codec_chunk_frames: 4
      codec_chunk_frames: 25
      codec_left_context_frames: 25
stages:
  - stage_id: 0
    max_num_batched_tokens: 12288
    max_num_seqs: 4
    max_model_len: 12288
    gpu_memory_utilization: 0.55
    trust_remote_code: true
    enable_prefix_caching: false
    devices: "0"
    default_sampling_params:
      temperature: 0.0
      max_tokens: 1024
  - stage_id: 1
    max_num_batched_tokens: 12288
    max_num_seqs: 4
    max_model_len: 12288
    gpu_memory_utilization: 0.08
    trust_remote_code: true
    enable_prefix_caching: false
    devices: "0"
    input_connectors:
      from_stage_0: connector_of_shared_memory
    default_sampling_params:
      temperature: 0.9
      top_k: 50
      top_p: 0.95
      max_tokens: 4096
      repetition_penalty: 1.05
  - stage_id: 2
    max_num_batched_tokens: 32768
    max_num_seqs: 4
    max_model_len: 12288
    gpu_memory_utilization: 0.03
    trust_remote_code: true
    enable_prefix_caching: false
    enable_chunked_prefill: false
    async_scheduling: false
    devices: "0"
    input_connectors:
      from_stage_1: connector_of_shared_memory
    default_sampling_params:
      temperature: 0.0
      top_p: 1.0
      top_k: -1
      max_tokens: 65536
      repetition_penalty: 1.1
```

**1.4 Save the launcher** as `~/qwen3-omni-30b/start.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail
name=qwen3-omni-live
model_dir="$HOME/models/Qwen3-Omni-30B-A3B-Instruct"
deploy_dir="$HOME/qwen3-omni-30b"

if [[ "$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null || true)" = true ]] \
  && curl -fsS -m 3 http://127.0.0.1:8091/health >/dev/null; then
  printf 'QWEN_ALREADY_HEALTHY\n'
  exit 0
fi
if ss -ltn | grep -q ':8091\b'; then
  printf 'Port 8091 is already occupied\n' >&2
  exit 1
fi

docker run -d --name "$name" --restart unless-stopped \
  --gpus all --network host --ipc=host --shm-size=16g \
  --stop-timeout 30 \
  -v "$model_dir:/models/Qwen3-Omni-30B-A3B-Instruct:ro" \
  -v "$deploy_dir:/deploy:ro" \
  vllm/vllm-omni:v0.34.0-freefall \
  vllm serve /models/Qwen3-Omni-30B-A3B-Instruct \
  --omni --host 127.0.0.1 --port 8091 \
  --served-model-name qwen3-omni-30b-a3b \
  --deploy-config /deploy/qwen3_spark_single_gpu.yaml \
  --no-async-chunk --stage-init-timeout 1200 --init-timeout 1200 \
  --enable-auto-tool-choice --tool-call-parser hermes

for attempt in $(seq 1 360); do
  if curl -fsS -m 5 http://127.0.0.1:8091/health; then
    printf '\nQWEN_READY\n'
    exit 0
  fi
  state="$(docker inspect -f '{{.State.Status}}' "$name" 2>/dev/null || echo missing)"
  [[ "$state" = running ]] || break
  sleep 5
done
docker logs --tail 120 "$name" >&2
printf 'Qwen failed to become healthy\n' >&2
docker stop "$name" >/dev/null 2>&1 || true
exit 1
```

**1.5 Start it and check.** A cold start took about 11 minutes on a DGX
Spark; allow up to 20.

```bash
chmod +x ~/qwen3-omni-30b/start.sh
~/qwen3-omni-30b/start.sh
curl -fsS http://127.0.0.1:8091/health
curl -fsS http://127.0.0.1:8091/v1/models
```

The launcher prints `QWEN_READY`, the health check returns
`{"status":"healthy"}`, and the model list shows `qwen3-omni-30b-a3b`.

| Flag or setting | Why it matters |
|---|---|
| `--enable-auto-tool-choice --tool-call-parser hermes` | Without these the model cannot act. The `qwen3_xml` parser left tool calls as plain text |
| `--stage-init-timeout 1200 --init-timeout 1200` | The default 300 seconds expired during warm-up on this hardware |
| `--host 127.0.0.1` | Loopback only: the endpoint has no authentication |
| `max_model_len: 12288` | The context size. Raise it only after rechecking memory per stage |

If the container exits or restarts in a loop, read `docker logs
qwen3-omni-live` and fix the first error. Use `docker stop` and `docker
start qwen3-omni-live` to restart an existing container, and `start.sh` only
for a fresh launch.

## 2. Build the app on the Mac

```bash
git clone https://github.com/chishiki37/Freefall-Mac && cd Freefall-Mac
make app && make open
```

The first build takes a few minutes. If it stops with a Python error, run
`brew install uv` and then `make app` again. The build puts the app at
`app/build/Freefall.app`, creates a self-signed certificate in its own
keychain so macOS keeps the app's permissions across rebuilds (`make
forget-signing` removes it), and writes `~/Library/Application
Support/Freefall/brain.json`, which points the app at this folder.

In System Settings > Privacy & Security, grant Freefall **Screen & System
Audio Recording** and **Accessibility**, then quit and reopen it. The
Microphone prompt appears the first time you talk. Check:

```bash
.venv/bin/freefall doctor | sed -n '/Freefall.app.s own/,/Talk shortcut/p'
```

Both permissions should say ok. If another copy of Freefall is already on
the Mac, remove it first: two copies share one app ID, and macOS then
attaches permissions to the wrong one.

## 3. Run the click model on the Mac

Echo Vision 1 runs under llama.cpp. Download it once, about 6 GB:

```bash
brew install llama.cpp
mkdir -p ~/models/echo-vision-1 && cd ~/models/echo-vision-1
curl -L -C - -O https://huggingface.co/deegoo/echo-vision-1/resolve/main/echo-vision-1-Q4_K_M.gguf
curl -L -C - -O https://huggingface.co/deegoo/echo-vision-1/resolve/main/echo-vision-1-mmproj-F16.gguf
```

Start it in its own terminal window and leave it running:

```bash
cd ~/models/echo-vision-1
llama-server -m echo-vision-1-Q4_K_M.gguf -mm echo-vision-1-mmproj-F16.gguf \
  -ngl 99 -c 8192 -np 2 --jinja --host 127.0.0.1 --port 8081
```

`curl -fsS http://127.0.0.1:8081/health` should print `{"status":"ok"}`. If
the server exits with a model architecture or projector error, run `brew
upgrade llama.cpp`.

## 4. Connect the Mac to Qwen and configure Freefall

Open the tunnel in its own terminal window and leave it running. It prints
nothing when it works.

```bash
ssh -N -T -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18080:127.0.0.1:8091 USER@GPUHOST
```

Test the model through the tunnel, from this folder:

```bash
curl -fsS http://127.0.0.1:18080/v1/models
python3 scripts/probe_server.py --url http://127.0.0.1:18080/v1 --model qwen3-omni-30b-a3b
```

In the probe's output, step 4 should show a tool call for most requests. If
it shows none, the server is missing the tool-calling flags from step 1.

Install the speech model and write the config:

```bash
.venv/bin/freefall speech-model install parakeet:v3
mkdir -p ~/.config/freefall
cat > ~/.config/freefall/config.toml <<'EOF'
decider = "local"
grounder = "minicpm:echo-vision-1"
stt = "parakeet:v3"
stt_language = "en"
live_provider = "local-omni:qwen3-omni-30b-a3b"
local_omni_hears = "stt"

[base_urls]
local-omni = "http://127.0.0.1:18080/v1"
ollama = "http://127.0.0.1:18080/v1"
EOF
defaults write ai.freefall.app liveProvider "local-omni:qwen3-omni-30b-a3b"
```

| Line | What it does |
|---|---|
| `decider = "local"` | Keeps the safety check on the Mac |
| `grounder` | Uses the click model from step 3 at `127.0.0.1:8081` |
| `stt`, `local_omni_hears = "stt"` | Transcribes speech on the Mac and sends text |
| `live_provider` and the `defaults` line | Point Live mode at Qwen. The app has no menu entry for this, so both are needed |
| `ollama` | Lets the app's Local provider reach the same server |

In Freefall's Settings > Models, set the provider to **Local** and type
`qwen3-omni-30b-a3b` in the model box. Leave "Use my ChatGPT plan" off (the
app switches it on by itself if it finds a signed-in Codex CLI, and that
sends the screen to OpenAI), and do not use the Demo model, which turns
every action into a dry run. Then restart the app:

```bash
osascript -e 'quit app "Freefall"'; sleep 2; make open
```

Optional settings this build adds, all off or neutral by default (each is
explained in [MAC-LOCAL.md](MAC-LOCAL.md)):

```toml
names = ["A Name", "Another Name"]   # names speech recognition gets wrong, as you spell them
local_omni_hears = "both"            # also send the request's audio to Qwen
live_wake_word = "freefall"          # act only on what begins with this word
live_voice_confirm = true            # say "yes" or "no" to a confirmation
live_spoken_close = true             # "close this tab" said by you needs no confirmation
live_collect = true                  # save labelled screens for training the click model
live_learn = false                   # turn off the notebook, menus and examples log
```

## Optional: a larger speech model on another machine

Parakeet on the Mac is fast and accurate for plain sentences. A Whisper
model on a GPU machine holds up better with accents and noise, and it takes
your `names` as a vocabulary hint, so it spells them your way. Serve any
Whisper with an OpenAI-style endpoint (`/v1/audio/transcriptions`) on that
machine's loopback address, tunnel it like Qwen, and point Freefall at it:

```bash
ssh -N -T -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18081:127.0.0.1:<port on that machine> USER@GPUHOST
```

```toml
stt = "whisper-local:whisper-large-v3-turbo"     # the model name your server answers to
names = ["A Name", "An App"]

[base_urls]
whisper-local = "http://127.0.0.1:18081/v1"
```

Use the `whisper-local` name, not `openai-compatible`: Live with a
transcript only accepts a speech model on a loopback address, and that is
the name it checks. (The audio then goes to your own machine through the
tunnel, and nowhere else.) Test it before switching Live on:

```bash
say -o /tmp/t.aiff "open the Claude app" && afconvert -f WAVE -d LEI16@16000 /tmp/t.aiff /tmp/t.wav
curl -sS -m 30 http://127.0.0.1:18081/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@/tmp/t.wav
```

Whisper writes words for music and silence ("Thank you.", "you"). Freefall
drops those, and any single stray word that is not a command, before a
model sees them; with sound playing nearby, `live_wake_word` is still the
safer setting.

## Optional: a second, smarter model for longer jobs

Live answers quick requests in a second or two on one model. A job of many
steps ("compare the first two results and tell me which is cheaper", "go
through my inbox and archive the newsletters") does better on a larger model
that is allowed to think. Freefall can use both: any OpenAI-compatible server
with vision and tool calling works for either part.

Serve the two models (with vLLM, start each with `--enable-auto-tool-choice`
and the tool-call parser its model card names), open a tunnel to each:

```bash
ssh -N -T -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18082:127.0.0.1:8888 USER@LIVE-MODEL-HOST
ssh -N -T -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18083:127.0.0.1:8888 USER@PLANNER-HOST
```

and in `~/.config/freefall/config.toml`:

```toml
live_provider = "local-omni:auto"   # "auto": whichever model that server serves
live_planner = "auto"
local_omni_hears = "stt"            # these models do not take audio

[base_urls]
local-omni = "http://127.0.0.1:18082/v1"
local-planner = "http://127.0.0.1:18083/v1"
```

Which model takes a request is decided for each one:

- A command Freefall knows ("close this tab") runs with no model at all.
- Everything else goes to the Live model, up to 8 steps.
- A request that is plainly many steps goes to the planner from the start,
  with up to `live_planner_steps` (30) steps. So does anything you begin with
  "as a task, ...".
- A request the Live model gets stuck on is handed to the planner once.
- "Just do it now" keeps a request on the Live model.

Both use the same tools and pass the same safety check. If the planner's
server is not answering when Live starts, Live runs without it.

To see which model suits which part, run the same requests against each:

```bash
python training/prepare.py data
python training/compare.py 40
```

## Starting it each time

Three things must be running before Live will work. The tunnel and the
click model stop whenever the Mac sleeps or changes network.

1. The Qwen server. It keeps running unless its machine restarts.
2. The SSH tunnel (the `ssh` line in step 4), in its own terminal window.
3. The click model (the `llama-server` line in step 3), in another.

```bash
curl -sS -m 5 http://127.0.0.1:18080/v1/models | head -c 120; echo
curl -sS -m 3 http://127.0.0.1:8081/health; echo
make open
```

## Using it

Click Freefall's menu bar icon, pick a mode, and switch Live on. It listens
continuously and acts when you stop speaking.

| Mode | What it does | When to use it |
|---|---|---|
| Dry-run | Shows what it would do and does nothing | First try, to see what it understood |
| Background | Sends input to the app without moving your cursor | Some apps ignore input sent this way |
| Drive | Uses your real mouse and keyboard | Most reliable; turn on "Allow Drive mode" under Settings > Safety first |

**Confirmations.** Before an action that could send, delete, close or quit,
Freefall shows it with a short countdown. **Tab** approves, **Esc**
cancels; with `live_voice_confirm = true`, so does saying "yes" or "no". If
nobody answers, the action is cancelled. Keep this check on: it is what
stops a stray keystroke from pressing Send.

**Stopping.** Say "stop", or press Esc twice. Moving the mouse or typing
also interrupts it.

## Recording your screen with the captions in it

Freefall hides its captions and pills from screen capture, so the model never
sees its own words in a screenshot. That hides them from recordings too. To
have them in a recording or a screen share, turn on Settings > Privacy >
"Show Freefall in screen recordings" (or `defaults write ai.freefall.app
showInRecordings -bool true` and restart Freefall). The model still does not
see them: Freefall's own screenshots leave its windows out.

## Letting Freefall check what it copied

Off by default. With `live_clipboard = true` in `~/.config/freefall/config.toml`,
Live reads the start of the clipboard's text after it copies something (a
click on a "Copy" button, cmd+c, cmd+x) and shows it to the model before
anything is pasted, so a wrong copy is caught. The clipboard can hold private
things: this sends its text (up to 400 characters, and never a single word
that looks like a password or a key) to your Live model and planner. It is
read only after a copy Freefall itself made.

## Things to say

Freefall carries short how-to guides for some jobs and apps
(`src/freefall/live/guides.py`). A guide is given to the model only when
that app is in front or you name it, so it costs nothing the rest of the
time. Add your own there in the same shape: a name, the apps it belongs to,
the words that call for it, and a few lines of steps.

**Recording the screen**

| Say | What happens |
|---|---|
| "Record my screen" / "Start a screen recording" | Opens the macOS recording bar (Cmd+Shift+5), picks the whole screen and presses Record |
| "Record just this part of the screen" | The same, with "Record Selected Portion" |
| "Stop recording" | Control+Cmd+Esc. This is not Freefall's own "stop" |
| "Where is the recording?" / "Show me the recording" | It is saved by itself when it stops, on the Desktop unless you chose another place; Freefall opens that folder |
| "Save recordings to Documents from now on" | Changes "Save to" under Options in the recording bar |

**Messages (iMessage)** and **Telegram**

| Say | What happens |
|---|---|
| "Open Messages" / "Open Telegram" | Opens the app |
| "What did Sam say?" / "Read my latest message from Sam" | Opens that conversation and reads the newest messages |
| "Search Telegram for the invoice" / "Find my chat with Sam" | Uses the app's search field |
| "Send an iMessage to Sam saying I am on my way" | Finds or starts the conversation, types the text, and asks before it sends |
| "Reply: sounds good" | Types into the open conversation, and asks before it sends |
| "What is Sam's phone number?" | Messages: the Contacts app's card. Telegram: the profile panel of the chat |
| "Send the file report.pdf from Downloads to Sam" | Copies the file in Finder and pastes it into the conversation, or uses Telegram's attach button |
| "React with a thumbs up", "pin this chat", "mute this conversation", "forward this to Priya" | The right-click menu of the message or the chat |

Sending always goes through the confirmation (Tab, or "yes" with
`live_voice_confirm`). Deleting a conversation or a message is asked about
first. These steps were written from how the apps normally behave and have
not been tried on every version: when a button is called something else,
say its name as you see it.

## Troubleshooting

The log is at `~/Library/Logs/Freefall/brain.log`. For a detailed trace, add
`live_debug = true` as the first line of the config and restart the app;
the log then also records what was heard and what was typed, so remove the
line afterwards.

| What you see | Cause | Fix |
|---|---|---|
| Live will not switch on | The tunnel is closed. The log says `Connect call failed ('127.0.0.1', 18080)` | Reopen the tunnel |
| It describes the screen but never acts | The app's model is set to Demo | Settings > Models: provider Local, model `qwen3-omni-30b-a3b` |
| It describes the screen when asked to do something | Speech is going to the model as raw audio only | `local_omni_hears = "stt"` (or `"both"`) with `stt = "parakeet:v3"` |
| Log says `could not find '...' on screen` | The click model is not running, or `grounder` is empty | Start the click model; check the `grounder` line |
| Clicks report ok but nothing happens | Background mode, in an app that ignores that kind of input | Switch to Drive |
| It acts on a video's voice | The microphone hears the Mac's speakers | Use headphones, or set `live_wake_word` |
| The microphone stops picking you up | Echo cancellation does not suit your input device | `defaults write ai.freefall.app echoCancellation -bool false`, restart |
| Doctor says a permission is MISSING although its switch is on | The switch belongs to another copy of Freefall | Run the reset below, then grant again |

```bash
osascript -e 'quit app "Freefall"'
tccutil reset ScreenCapture ai.freefall.app
tccutil reset Accessibility ai.freefall.app
make open
```

## Tuning and training

[training/README.md](training/README.md): a scorer for accuracy, precision
and reply time on a fixed set of requests, an experiment loop an AI coding
agent can run against it, a generated set of about 5,300 requests across 40
Mac apps, a LoRA script for Qwen (dry-run tested; not yet run on the real
model), and a collector of labelled screens for the click model.
