# Freefall on a Mac with your own model (mac-local branch)

Goal: hands-free voice and screen control with nothing sent to a cloud
company. This branch is upstream Freefall main at `67d3757` (v0.3.0 plus six commits) plus the changes
below. It has been run on one Mac, with Qwen3-Omni 30B on a DGX Spark; the
Python tests pass on Linux and the Swift tests have not been run.

**To install, follow [SETUP.md](SETUP.md)**: it has the full steps for that
combination, including serving Qwen3-Omni. Sections 1 to 4 further down are
the earlier, more general notes for any OpenAI-compatible server.

## What is in it

| Change | Source | Why |
|---|---|---|
| Local Live backends `local-omni:` and `local-realtime:` | upstream PR #1241 (conflicts resolved by hand) | Live mode on a server you host: no hotkey, no cloud |
| Thinking off that servers honor; clearer empty-reply errors | upstream PR #1737 | Qwen3-based models (MiniCPM-o 4.5) otherwise spend the reply thinking |
| Parakeet v3 download pin | upstream PR #2430 | the pinned revision in v0.3.0 is reported gone; file hashes are unchanged |
| Live prompt names the client's OS and shortcuts | upstream PR #388 | |
| `grounder = "minicpm:<model>"` | new, ported from deegolol/echo (MIT) | click finding on your MiniCPM-o server, in the format its click fine-tunes use |
| `local_omni_hears = "stt"` | new | transcribe each turn on the Mac when the server cannot take audio |

Every merged diff was read before merging. None adds a network destination
other than the base URLs you configure.

## Live on your own model: what this build does about it

The first runs on a Mac (Qwen3-Omni 30B on vLLM-Omni, Parakeet on the Mac,
Echo Vision 1 for clicks) worked as a demo and not as a tool. This is what was
wrong and what the build now does. None of it has been run on a Mac yet: it is
covered by `tests/test_live_quick.py`, which drives the real session, safety
gate and Live agent with scripted speech and a scripted model.

| What you saw | Why | Now |
|---|---|---|
| One operation at a time | The prompt showed single lines, and after each action the model was told only "The screen after the action." and answered "Done." | The prompt and its examples put a whole request in one `act` call; the note after an action says to go on with the remaining steps and repeats your request; up to 8 model replies per request |
| Slower than it should be | Every request cost at least two model calls of 2 to 5 s: one to act, one to look at the result. "Scroll down" cost two | Fixed operations and chains of them run with **no** model call (below). A request the model finishes in one call is marked `done` and is not looked at again |
| Does not understand what to do | A turn on an unchanged screen was sent with **no screenshot**; after an action the model was shown the screen from before it; it was never told which app is in front, or that Dry-run changes nothing on screen | Every turn has a screen, after an action one taken after it; each turn names the front app and a Dry-run or Guide mode; a target that is not found comes back with the names the app gives its controls |
| "Scroll down" did nothing | The loosely written line was mended to the middle of the frame and then refused as raw coordinates | `scroll @"page" 0 600`, `scroll down` and a spoken "scroll down" all scroll the window |
| Does not know Mac operations | The Live prompt never mentioned `open "App"`, websites, or any shortcut but Cmd+A | A Mac section in the prompt: `open "Name"` and `open "https://..."`, web searches as links, the common shortcuts, how to type into a field without the confirmation prompt |
| Does not keep the conversation | Past 48 messages (about ten requests) the older half was cut away; a reply the server refused as too long failed for good; switching Live off and on started from nothing; a noise while the model answered cancelled the reply for good | Old turns are folded into "what you asked, what was done" in the prompt; a refused history is shortened and asked again; the conversation is kept in memory for `live_memory_min` minutes across Live sessions; a noise with no words in it restarts the reply it cut |
| Says "I'll open Safari" and nothing happens | A reply without a tool call ends the turn | Asked once for the call itself; command lines written as plain text run as the `act` they meant |
| A task under **Now** whose timer never stops; Stop and Live off do nothing | The model called `task add` ("note a task for later"). With no task active it became the active one, and nothing was working on it, so nothing could end it. A job it delegated to the planner also kept running after Live was switched off | Stop ends any task that shows as running; a task Live adds stays queued; switching Live off ends what Live started. On a model you host there is no `task` tool at all (below) |
| A click outside the browser brought another app to the front | A target is looked for in the app in front, but nothing checked that the point found was in that app's window. A click model asked about a page that is still loading answers with a point anyway | A point outside the front app's windows is refused and the model is told to look again; a target in an app or page opened in the same call waits for a look at the new screen; between two lines the screen is given a moment to settle; "scroll the page" scrolls the app's own window, not the middle of the screen |
| A reply cut off after four lines | The companion's bubble held four short lines, 216 points wide, whatever the reply; while a reply streamed in, it showed the last 400 characters and typed them out again with every word; the `say` tool cut its text at 300 characters; a reply stopped at 512 tokens; and the prompt asked for "a few words" | The bubble shows the whole reply and grows with it: up to twelve lines, and past 160 characters it is twice as wide with up to forty lines, moved to stay on screen, and it stays 0.25 s per word. A reply longer than about a screen (1,800 characters) is also put on the answer card, which scrolls. Replies may run to 1,024 tokens, and a model you host is asked to answer questions properly |
| "Open Chrome" does nothing; it does not know which apps are there | The Mac app opens an app only by the exact name of its bundle ("Google Chrome"), in five folders. "Chrome", "VS Code", "Word", "Settings", "Zoom" and even "Finder" came back not found, and the model was never told what is installed | The brain reads the application folders (names only) and translates: a word of the name, what people call it, a near spelling. A model you host also gets the list of installed apps in its prompt. An app that is missing is said to be missing, with the installed names that look like it |
| With Chrome in front, "open the ChatGPT app" clicked Chrome's Google apps button and said "ChatGPT app opened"; "close" did the same | The model looked for the app inside the window it was shown, and its target "ChatGPT app" matched the button named "Google apps" on the word "app" | A word that says what kind of thing a target is ("app", "icon", "site") no longer carries a match by itself. A click on the name of an installed app is refused with "that is an app on this Mac: use open". "Open ..." and "close ..." an app run without the model (close quits it), and the prompt says an app is never opened by clicking in the window in front |
| "Ask ChatGPT a question" got nowhere | It never opened the other app: it looked for it in the window in front. And once there, it asked for "the message field" while the app's own field says "Ask anything" | A request that names an installed app ("ask ChatGPT ...", "play jazz in Spotify", "open Notes and write ...") opens that app at once, without the model, and the model then gets the request with the app on screen. A lone text field is found by its kind ("message field", "chat input"). The prompt and an example show the two steps |
| "Open the ChatGPT app" and then it looks stuck | A request that needs no model ran, and nothing said so: your own words stayed in the bubble with the cursor blinking. In Background mode the app had opened behind the window in front, so nothing showed at all. And one error inside a spoken turn ended the loop that feeds the microphone to the model: Live went on showing Listening and heard nothing | Such a request is answered once it ran ("Opened ChatGPT.", "Quit ChatGPT.", "Done."); in Background mode it says the app is behind this window, and a request to work in another app says it needs Drive mode instead of trying blind; an error in a spoken turn is logged (`Live audio: a spoken turn failed`) and Live keeps listening |
| "Can you open Chrome?" clicked a Dock icon a click model guessed at, then said "Chrome is not open yet" sixteen times | (From brain.log of a session on the original build.) No `open` in the prompt, so the model clicked; every `say` was followed by another model call, which said it again; "Mm-hmm." and "So" were sent to the model as requests; `click @"t15"` (a ref in quotes) was looked up as the words "t15" | A request put as a question, with "uh" and "now" in it, is read as the request; these exact sentences are tests (`tests/test_apps_open.py`, SAID); a sound the recognizer spelled is dropped; a ref in quotes is the ref |
| It does not switch desktops, or use the Mac's own shortcuts | Nothing told it the keys | "Swipe left", "next desktop", Mission Control, the app switcher, Force Quit, lock screen and screenshots of an area run without a model call; the prompt lists them for the model. In Background mode these keys do nothing, and Freefall now says so instead of pressing them |

### Requests that need no model

With `local_omni_hears = "stt"` the words are known before any model is
asked. `src/freefall/live/quick.py` reads these, alone or chained with "and",
"then" or a comma, and they run at once:

- **Apps and files:** open, launch, switch to, bring up, quit *Name*, by the name you would say ("Chrome", "VS Code", "Settings"); "open the Downloads folder".
- **Desktops (Drive mode):** "swipe left" or "next desktop" (the desktop on the right), "swipe right" or "previous desktop", Mission Control, "show all windows", "switch apps".
- **The web:** "go to apple.com", "go to YouTube" (a dozen sites are known by name), "google *words*", "search YouTube for *words*".
- **Windows and tabs:** new tab, close this tab or window, next or previous tab, reopen the closed tab, new window, minimize, hide, full screen, back, forward, reload.
- **Editing:** copy, paste, cut, select all, undo, redo, save, find.
- **Moving around:** scroll up or down (a bit, a lot, *N* pages), scroll to the top or bottom, zoom in or out.
- **System:** take a screenshot (of the screen or of an area), record the screen, volume up or down, mute, Spotlight, Force Quit, lock the screen, the emoji picker.
- **In the Finder:** new folder, get info, show hidden files, go to folder, duplicate, Quick Look.
- **Keys and text:** "press command T", "type hello", enter, escape.
- **Clicks by name:** "click the Search button", "double click Documents", only when a control with exactly that name is on screen (accessibility); anything that takes looking goes to the model.
- **Repeats:** "twice", "three times".
- **Stop:** "stop" or "cancel" stops everything, like Esc twice.

It is all or nothing: if any part of what you said is not one of these, the
whole request goes to the model as before. The lines pass the same safety
gate and mode as lines a model wrote, and they are kept in the conversation
as the model's own call, so "do that again" later still means something. If a
line fails, the model is asked with the screen and the error. Turn it off with
`live_quick = false`.

### Opening apps

`open "Name"` is how Live opens or switches to an app, and it now takes the
name you would say. Three things it cannot do:

- **An app kept one folder down** (Adobe's, Setapp's) or outside the
  application folders is found but cannot be opened by name. Live is told so
  and uses Spotlight: Cmd+Space, the name, Return. That works in Drive mode
  only, and the safety gate asks before the Return (it cannot tell what a
  Return lands on once focus has moved).
- **Two apps that fit a name equally** ("Affinity" with Photo and Publisher
  installed) are not guessed: say the full name.
- **In Background mode an app you open stays behind the window in front.**
  Use Drive to have it come forward.

Switching desktops uses Control+Left and Control+Right, which macOS has on by
default (System Settings > Keyboard > Keyboard Shortcuts > Mission Control).
If you turned them off, "swipe left" presses a key that does nothing.

### Working in another app, and the confirmation before a send

Doing something in an app that is not in front takes Drive mode: in
Background mode an app you open stays behind the window in front, so the
model never sees it.

Typing a question into a chat app ends with Return in a message field, and
the safety gate asks before that Return every time (it cannot tell a send you
asked for from one you did not). The pill shows the line with **Cancel** and
**Now**. To answer it without touching the Mac, turn on

```toml
live_voice_confirm = true
```

and say "yes" or "go ahead" (Now), or "no" or "cancel" (Cancel), while the
pill is showing. It is off by default because it is one more way to approve
what the safety check stopped: anything the microphone hears as "yes" at that
moment counts.

### Closing a tab, a window or an app

Cmd+W and Cmd+Q always go through the confirmation pill, also with
confirmations switched off: closing can lose unsaved work, and the check
cannot see what a window holds. The pill shows the line (`press cmd+w`) with
**Cancel** and **Now** for the countdown set under Settings > Safety (a few
seconds), and an unanswered pill cancels. That is what "it only shows the
command" was.

Three ways to get the close:

- Press **Now**, or give yourself longer under Settings > Safety > Countdown.
- `live_voice_confirm = true`, then say "yes" while the pill shows.
- `live_spoken_close = true`: when you yourself say "close this tab", "quit
  ChatGPT" or "press command Q", your words are the confirmation and the key
  runs without the pill. Only for a close you spoke, word for word; one the
  model decides on still asks. Unsaved work in that tab or app is then
  closed on your word alone (macOS apps still show their own "Save changes?"
  sheet; a web form does not).

When a confirmation gets no answer, Freefall now says so and stops. Before,
the model went looking for another way to do what you had not confirmed.

### Settings added

```toml
live_quick = true        # requests that need no model run without one
live_memory_min = 30     # minutes a Live conversation is kept (memory only) after Live is switched off; 0 = never
live_delegate = "auto"   # may Live hand jobs to the planner? "auto": not on a model you host; "on"; "off"
live_voice_confirm = false  # a spoken "yes" or "no" answers the confirmation pill
live_spoken_close = false   # "close this tab" / "quit Safari" from you runs without the pill
```

### No planner hand-off on a model you host

On a hosted realtime model, Live can hand a long job to the planner with its
`task` tool. On your own server that planner would be the same model, writing
raw pixel coordinates instead of naming targets, and its clicks are not
checked against the front app's window. So with `live_delegate = "auto"` a
`local-omni` session has no `task` tool: Live does the steps itself with
`act`, a call at a time, seeing the screen between calls. `live_delegate =
"on"` gives the tool back.

### Worth trying on the server

Not tested here; each is a guess from how the calls are made.

- **Prefix caching.** The deployment in the setup guide has
  `enable_prefix_caching: false` on every stage. The system prompt, the tool
  list and the conversation so far are the same at the start of every call
  (about 1,900 tokens before the first word you say); with caching on for
  stage 0 the server would read only what is new. If vLLM-Omni accepts it for
  this model, it is the largest saving left.
- **Keep `--tool-call-parser hermes`.** Tool calls left in the text are still
  understood, but they stream as words first.

## 1. Probe the model server first

With the SSH tunnel from the handoff open (`127.0.0.1:18080` -> the model host):

```bash
python3 scripts/probe_server.py --url http://127.0.0.1:18080/v1 --model minicpm-o-4.5
```

It prints the config lines that fit what the server can do. The two answers
that matter: does the server **hear** (audio in a chat message), and does the
model make **tool calls** reliably.

## 2. Build the app from this branch

Needs macOS 14+, the Command Line Tools and Python 3.11+.

```bash
git clone https://github.com/chishiki37/Freefall-Mac && cd Freefall-Mac
make app          # builds, signs with a local identity, installs Freefall.app
```

Grant Screen & System Audio Recording, Accessibility and Microphone to
Freefall when asked.

## 3. Configure

`~/.config/freefall/config.toml` (use the lines the probe printed; this is the
shape):

```toml
provider = "openai-compatible:minicpm-o-4.5"   # push-to-talk planner, if you use it
decider = "local"
stt = "parakeet:v3"
stt_language = "en"

live_provider = "local-omni:minicpm-o-4.5"
local_omni_hears = "stt"        # "model" if the probe says the server hears
grounder = "minicpm:minicpm-o-4.5"

[base_urls]
openai-compatible = "http://127.0.0.1:18080/v1"
local-omni = "http://127.0.0.1:18080/v1"
minicpm = "http://127.0.0.1:18080/v1"
```

Then `freefall speech-model install parakeet:v3` and
`freefall doctor --stt parakeet:v3`.

The Mac app keeps its own Live model setting and has no picker entry for
`local-omni` yet. Set it once (untested; the app's bundle id is taken from its
test scripts):

```bash
defaults write ai.freefall.app liveProvider "local-omni:minicpm-o-4.5"
```

Because the server address is loopback (the tunnel), Live is allowed while the
voice stays on the Mac.

## 4. Try it

Start in Dry-run. Turn Live on, say "what app is in front?", then "scroll down".
Check that each proposed action is right before leaving Dry-run. Esc twice
stops everything.

## Known limits

- **One server, two jobs.** Live turns and click finding share the server.
  Run `llama-server` with `-np 2` or more so they do not evict each other's cache.
- **Base MiniCPM-o 4.5 is not a click model.** Expect poor click accuracy until
  the server runs a click fine-tune; accessibility lookups cover most targets
  meanwhile.
- **No zoom pass.** Echo's second, zoomed look needs native-resolution crops
  from the client and is not ported.
- **Turn based.** The model sees the newest screen with each spoken turn and
  after each action, not a continuous video.
- **A quick request is read word for word.** "Open Notes and type hello"
  opens Notes and types into whatever has focus there; the safety gate still
  asks before spaced text or Return goes somewhere it cannot name.
- **Websites open as links.** "Go to apple.com" opens the link in your default
  browser (a new tab), also right after "open Safari" when Safari is not the
  default. Typing into the address bar instead would need Return, which the
  gate asks about.
- **The window check needs the app's window rectangles.** They come with the
  accessibility answer. An app that gives none (or a client without
  accessibility) is not checked, as before. The Finder's desktop is not
  checked either.
- **`done` is the model's word.** A model that marks a request done after a
  wrong click is not asked to look again; say what is wrong and it sees the
  screen with your words.
- **Text replies.** The model's answer is shown, and read aloud only by the
  app's own voice.


## Names, and whose voice it is

Two things a speech model in front of the Live model gets wrong, and what
this branch does about each. All of it is in `~/.config/freefall/config.toml`.

**Names.** Parakeet writes the most common spelling of what it hears ("Lex
Friedman", "Anya Sorenson"), and the model that reads the transcript never
heard you.

```toml
names = ["Lex Fridman", "Fridman", "Anya Sorensen"]   # as you spell them
local_omni_hears = "both"                              # was "stt"
```

- `names`: words in a transcript that sound like a listed name are replaced
  by it before anything reads the transcript, the requests that need no model
  included. Qwen is also told the list. List a surname on its own too if you
  say it alone ("search Fridman"). It is cautious: a transcript garbled past
  recognition is not mended by a list.
- `local_omni_hears = "both"`: the transcript still drives everything, and
  the request's audio is sent to Qwen with it, with the instruction to go by
  what it hears and what is on screen for names. This is what handles names
  nobody listed. It costs some time per model call (the audio is encoded
  again on each step of the request). If the server refuses the audio,
  Freefall logs it and carries on with the transcript alone.
- A word said letter by letter ("L. E. X.") is joined into the word.

**The Mac's own sound.** A video's voice went into the microphone and was
run as your requests.

- Echo cancellation is on in the app: macOS takes what the Mac is playing
  out of the microphone signal. Switch it off, with no rebuild, if the
  microphone misbehaves:
  `defaults write ai.freefall.app echoCancellation -bool false` (then restart
  the app).
- `live_wake_word = "freefall"` (off by default): Live then acts only on what
  begins with the word ("Freefall, close this tab"; "hey Freefall ..." too).
  "Stop", and "yes"/"no" to a confirmation, need no wake word. Everything
  else is dropped before any model sees it; brain.log counts it as
  `ignored, no wake word`. Needs a transcript (`local_omni_hears` "stt" or
  "both").

## Answering a confirmation without the mouse

- **Tab** approves the confirmation that is showing (the same as clicking
  Now), **Esc** cancels. Tab counts only when you press it, with no modifier
  held, at least half a second after the pill appeared; a Tab Freefall types
  itself never counts. The app in front still receives the Tab (the listener
  cannot swallow keys), so focus may move by one field. Needs the input
  listener (Drive mode has it). Off:
  `defaults write ai.freefall.app confirmWithTab -bool false`.
- `live_voice_confirm = true`: say "yes" or "no" while it shows.
- `live_spoken_close = true`: "close this tab" / "quit Safari" said by you is
  the confirmation.

## Searching a site, and going round in circles

From a session where "Play Mr. Brightside in YouTube" clicked Chrome's own
"Tab search" button eight times:

- "play / find / search X on YouTube" opens YouTube's search link at once,
  with no model call; for "play", the model then picks the result to click.
- The model is told to search sites by link instead of hunting for a search
  field.
- A click that is followed by typing only lands on a text field, never on a
  button that shares the word.
- The same click/type/open lines a second time for one request are not run:
  the model is told so once, with the screen, and a second repeat ends the
  request ("I keep ending up in the same place").

## Learning each app without being told

`live_learn = true` (the default on this branch) turns on three things, all
kept on this Mac under `~/.freefall/learned/`:

- **The app's own menus.** The first time an app is in front, Freefall reads
  its menu bar (every command and its keys) and tells the model. A request
  that is a menu command by name ("zoom in", "new incognito window") runs as
  its shortcut with no model call. Commands that delete, send, close or quit
  are never run by name alone. Chrome and Electron apps are also asked to
  report what is in their page, so a page's own search field can be found.
- **A notebook** (`notebook.json`). After each request the model handled:
  what worked, and what did not before it ("the user said it was wrong" when
  your next words are "no, not that"). The notes that fit a new request in
  the same app ride along with it. What you type is not kept in the notes.
  "Remember that ..." saves your own words for the app in front (the same
  notes as `freefall notes`); "forget what you learned about Chrome" clears
  the notebook for it.
- **Examples** (`examples.jsonl`): one line per finished request, for the
  score and for fine-tuning. See [training/README.md](training/README.md):
  an experiment loop in the style of autoresearch that tunes for accuracy,
  precision and reply time, and a LoRA script for the Spark.

`live_learn = false` reads and writes none of it. None of it is read by the
safety check.

`training/catalog.jsonl` is a generated set of about 5,300 requests across
40 common apps for that score and for fine-tuning; `check_catalog.py`
compares its keys with the menus read from your own apps.

`live_collect = true` saves labelled screens for the click model while Live
is on (off by default; see training/README.md, "The click model").

## Buttons it could not find, and an app that did not quit

From a session with Chrome, ChatGPT, Claude, Kimi and Grok Bot:

- The model is told the names the app in front gives its controls, those
  that share a word with the request first, so "the update button" becomes
  the control's own name ("Kimi 3.2.35 update ready") instead of a guess.
- "Settings", "Home", "Plugins" and the like are things inside most apps:
  a click on one is no longer refused as "an app on this Mac".
- After cmd+q Freefall checks that the app is gone. When the same app is
  still in front (Chrome's "press again to quit"), it presses once more;
  when it is open even then, it says so and looks at what the app is asking
  instead of reporting "Quit".

## Guides for particular apps and jobs

`src/freefall/live/guides.py`: a few lines of how-to for recording the
screen, Messages and Telegram (reading, searching, contact details,
sending, attachments, reactions, pinning, muting), given to the model only
when the app is in front or the request names it. "Record my screen" opens
the recording bar and the model finishes from the guide; "stop recording"
is Control+Cmd+Esc with no model call. See SETUP.md, "Things to say".

## A search after "go to a site", and things said but not done

- "Go to YouTube and search for X" is one search on YouTube, opened by its
  link in one tab (also Amazon, Wikipedia, Reddit, GitHub, eBay, Bing,
  DuckDuckGo, Google). A bare "search for X" within five minutes of Freefall
  opening such a site, with the browser in front, is a search there. Google
  is used when Google or the web is named, or no site is involved.
- A reply that reports an action as done ("Recording started.") when no
  action ran in that request is not passed on: the model is asked once for
  the action itself. "Start recording this session" now opens the recording
  bar.

## Noise read as words, and a Whisper server's vocabulary

- With music playing, a recognizer wrote "She", "Sheep." and "Okay." and the
  model acted on them. A turn that is one stray word, or what recognizers
  write for no speech ("Thank you.", "you"), now reaches no model, unless it
  answers a confirmation or is a command Freefall knows ("Refresh", "Next").
- `names` are sent to a `whisper-local` server as its prompt, so it writes
  "Claude" and not "Cloud". See SETUP.md for a larger speech model on
  another machine.

## YouTube and other sites, however they are named

- "In YouTube search for X", "search in YouTube for X", "YouTube search X",
  "search for X in YouTube" all open YouTube's results for X (the same for
  Google, Amazon, Wikipedia, Reddit, GitHub, eBay, Bing, DuckDuckGo).
- The site the browser is on is read from its address bar, so a bare
  "search for X" on a YouTube page searches YouTube even when you went
  there yourself. The model is told the site too.
- "Go to the Fireship YouTube channel" opens a channels-only search and the
  model clicks the channel.
- "done" from the model is not taken when its call is only a click on
  something the request never named (Chrome's profile picker): it looks
  again and goes on.
- A request Freefall starts itself ("record my screen") now carries its
  guide to the model's first look. "Yeah." after a question from Freefall is
  an answer, not noise.

## Getting past the search page

- A request whose beginning can be read is begun without the model, and the
  model goes on from the screen that leaves ("go to the Fireship YouTube
  channel and play the first video": the channel search is opened, the model
  clicks the channel and the video).
- A name on a page is no longer matched to the browser tab that carries the
  page's title ("Fireship" went to the tab "Fireship - YouTube"). A tab is
  the target when the request says "tab" or gives its whole name.
- A YouTube guide (search by link, channels, playing a video, its keys) is
  told when the browser is on YouTube or the request names it.
