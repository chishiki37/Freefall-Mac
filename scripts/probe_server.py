#!/usr/bin/env python3
"""Ask a self-hosted model server what it can do for Freefall's local Live mode.

    python3 probe_server.py --url http://127.0.0.1:18080/v1 --model minicpm-o-4.5

Python 3.9+, no packages. Run it on the Mac through the SSH tunnel, or on the
model host against its own port. It sends a made-up test picture (a red square
on grey) and, for the hearing test, a spoken phrase: on a Mac it makes one with
`say`; elsewhere pass --audio some.wav (16-bit mono) and --phrase "what it says".

It checks, and ends with the config lines that fit:
  1. the server answers, and what it reports about itself
  2. vision + Echo's click format under a llama.cpp grammar
  3. which coordinate space a plain "click X Y" answer uses
  4. tool calls (Live mode drives the model with them)
  5. hearing: audio in a chat message
  6. LoRA adapters, and whether a repeated screen is read from cache
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib

W, H = 1280, 800
BOX = (880, 520, 1000, 600)  # red square: x0, y0, x1, y1
GRAMMAR = 'root ::= "none" | [0-9]{3} " " [0-9]{3}'
# Freefall's own Live prompt (macOS) and tool list, copied from the mac-local branch
# (live/agent.py live_prompt + TOOLS, live/local_omni.py ACT_NOW and the `done` flag),
# so the score reflects what the app really sends. tests/test_live_quick.py fails when
# this copy and the code differ; scripts/sync_probe_prompt.py writes it again.
_LIVE = json.loads(
    r"""{
 "prompt": "You are Freefall, a voice and screen assistant on the user's Mac. You hear the user live and see their screen as a video (about one frame per second; the newest frame is the current screen).\n\nAct with tools as soon as the request is clear, even mid-sentence; harmless steps need no permission. Never read out coordinates.\n\nTools:\n- act(lines): run Freefall command lines in order, one per item. Put every step you can already foresee into one call (up to 12 lines), not one step per call:\n    click @\"target\"    double @\"target\"    click @\"target\" right    move @\"target\"\n    drag @\"from\" @\"to\"    scroll @\"target\" 0 600    (down about 600 pixels; 0 -600 is up; @\"page\" scrolls the window)\n    type \"text\"        press enter         press cmd+a       wait 300\n    open \"Safari\"      open \"Downloads\"    open \"https://example.com\"\n  @\"target\" is a short description of a visible element (\"search field\", \"Search button\", \"second result\"); Freefall locates it. A ref from find (@t1) also works. Never write pixel coordinates.\n  open \"Name\" opens an app or folder, or switches to an app that is already open; open \"https://...\" opens a web page.\n  To fill a field: click @\"the field\", then type \"text\", then press enter if it should submit.\n- find(target): check whether an element exists and where; returns a ref like t1.\n- check(question): yes/no question about the current screen, answered by a fast verifier. Use it to confirm an outcome instead of guessing.\n- say(text): show a short message on screen (for things the user must read).\n- draw(lines): draw on the user's screen to show where, never acting, one line per item:\n    circle @\"target\" 30    step 1 @\"target\" \"Type here\"    label @\"target\" \"This one\"    arrow 40 40 @\"target\"\n    answer \"a written answer with details\"    clear\n  @\"target\" becomes the target's centre. Drawings fade after a few seconds; Esc clears them.\n- task(op, text): op \"delegate\" hands long or multi-app jobs to the planner (it works while you keep talking; you get a note when it ends), \"add\" notes a task for later, \"status\" lists tasks, \"stop\" stops the delegated job.\n\nHow to do things on this Mac:\n- Apps, folders and websites: open \"Name\" or open \"https://site\". Any app on this Mac opens by its name or a short form of it (open \"Chrome\", open \"VS Code\", open \"Settings\"); open \"Finder\" shows a Finder window; a folder opens by its path (open \"~/Downloads\", open \"/Applications\"). Do not go through the Dock or Launchpad. Only if Freefall answers that it cannot find the app: press cmd+space, wait 500, type \"name\", wait 800, press enter (Spotlight; Drive mode only).\n- An app is opened with open \"Name\" and quit with open \"Name\" then press cmd+q, whatever is on screen. Never click something in the window in front for that (in a browser, \"the ChatGPT app\" is not the Google apps button or a web page). If Freefall answers that the app is not on this Mac, say so.\n- Closing: press cmd+w closes the tab or window in front, press cmd+q quits the app in front. Freefall asks the user to confirm either one; if the result says \"not confirmed\", do not try again or another way: tell the user it is waiting for their OK. A window's own buttons are at its top LEFT on a Mac (red closes, yellow minimizes, green fills the screen), never at the top right.\n- Desktops (Spaces), in Drive mode: press control+right for the desktop on the right (what a swipe left shows), control+left for the one on the left, control+up for Mission Control, control+down for the windows of this app. cmd+tab goes to the last app, cmd+option+escape opens Force Quit, control+cmd+q locks the screen.\n- Web search: open \"https://www.google.com/search?q=two%20words\" (spaces as %20). On YouTube: open \"https://www.youtube.com/results?search_query=two%20words\".\n- Use a key instead of a click when nothing has to be found: cmd+t new tab, cmd+w close tab or window, cmd+shift+t reopen a tab, cmd+r reload, cmd+[ back, cmd+] forward, cmd+n new window or document, cmd+s save, cmd+z undo, cmd+shift+z redo, cmd+c copy, cmd+x cut, cmd+v paste, cmd+a select all, cmd+f find, cmd+= zoom in, cmd+- zoom out, cmd+, the app's settings, cmd+q quit, cmd+h hide, cmd+m minimize, control+cmd+f full screen, cmd+up top of the page, cmd+down bottom, cmd+shift+3 screenshot, cmd+delete move the selected file to the Trash, space Quick Look, escape closes a menu or dialog, volumeup, volumedown, mute.\n- Typing: click the field by its name first, then type. Freefall asks the user before Enter or text with spaces goes somewhere it cannot name, so do not move focus with cmd+l, cmd+f or tab before typing.\n- Menu items: press the item's shortcut. With none, press cmd+shift+/, type the item's name, press down, press enter. Do not click the menu bar.\n- Settings of the Mac: open \"System Settings\", then click the pane's name. Files: open the folder by its path, then double a file to open it; in the Finder cmd+shift+n makes a folder, cmd+i shows info, cmd+shift+g goes to a path, cmd+delete moves the selection to the Trash.\n\nIf a tool fails, fix it or tell the user in a few words. If the user corrects you, follow the correction. Spelled letters (\"J E V\") mean that exact word.\n\nThis connection is turn based: you get one screenshot per turn, and a reply without a tool call ends your turn (nothing happens until the user speaks again). So:\n- When the user asks for something to be done, call act in the same reply. Never answer \"I will ...\" without the call.\n- Put the whole request into one act call when you can foresee its steps. Add \"done\": true when those lines finish the request and you do not need to see the result. Leave done out when you must look at the screen before the next step: you then get the new screen and go on with the remaining steps.\n- Never look for a target (@\"...\") in the same call after a line that loads a page or opens a window (open, enter in an address or search field, a click on a link). End the call there, without done: you get the new screen and look for the target on it.\n- When the user asks a question or wants something explained, answer it properly, with the detail a helpful person would give: several sentences are fine, and the reply is shown in full. Only the remark that goes with an action (\"Opening Safari.\") stays to a few words.\n- To do something in another app (\"ask ChatGPT ...\", \"play ... in Spotify\", \"write ... in Notes\"): first call is only open \"App\". On the screen you get next, click the control you need by the words it shows (a message field by its placeholder, such as @\"Ask anything\", or @\"message field\"), then type, then press enter if it should send. Do not look for the other app inside the window that was in front.\n- To search a website, open its search link instead of looking for its search field: open \"https://www.youtube.com/results?search_query=mr+brightside\" for YouTube, open \"https://www.google.com/search?q=...\" for the web (words joined with +). \"Play X\" (a song, a video) with YouTube on screen, or \"on YouTube\": that link, with nothing after it in the call; on the results you get next, click the first video by the title it shows.\n- \"Go to YouTube and search for X\" is one thing: the search link of that site, in one open, not the site and then a second search. A search with no site named, right after going to a site, is a search on that site. Google is for a search that names Google or the web, or when no site is involved.\n- Never say something is done (\"Recording started.\", \"Sent.\") unless an act call of yours did it in this request.\n- Never send the same lines twice for one request. If the screen after your action is not what you wanted, that way does not work here: use another (a link, a keyboard shortcut, a different target), or say what is in the way.\n- The user's words come from speech recognition. Read a misheard name as the closest app, site or control on screen (\"saffari\" is Safari, \"you tube\" is YouTube). Words that make no request (\"Speed I think.\", \"Ha ha ha.\") are not one: do nothing, or ask what was meant. Never make up a web address: open a site only when the user named it.\n- \"it\", \"that\", \"there\", \"again\", \"the other one\" and \"go back\" refer to earlier turns of this conversation: read them before you answer.\n- A question about the screen needs no tool: look at the screenshot and answer what was asked, specifically (names, numbers and text as they appear).\n\nExamples (what the user says -> the arguments of your act call):\n\"open safari and go to apple dot com\" -> {\"lines\": [\"open \\\"Safari\\\"\", \"open \\\"https://apple.com\\\"\"], \"done\": true}\n\"search for flights to tokyo\" -> {\"lines\": [\"open \\\"https://www.google.com/search?q=flights%20to%20tokyo\\\"\"], \"done\": true}\n\"close this tab and reload the next one\" -> {\"lines\": [\"press cmd+w\", \"press cmd+r\"], \"done\": true}\n\"click the search box, type weather in paris and hit enter\" -> {\"lines\": [\"click @\\\"search field\\\"\", \"type \\\"weather in Paris\\\"\", \"press enter\"], \"done\": true}\n\"ask chat gpt what the capital of peru is\" -> {\"lines\": [\"open \\\"ChatGPT\\\"\"]}   (no done: you must see its window) and then, on the next screen -> {\"lines\": [\"click @\\\"message field\\\"\", \"type \\\"What is the capital of Peru?\\\"\", \"press enter\"], \"done\": true}\n\"go to youtube and play the first video\" -> {\"lines\": [\"open \\\"https://www.youtube.com\\\"\"]}   (no done: the page has to load before you can name the video)",
 "tools": [
  {
   "type": "function",
   "function": {
    "name": "act",
    "description": "Run Freefall command lines in order (click @\"target\", type \"text\", press KEY, open \"App or https link\", scroll, drag, wait). Put all the steps of a request in one call. Use @\"description\" or a find ref instead of coordinates.",
    "parameters": {
     "type": "object",
     "properties": {
      "lines": {
       "type": "array",
       "items": {
        "type": "string"
       },
       "description": "One command per item, at most 12 per call."
      },
      "done": {
       "type": "boolean",
       "description": "true when these lines finish everything the user asked for and you do not need to see the result."
      }
     },
     "required": [
      "lines"
     ]
    }
   }
  },
  {
   "type": "function",
   "function": {
    "name": "find",
    "description": "Locate a visible UI element by description. Returns a ref (t1, t2...) for act, or found=false.",
    "parameters": {
     "type": "object",
     "properties": {
      "target": {
       "type": "string"
      }
     },
     "required": [
      "target"
     ]
    }
   }
  },
  {
   "type": "function",
   "function": {
    "name": "check",
    "description": "Ask a fast verifier a yes/no question about the current screen, e.g. 'Does the result list show Jev?'.",
    "parameters": {
     "type": "object",
     "properties": {
      "question": {
       "type": "string"
      }
     },
     "required": [
      "question"
     ]
    }
   }
  },
  {
   "type": "function",
   "function": {
    "name": "say",
    "description": "Show a short message to the user on screen.",
    "parameters": {
     "type": "object",
     "properties": {
      "text": {
       "type": "string"
      }
     },
     "required": [
      "text"
     ]
    }
   }
  },
  {
   "type": "function",
   "function": {
    "name": "draw",
    "description": "Draw on the user's screen to show where (circle, arrow, step badge, label, answer card, clear). Never acts. Use @\"description\" for a place.",
    "parameters": {
     "type": "object",
     "properties": {
      "lines": {
       "type": "array",
       "items": {
        "type": "string"
       },
       "description": "One draw line per item."
      }
     },
     "required": [
      "lines"
     ]
    }
   }
  },
  {
   "type": "function",
   "function": {
    "name": "task",
    "description": "Task list and delegation. op: delegate (planner runs a long job in the background), add, status, stop.",
    "parameters": {
     "type": "object",
     "properties": {
      "op": {
       "type": "string",
       "enum": [
        "delegate",
        "add",
        "status",
        "stop"
       ]
      },
      "text": {
       "type": "string"
      }
     },
     "required": [
      "op"
     ]
    }
   }
  }
 ]
}"""
)
SYSTEM, TOOLS = _LIVE["prompt"], _LIVE["tools"]
# A command line Freefall's act tool can run (a light check, not the full parser).
LINE = re.compile(
    r'^(?:(?:click|double|right|move|hover) @(?:"[^"]+"|t\d+)(?: right)?'
    r'|drag @(?:"[^"]+"|t\d+) @(?:"[^"]+"|t\d+)'
    r'|scroll(?: @(?:"[^"]+"|t\d+))? -?\d+ -?\d+'
    r'|type "(?:[^"\\]|\\.)*"'
    r"|press [a-z0-9+_=,.`\[\]/-]+"
    r'|open "?[^"]+"?'
    r"|wait \d+)$"
)


def png() -> bytes:
    """A 1280x800 grey picture with one red square, written without any image library."""
    row_grey = bytes([200, 200, 200]) * W
    row_box = bytearray(row_grey)
    row_box[BOX[0] * 3 : BOX[2] * 3] = bytes([220, 30, 30]) * (BOX[2] - BOX[0])
    raw = b"".join(b"\x00" + (bytes(row_box) if BOX[1] <= y < BOX[3] else row_grey) for y in range(H))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png()).decode()}}


class Server:
    def __init__(self, url, model, key, timeout):
        self.url, self.model, self.key, self.timeout = url.rstrip("/"), model, key, timeout
        self.root = self.url[:-3] if self.url.endswith("/v1") else self.url

    def _open(self, url, body=None):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, {"error": e.read(400).decode("utf-8", "replace")}

    def get(self, path, root=False):
        try:
            return self._open((self.root if root else self.url) + path)
        except Exception as exc:
            return 0, {"error": repr(exc)}

    def chat(self, messages, **extra):
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 200,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        body.update(extra)
        t0 = time.perf_counter()
        try:
            status, data = self._open(self.url + "/chat/completions", body)
        except Exception as exc:
            status, data = 0, {"error": repr(exc)}
        ms = round((time.perf_counter() - t0) * 1000)
        msg = ((data.get("choices") or [{}])[0].get("message") or {}) if status == 200 else {}
        return status, msg, data, ms


def in_box(x, y, slack=8):
    return BOX[0] - slack <= x <= BOX[2] + slack and BOX[1] - slack <= y <= BOX[3] + slack


def spoken_wav(phrase):
    """A 16 kHz mono WAV of the phrase, made with macOS `say`; None elsewhere."""
    if sys.platform != "darwin":
        return None
    tmp = tempfile.mkdtemp(prefix="probe-")
    aiff, wav = os.path.join(tmp, "p.aiff"), os.path.join(tmp, "p.wav")
    try:
        subprocess.run(["say", "-o", aiff, phrase], check=True, capture_output=True, timeout=30)
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav],
            check=True,
            capture_output=True,
            timeout=30,
        )
        with open(wav, "rb") as f:
            return f.read()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="base URL ending in /v1")
    ap.add_argument("--model", default="", help="model id on the server")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--audio", default="", help="a WAV file to use for the hearing test")
    ap.add_argument("--phrase", default="open the calculator and add two and two")
    ap.add_argument("--timeout", type=float, default=120)
    args = ap.parse_args()
    s = Server(args.url, args.model, args.api_key, args.timeout)
    out = {}

    print("1. Server")
    status, models = s.get("/models")
    ids = [m.get("id") for m in models.get("data", [])] if status == 200 else []
    print(f"   /v1/models: {status} {ids or models.get('error', '')}")
    if status != 200:
        sys.exit("   The server did not answer. Check the URL and the tunnel.")
    if not s.model and ids:
        s.model = ids[0]
    status, props = s.get("/props", root=True)
    if status == 200:
        print(
            f"   llama.cpp /props: modalities={props.get('modalities')}  slots={props.get('total_slots')}"
            f"  build={props.get('build_info', '?')}"
        )
        out["modalities"] = props.get("modalities")
    else:
        print("   no /props (not llama.cpp, or it is hidden)")
    status, msg, _, ms = s.chat([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=10)
    print(f"   text reply: {status} {msg.get('content', '')!r} in {ms} ms")

    print("\n2. Vision and Echo's click format (grammar, 000-999 grid)")
    ask = [{"role": "user", "content": [IMAGE, {"type": "text", "text": "Click point for: the red square"}]}]
    status, msg, data, cold = s.chat(ask, grammar=GRAMMAR, max_tokens=12, cache_prompt=True)
    text = msg.get("content") or ""
    out["grammar"] = status == 200
    m = re.fullmatch(r"\s*(\d{3}) (\d{3})\s*", text)
    if status != 200:
        print(f"   refused ({status}): {str(data.get('error'))[:160]}")
    elif m:
        x, y = (int(m.group(1)) + 0.5) / 1000 * W, (int(m.group(2)) + 0.5) / 1000 * H
        out["echo_click"] = in_box(x, y)
        print(
            f"   answer {text!r} -> pixel ({x:.0f}, {y:.0f}); the square is {BOX}: "
            f"{'HIT' if out['echo_click'] else 'MISS'}  ({cold} ms)"
        )
    else:
        print(f"   answer {text!r}: not a point  ({cold} ms)")
    _, _, _, warm = s.chat(ask, grammar=GRAMMAR, max_tokens=12, cache_prompt=True)
    out["cache"] = (cold, warm)
    print(f"   same screen again: {warm} ms (first time {cold} ms)")

    print("\n3. Coordinate space of a plain answer")
    plain = (
        "Click the center of: the red square.\n"
        f"Reply with exactly one line `click X Y` in screenshot pixels (the screenshot is {W}x{H}), "
        'or `say "not found"` if it is not visible.'
    )
    grounding = [
        {"role": "system", "content": "You are a GUI grounding model. Output one command line only."},
        {"role": "user", "content": [IMAGE, {"type": "text", "text": plain}]},
    ]
    status, msg, _, ms = s.chat(grounding, max_tokens=30)
    text = msg.get("content") or ""
    m = re.search(r"(\d{1,4})\D+(\d{1,4})", text)
    if m:
        x, y = int(m.group(1)), int(m.group(2))
        as_pixels, as_grid = in_box(x, y), in_box(x / 1000 * W, y / 1000 * H)
        out["space"] = "pixels" if as_pixels and not as_grid else "norm1000" if as_grid and not as_pixels else "unclear"
        print(f"   answer {text.strip()!r}: fits pixels={as_pixels}, fits 0-1000 grid={as_grid} -> {out['space']}")
    else:
        out["space"] = "unclear"
        print(f"   answer {text.strip()!r}: no two numbers ({status})")

    print("\n4. Tool calls (Freefall's real Live prompt and tools)")
    asks = [
        ("Click the red square.", {"act"}),
        ("Type hello world.", {"act"}),
        ("Scroll down a bit.", {"act"}),
        ("Is there a red square on screen? Check.", {"find", "check"}),
        ("Press command T.", {"act"}),
        ("Open Safari.", {"act", "task"}),
        ("Double click the red square, then press enter.", {"act"}),
        ("Select all the text and copy it.", {"act"}),
    ]
    called = valid = 0
    for said, want in asks:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "text", "text": said}, IMAGE]},
        ]
        status, msg, data, ms = s.chat(messages, tools=TOOLS, tool_choice="auto", max_tokens=200)
        found = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            found.append((fn.get("name"), fn.get("arguments")))
        for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", msg.get("content") or "", re.S):
            try:
                obj = json.loads(m.group(1))
                found.append((obj.get("name"), obj.get("arguments")))
            except ValueError:
                pass
        if not found:
            shown = (msg.get("content") or str(data.get("error")))[:70]
            print(f"   {said:46} -> no call: {shown!r}  {ms} ms")
            continue
        name, raw = found[0]
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except ValueError:
            arguments = {}
        right_tool = name in want
        called += right_tool
        lines = arguments.get("lines") if isinstance(arguments, dict) else None
        runnable = right_tool and (
            name != "act"
            or (isinstance(lines, list) and bool(lines) and all(LINE.match(str(x).strip()) for x in lines))
        )
        valid += runnable
        verdict = "ok" if runnable else "wrong tool" if not right_tool else "lines Freefall cannot run"
        print(f"   {said:46} -> {name} {json.dumps(arguments)[:80]}  [{verdict}]  {ms} ms")
    out["tools"], out["tools_total"] = valid, len(asks)
    print(f"   {called}/{len(asks)} called the right tool; {valid}/{len(asks)} were runnable as written")

    print("\n5. Hearing (audio inside a chat message)")
    wav = None
    if args.audio:
        with open(args.audio, "rb") as f:
            wav = f.read()
    else:
        wav = spoken_wav(args.phrase)
    if wav is None:
        out["hears"] = None
        print('   skipped: no audio. On a Mac this is automatic; elsewhere pass --audio file.wav --phrase "..."')
    else:
        part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}}
        messages = [
            {
                "role": "user",
                "content": [part, {"type": "text", "text": "Write down exactly what was said in the audio."}],
            }
        ]
        status, msg, data, ms = s.chat(messages, max_tokens=60)
        text = (msg.get("content") or "").lower()
        words = [w for w in re.findall(r"[a-z]+", args.phrase.lower()) if len(w) > 2]
        got = sum(w in text for w in words)
        out["hears"] = status == 200 and got >= max(2, len(words) * 2 // 3)
        detail = text[:100] if status == 200 else str(data.get("error"))[:160]
        print(
            f"   {status}: {detail!r}  ({got}/{len(words)} words heard, {ms} ms) -> {'HEARS' if out['hears'] else 'does not hear'}"
        )

    print("\n6. LoRA adapters")
    status, adapters = s.get("/lora-adapters", root=True)
    print(f"   /lora-adapters: {status} {adapters if status == 200 else ''}")

    print("\n== What to put in ~/.config/freefall/config.toml ==")
    model = s.model or "<model id>"
    lines = [f'live_provider = "local-omni:{model}"', f'grounder = "minicpm:{model}"', 'stt = "parakeet:v3"']
    if out.get("hears"):
        lines.append('local_omni_hears = "model"   # the server hears the audio itself')
    else:
        why = "hearing was not tested" if out.get("hears") is None else "the server did not hear the test phrase"
        lines.append(f'local_omni_hears = "stt"     # {why}: transcribe on the Mac')
    lines += ["", "[base_urls]", f'local-omni = "{s.url}"', f'minicpm = "{s.url}"']
    print("\n".join("   " + line for line in lines))
    notes = []
    if out.get("tools", 0) < out.get("tools_total", 8) - 1:
        notes.append(
            f"Tool calls were runnable {out.get('tools', 0)}/{out.get('tools_total', 8)} times: too unreliable to drive Live. Check the server runs "
            "with --jinja, or serve a larger model as the Live model and keep this one as the grounder."
        )
    if out.get("echo_click") is False:
        notes.append(
            "The click answer missed the square: expected from the base model, which was never trained on this "
            "prompt. A click fine-tune (Echo Vision 1 or your own) is what fixes it."
        )
    if not out.get("grammar"):
        notes.append("The server refused the grammar field: the minicpm grounder will fall back to free text.")
    if out.get("space") in ("pixels", "norm1000"):
        notes.append(
            f'As a push-to-talk planner this model writes {out["space"]}: set coordinate_space = "{out["space"]}".'
        )
    cold, warm = out.get("cache", (0, 0))
    if cold and warm > cold * 0.7:
        notes.append("A repeated screen was not faster: prompt caching may be off (llama-server caches by default).")
    for n in notes:
        print("   - " + n)
    print("\nSend this whole output back.")


if __name__ == "__main__":
    main()
