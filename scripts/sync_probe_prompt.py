#!/usr/bin/env python3
"""Write Freefall's current Live prompt and tools into scripts/probe_server.py.

probe_server.py runs alone, with no Freefall beside it (it is copied to model
servers), so it carries a copy of what local-omni Live sends. Run this after
changing the Live prompt, the tool list or local_omni.ACT_NOW:

    .venv/bin/python scripts/sync_probe_prompt.py

tests/test_live_quick.py fails while the copy and the code differ.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / "scripts" / "probe_server.py"
START = "_LIVE = json.loads(\n"
END = 'SYSTEM, TOOLS = _LIVE["prompt"], _LIVE["tools"]\n'


def current() -> dict:
    """What local-omni Live sends on macOS: the system prompt and the tools."""
    sys.path.insert(0, str(ROOT / "src"))
    from freefall.live.agent import TOOLS, live_prompt
    from freefall.live.local_omni import ACT_NOW, DONE_PARAM, FEW_WORDS

    tools = [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": json.loads(json.dumps(t.parameters)),
            },
        }
        for t in TOOLS
    ]
    tools[0]["function"]["parameters"]["properties"]["done"] = DONE_PARAM
    system = live_prompt("macos").replace(FEW_WORDS, "Never read out coordinates.")
    return {"prompt": system + ACT_NOW.replace("MOD", "cmd"), "tools": tools}


def main() -> int:
    text = PROBE.read_text(encoding="utf-8")
    start, end = text.index(START), text.index(END)
    blob = json.dumps(current(), indent=1, ensure_ascii=False)
    if '"""' in blob or blob.endswith('"'):
        raise SystemExit('the prompt contains """ and cannot be written as a raw string')
    PROBE.write_text(text[:start] + START + '    r"""' + blob + '"""\n)\n' + text[end:], encoding="utf-8")
    print(f"wrote the Live prompt and {len(current()['tools'])} tools into {PROBE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
