"""One question to a language model, with pictures, answered as JSON. Used between plays, never during one."""
import base64
import io
import json
import os
import re
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

ROOM = tempfile.mkdtemp(prefix="reflex_mind_")
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))} | {
    "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}


def jpeg(rgb):
    f = io.BytesIO()
    Image.fromarray(np.asarray(rgb)).save(f, "JPEG", quality=90)
    return base64.b64encode(f.getvalue()).decode()


def ask(system, parts, model="claude-sonnet-5-6", effort="low", seconds=120, tries=3):
    """parts: strings and pictures (uint8 arrays) in order. -> what the answer's JSON says, and the dollars it cost"""
    content = [{"type": "text", "text": p} if isinstance(p, str) else
               {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg(p)}} for p in parts]
    message = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
    command = ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--safe-mode", "--tools", "",
               "--strict-mcp-config", "--no-session-persistence", "--model", model, "--effort", effort, "--system-prompt", system]
    dollars, trouble = 0.0, ""
    for k in range(tries):
        try:
            out = subprocess.run(command, input=message, cwd=ROOM, env=ENV, capture_output=True, text=True, timeout=seconds).stdout
            last = [json.loads(x) for x in out.splitlines() if x.startswith("{")][-1]
            dollars += float(last.get("total_cost_usd") or 0)
            text = last.get("result") or ""
            found = re.search(r"[\[{].*[\]}]", text, re.S)
            return json.loads(found.group(0)), dollars
        except (subprocess.TimeoutExpired, json.JSONDecodeError, AttributeError, IndexError) as e:
            trouble = repr(e)[:300]
            time.sleep(2 * k + 1)
    raise RuntimeError(f"no answer: {trouble}")
