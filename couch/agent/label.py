import json
import re
import subprocess
from pathlib import Path

BRIDGE = Path.home() / ".claude" / "skills" / "codex" / "bridge.py"
PY = "C:/Program Files/Python310/python.exe"


def ask(image, prompt, model="gpt-6-luna", effort="low", tag="label", timeout=5, max_weekly=97):
    cmd = [PY, str(BRIDGE), "ask", "--model", model, "--effort", effort, "--max-weekly", str(max_weekly), "--no-web", "--tag", tag, "--timeout", str(timeout), "--image", str(image), "--prompt", prompt]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"\[full answer: (.*?)\]", r.stdout)
    txt = open(m.group(1).strip(), encoding="utf-8").read() if m else r.stdout
    j = re.search(r"[\[{].*[\]}]", txt, re.S)
    try:
        return json.loads(j.group()) if j else None
    except json.JSONDecodeError:
        return None

