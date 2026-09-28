import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

BRIDGE = Path.home() / ".claude" / "skills" / "codex" / "bridge.py"
PY = "C:/Program Files/Python310/python.exe"
YNU = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["yes", "no", "unsure"]}}, "required": ["answer"], "additionalProperties": False}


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


def pair(frames, points, captions, scale=2):
    out = []
    for im, p, c in zip(frames, points, captions):
        im = cv2.resize(im, (im.shape[1] * scale, im.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
        if p is not None:
            cv2.circle(im, (int(scale * p[0]), int(scale * (p[1] - 10))), 18 * scale, (255, 255, 0), 2 * scale)
        for col, w in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(im, c, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, w, cv2.LINE_AA)
        out += [im, np.full((im.shape[0], 8, 3), 255, np.uint8)]
    return np.concatenate(out[:-1], 1)


def verify(s2, image, first, second, key=None, tries=2):
    def one(q, k):
        for _ in range(tries):
            a = s2.ask(q, [image], schema=YNU, key=k, scale=1).result()
            if isinstance(a, dict) and a.get("answer") in ("yes", "no", "unsure"):
                return a["answer"]
        return None
    a = one(first, f"{key}:1")
    return [a] if a != "yes" else [a, one(second, f"{key}:2")]
