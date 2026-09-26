import json
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BRIDGE = Path.home() / ".claude" / "skills" / "codex" / "bridge.py"
PY = "C:/Program Files/Python310/python.exe"
FLAGS = ("The image is a grid of {n} numbered frames ({cols} per row, the number is written above each frame) from the video game Super Mario 64, "
         "Bob-omb Battlefield. For EVERY frame answer these yes/no questions: visible = {text} is visible{extra}. Answer with JSON only: a list of {n} "
         "objects with keys frame (1-{n}), visible (bool){keys}. Be strict: true only when you actually see it.")
BOX = ("This is one {w}x{h} frame from Super Mario 64. Give the bounding box of {text} as JSON only: {{\"box\": [x1, y1, x2, y2]}} in pixels of this image, "
       "or {{\"box\": null}} if it is not visible.")


def sheet(frames, cols=4, bar=16):
    h, w = frames[0].shape[:2]
    rows = (len(frames) + cols - 1) // cols
    img = Image.new("RGB", (cols * w, rows * (h + bar)), (0, 0, 0))
    d = ImageDraw.Draw(img)
    for k, f in enumerate(frames):
        x, y = (k % cols) * w, (k // cols) * (h + bar)
        img.paste(Image.fromarray(f), (x, y + bar))
        d.text((x + 4, y + 2), f"#{k + 1}", fill=(255, 255, 0))
    return img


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


class CodexLabels:
    def __init__(self, path, text, extras=(), per=16, cols=4, workers=6, model="gpt-6-luna", scale=2):
        self.path, self.text, self.extras, self.per, self.cols, self.workers, self.model, self.scale = Path(path), text, tuple(extras), per, cols, workers, model, scale
        self.all = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.cache = self.all.setdefault("codex:" + text + "|" + ",".join(e for e, _ in self.extras), {})
        self.dir = Path(tempfile.mkdtemp(prefix="label_"))
        self.calls = self.failed = 0

    def flags(self, k, frames):
        img = self.dir / f"s{k}.png"
        sheet(frames, self.cols).save(img)
        extra = "".join(f", {e} = {q}" for e, q in self.extras)
        keys = "".join(f", {e} (bool)" for e, _ in self.extras)
        ans = ask(img, FLAGS.format(n=len(frames), cols=self.cols, text=self.text, extra=extra, keys=keys), model=self.model, tag=f"flags{k}")
        out = [None] * len(frames)
        if isinstance(ans, list):
            for o in ans:
                try:
                    i = int(o.get("frame", 0)) - 1
                except (TypeError, ValueError, AttributeError):
                    continue
                if 0 <= i < len(frames):
                    out[i] = {"visible": bool(o.get("visible"))} | {e: bool(o.get(e)) for e, _ in self.extras}
        return out

    def box(self, k, frame):
        h, w = frame.shape[:2]
        img = self.dir / f"b{k}.png"
        Image.fromarray(frame).resize((w * self.scale, h * self.scale), Image.NEAREST).save(img)
        ans = ask(img, BOX.format(w=w * self.scale, h=h * self.scale, text=self.text), model=self.model, tag=f"box{k}")
        b = ans.get("box") if isinstance(ans, dict) else None
        if not b or len(b) != 4:
            return None
        x1, y1, x2, y2 = (float(v) / self.scale for v in b)
        return (max(0, min(x1, w)), max(0, min(y1, h)), max(0, min(x2, w)), max(0, min(y2, h)))

    def __call__(self, frames, picks, key):
        todo = [i for i, p in enumerate(picks) if key(p) not in self.cache]
        t0 = time.time()
        chunks = [todo[s:s + self.per] for s in range(0, len(todo), self.per)]
        with ThreadPoolExecutor(self.workers) as ex:
            res = list(ex.map(lambda kc: self.flags(kc[0], frames[kc[1]]), enumerate(chunks)))
        self.calls += len(chunks)
        for chunk, fl in zip(chunks, res):
            for i, f in zip(chunk, fl):
                if f is None:
                    self.failed += 1
                else:
                    self.cache[key(picks[i])] = {"flags": f, "box": None, "boxed": False}
        self.path.write_text(json.dumps(self.all))
        need = [i for i, p in enumerate(picks) if key(p) in self.cache and self.cache[key(p)]["flags"]["visible"] and not self.cache[key(p)]["boxed"]]
        with ThreadPoolExecutor(self.workers) as ex:
            bx = list(ex.map(lambda ki: self.box(ki[0], frames[ki[1]]), enumerate(need)))
        self.calls += len(need)
        for i, b in zip(need, bx):
            self.cache[key(picks[i])].update({"box": b, "boxed": True})
        self.path.write_text(json.dumps(self.all))
        print(json.dumps({"labelled": len(todo), "boxed": len(need), "calls": self.calls, "failed": self.failed, "s": round(time.time() - t0)}), flush=True)
        return [self.cache.get(key(p), {"flags": None, "box": None}) for p in picks], len(todo), time.time() - t0
