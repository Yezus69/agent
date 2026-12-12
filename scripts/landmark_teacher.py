"""Training-only local vision model. Ask about visible objects and interaction outcomes."""

import base64
import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import numpy as np
from PIL import Image


def response(path):
    text = json.loads((path/"raw.json").read_text())["choices"][0]["message"]["content"].strip()
    return json.loads(text.removeprefix("```json").removeprefix("```").removesuffix("```"))


class Teacher:
    def __init__(self, url, model, workers):
        if urlparse(url).hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("the teacher runs locally")
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.workers = workers

    def ask(self, path, image, prompt, limit):
        path.mkdir(parents=True, exist_ok=False)
        buf = io.BytesIO()
        im = Image.fromarray(image)
        im.save(path/"view.png")
        im.resize((3*im.width, 3*im.height)).save(buf, format="PNG")
        data = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        message = dict(role="user", content=[dict(type="text", text=prompt),
                                             dict(type="image_url", image_url=dict(url=data))])
        body = dict(model=self.model, temperature=0, max_tokens=limit,
                    chat_template_kwargs=dict(enable_thinking=False), messages=[message])
        (path/"prompt.txt").write_text(prompt)
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as result:
            (path/"raw.json").write_bytes(result.read())
        try:
            return response(path)
        except (ValueError, KeyError, IndexError):
            return None

    def batch(self, samples, prompt):
        def one(item):
            path, image = item
            return self.ask(path, image, prompt, 160)
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(one, samples))

    def propose(self, folder, brief, view):
        prompt = brief + """
This is a current camera view from your own play. Propose up to three DISTINCT grounded tasks for learning useful
spatial interactions. Choose clearly visible, nearby, physically reachable objects worth interacting with, using
only the visible image and manual. Prefer objectives that should give a distinctly visible response on success.
Include a short task name, a visual description and what should visibly change when successful. For each object
give its tight bounding box [x_min,y_min,x_max,y_max] and a point [x,y] at the base where the object meets the
ground. Mark the avatar's tight bounding box and foot point too. All coordinates are normalized to 0..1000
(top left origin). No route, controller sequence, timing or invented scene details. Return JSON only.
{"avatar":{"box":[...],"feet":[...]},
"goals":[{"task":"...","description":"...","box":[...],"base":[...],"effect":"..."}]}
"""
        proposals = self.ask(folder/"q0", view, prompt, 900)
        mirror = self.ask(folder/"q1", view[:, ::-1], prompt, 900)
        if not proposals or not proposals.get("goals") or not mirror or not mirror.get("goals"):
            raise ValueError("missing visual hypotheses")
        names = [g["task"] for g in proposals["goals"]]
        query = brief + """
What immediate interaction could test whether the player has physically reached each proposed target in this view?
Use the manual only. Specify a single BUTTON to test when close or null if no button needed, an independent
observable change that would distinguish physical success from viewing the object, and a short description of
the approach geometry. Do not give a route, timing or directional controls. Tasks: """ + json.dumps(names)
        self.ask(folder/"mechanics", view, query +
                 ' Return JSON only {"targets":[{"button":null,"effect":"...","geometry":"..."}]}', 450)

    def ground(self, folder, names, ticks):
        v = np.load(folder/"rgb.npy", mmap_mode="r")
        prompt = """From this game frame mark the controlled character's ground point and top of head.
Also locate the visible objects for these tasks, IN ORDER: """ + json.dumps(names) + """
Use the point where the relevant part of the object meets the ground. For multiple matches prefer the one
nearest the avatar. Mark a point if partly hidden but localizable. Return null if offscreen or invisible.
Give a single JSON list [avatar_feet, avatar_head, ...one point for each task]. Each point is [x,y]
in 0..1000, top left origin. No descriptions."""
        pairs = [(i, j) for j in range(len(ticks)) for i in range(v.shape[1])]
        answers = self.batch(((folder/f"marks/{i}_{ticks[j]}", v[ticks[j], i]) for i, j in pairs), prompt)
        points = np.full((v.shape[1], len(ticks), len(names)+2, 2), np.nan)
        for (i, j), data in zip(pairs, answers, strict=True):
            if isinstance(data, list) and len(data) == len(names)+2:
                for k, point in enumerate(data):
                    if isinstance(point, list) and len(point) == 2 and all(
                            isinstance(n, (float, int)) and 0 <= n <= 1000 for n in point):
                        points[i, j, k] = np.array(point)/1000
        np.save(folder/"points.npy", points)

    def judge(self, folder, task, effect):
        v = np.load(folder/"rgb.npy", mmap_mode="r")
        rows = list(range(v.shape[1]))
        for name, frames, step in [
            ("effects", [len(v)//2, 3*len(v)//4, len(v)-1], 1),
            ("confirm", np.linspace(2*len(v)//3, len(v)-1, 3, dtype=int), -1),
        ]:
            prompt = f"""Judge these moments from the player's own play, in order from left to right.
Task: {task}. Expected observable outcome: {effect}. Require direct evidence of that interaction.
Proximity, looking at an object or uncompleted attempts do not count. If uncertain mark false.
Return JSON only: {{"evidence":"brief description of what changed","achieved":true or false}}"""
            samples = ((folder/name/str(i), np.hstack([v[t, i, :, ::step] for t in frames])) for i in rows)
            votes = self.batch(samples, prompt)
            rows = [i for i, a in zip(rows, votes, strict=True) if isinstance(a, dict) and a.get("achieved") is True]
        return rows
