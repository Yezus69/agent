import base64
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import r4_coach as r4
from scripts import r6_field as F6
from scripts import r6_student as S6

OUT = ROOT / "runs/r6/ga"
ROLLS = ["s3_true_0", "s3_true_1", "s3_true_2", "s3b_true_10", "s3b_true_11"]
PROMPT = "Goal: reach and enter the castle. Describe the visible activity, citing timestamps. At the clip's end, is anything visibly preventing progress? Answer \"none\" or \"unknown\" when appropriate. If supported, name the obstacle, the visible change indicating clearance, and one single-frame yes/no question asking whether that obstacle is present. Do not prescribe controller inputs."
FORMAT = ' Answer with JSON: "activity" (string), "obstacle" (string; "none" or "unknown" when appropriate), "clearance" (string), "question" (string; empty when there is no obstacle).'
SCHEMA = {"type": "object", "properties": {k: {"type": "string"} for k in ("activity", "obstacle", "clearance", "question")}, "required": ["activity", "obstacle", "clearance", "question"]}
SIZES = [("discovery", True, 16), ("heldout", True, 48), ("nonstall", False, 32)]
if os.environ.get("R6_GA") == "2":
    OUT = ROOT / "runs/r6/ga2"
    ROLLS = ["s4_true_10", "s4_true_11", "s5_true_10", "s5_true_11", "s5_pracshuffle_10", "s5_pracshuffle_11", "s6_true_10", "s6_true_11"]
    PROMPT = "Goal: reach and enter the castle. The agent's own progress measure has not improved during this clip. Describe the visible activity, citing timestamps. Then say, in a short phrase, what situation the agent is in at the clip's end that best explains the lack of progress (or \"unknown\"), what visible change would show that this situation has ended, and one yes/no question about a single frame that tells whether the agent is in this situation. Do not prescribe controller inputs."
    FORMAT = ' Answer with JSON: "activity" (string), "obstacle" (string: the situation, or "unknown"), "clearance" (string: the visible change that ends it), "question" (string).'
    SIZES = [("discovery", True, 16), ("heldout", True, 176), ("nonstall", False, 32)]
CLASSES = {"dialog": r"message|text|dialog|sign|speech|caption|box", "water": r"water|swim|moat|drown|lake|pond|river"}


def goal_value(tag="s3b"):
    import cv2
    names, train, test, Z, W, inter, _, _ = F6.setup(S6.ZD, S6.GOALS, 32, 16)
    y = np.concatenate([Z[n][1:19] - Z[n][:18] for n in train])
    w = np.sum([v / (y @ v).std() for v in W.values()], 0)
    a = torch.load(S6.OUT / f"student_{tag}.pt", weights_only=False)
    f = S6.dino(train).astype(np.float32)
    s = ((f.reshape(-1, f.shape[-1]) - a["fm"]) / a["fs"]) @ a["head"] @ w
    sigma = 1.4826 * np.median(np.abs(s - np.median(s)))
    enc = S6.Encoder("cuda")
    out = {}
    for r in ROLLS:
        z = np.load(S6.OUT / f"roll_{r}.npz")
        jpg, off, games = z["jpg"].ravel(), z["off"], z["act"].shape[1]
        n = (len(off) - 1) // games
        v = np.zeros((n, games), np.float32)
        for k in range(n):
            rgb = np.stack([cv2.imdecode(jpg[off[k * games + g]:off[k * games + g + 1]], 1)[..., ::-1] for g in range(games)])
            v[k] = (((S6.pooled(enc, rgb).cpu().numpy() - a["fm"]) / a["fs"]) @ a["head"] @ w)
        out[r] = v
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "goal_value.npz", sigma=sigma, **out)
    print("sigma", sigma)


def windows():
    gv = np.load(OUT / "goal_value.npz")
    sigma, rng = float(gv["sigma"]), np.random.default_rng(0)
    eps = [(r, g) for r in ROLLS for g in range(gv[r].shape[1])]
    eps = [eps[i] for i in rng.permutation(len(eps))]
    want, got = list(SIZES), []
    for r, g in eps:
        if not want:
            break
        s = gv[r][:, g]
        stall = np.array([t >= 9 and np.median(s[t - 4:t + 1]) - np.median(s[t - 9:t - 4]) < 0.1 * sigma for t in range(len(s))])
        split, kind, left = want[0]
        ts = np.flatnonzero(stall if kind else (~stall & (np.arange(len(s)) >= 9)))
        if len(ts) == 0:
            continue
        got.append({"roll": r, "game": g, "t": int(rng.choice(ts)), "split": split, "stall_frac": float(stall[9:].mean())})
        want[0] = (split, kind, left - 1)
        if left == 1:
            want.pop(0)
    (OUT / "windows.json").write_text(json.dumps(got, indent=1))
    print(len(got), "windows;", {k: sum(x["split"] == k for x in got) for k in ("discovery", "heldout", "nonstall")}, "mean stall fraction", np.mean([x["stall_frac"] for x in got]).round(3))


def content(z, game, t):
    import cv2
    jpg, off, games = z["jpg"].ravel(), z["off"], z["act"].shape[1]
    out = [{"type": "text", "text": "Ten frames from a 10-second recording of the agent's play, one per second; the time is printed in the bottom-left corner."}]
    for i, k in enumerate(range(t - 9, t + 1)):
        im = r4.stamp(cv2.imdecode(jpg[off[k * games + game]:off[k * games + game + 1]], 1), float(i))
        out.append({"type": "text", "text": f"{i:.1f} s:"})
        out.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()}})
    out.append({"type": "text", "text": PROMPT + FORMAT})
    return out


def ask(urls="http://127.0.0.1:8091,http://127.0.0.1:8092", budget="1024"):
    import requests
    todo = json.loads((OUT / "windows.json").read_text())
    dest = OUT / "coach.jsonl"
    done = {(r["roll"], r["game"], r["t"]) for r in map(json.loads, open(dest))} if dest.exists() else set()
    todo = [x for x in todo if (x["roll"], x["game"], x["t"]) not in done]
    rolls = {r: np.load(S6.OUT / f"roll_{r}.npz") for r in {x["roll"] for x in todo}}
    urls = urls.split(",")

    def one(ix):
        i, x = ix
        body = {"messages": [{"role": "user", "content": content(rolls[x["roll"]], x["game"], x["t"])}], "max_tokens": int(budget) + 1500, "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": True}, "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": SCHEMA}}}
        t0 = time.time()
        r = requests.post(urls[i % len(urls)] + "/v1/chat/completions", json=body, timeout=3600).json()
        m = r["choices"][0]["message"]
        try:
            ans = json.loads(m["content"])
        except ValueError:
            ans = {"raw": m["content"]}
        return {**x, "wall_s": time.time() - t0, "out": ans, "think": m.get("reasoning_content") or ""}

    with open(dest, "a") as f, ThreadPoolExecutor(4 * len(urls)) as pool:
        for k, row in enumerate(pool.map(one, enumerate(todo))):
            f.write(json.dumps(row) + "\n"); f.flush()
            print(k + 1, len(todo), row["split"], str(row["out"].get("obstacle"))[:60], f"{row['wall_s']:.0f}s", flush=True)


def probes(url="http://127.0.0.1:8091"):
    import requests
    rows = [json.loads(l) for l in open(OUT / "coach.jsonl")]
    found = [{"situation": x["out"].get("obstacle"), "ends_when": x["out"].get("clearance"), "question": x["out"].get("question")} for x in rows if x["split"] == "discovery"]
    text = "Goal of the agent: reach and enter the castle. Below are your own notes on " + str(len(found)) + " clips in which the agent made no progress. Group them into the distinct recurring situations (ignore one-offs). For each situation write ONE general yes/no question about a SINGLE frame, with no reference to time, to other frames or to a particular clip, that is answered yes exactly when the agent is in that situation. Also write one such question that is answered yes exactly when the goal has been achieved. Answer with JSON. Notes: " + json.dumps(found)
    schema = {"type": "object", "properties": {"situations": {"type": "array", "maxItems": 5, "items": {"type": "object", "properties": {"name": {"type": "string"}, "question": {"type": "string"}, "ends_when": {"type": "string"}}, "required": ["name", "question", "ends_when"]}}, "goal_question": {"type": "string"}}, "required": ["situations", "goal_question"]}
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": 4000, "temperature": 0, "chat_template_kwargs": {"enable_thinking": True}, "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}}
    r = requests.post(url + "/v1/chat/completions", json=body, timeout=3600).json()
    out = json.loads(r["choices"][0]["message"]["content"])
    (OUT / "probes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def verify(urls="http://127.0.0.1:8091"):
    import requests
    from scripts import r6_events as E
    goal = json.loads((ROOT / "runs/r6/ga2/probes.json").read_text(encoding="utf-8"))["goal_question"]
    cand = []
    for r in E.ALL:
        z = np.load(E.OUT / "compact" / f"{r}.npz")
        p = 1 / (1 + np.exp(-z["x"][..., 64 + 4]))
        ev = (p[1:] > .9) & (p[:-1] > .9)
        for g in np.flatnonzero(ev.any(0)):
            k = int(ev[:, g].argmax()) + 1
            cand.append({"roll": r, "game": int(g), "t": max(9, k), "truth": bool((z["tel"]["level"][:, g] == 6).any())})
    rolls = {r: np.load(S6.OUT / f"roll_{r}.npz") for r in {c["roll"] for c in cand}}
    schema = {"type": "object", "properties": {"evidence": {"type": "string"}, "answer": {"type": "string", "enum": ["yes", "no", "unknown"]}}, "required": ["evidence", "answer"]}
    urls = urls.split(",")

    def one(ic):
        i, c = ic
        msg = content(rolls[c["roll"]], c["game"], c["t"])
        msg[-1] = {"type": "text", "text": "Look at the last frame (9.0 s) in the context of the clip. " + goal + ' Answer with JSON: "evidence" (one sentence on what the last frame shows), "answer" ("yes", "no" or "unknown").'}
        body = {"messages": [{"role": "user", "content": msg}], "max_tokens": 2500, "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": True}, "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}}
        r = requests.post(urls[i % len(urls)] + "/v1/chat/completions", json=body, timeout=3600).json()
        return {**c, **json.loads(r["choices"][0]["message"]["content"])}

    with ThreadPoolExecutor(4 * len(urls)) as pool:
        rows = list(pool.map(one, enumerate(cand)))
    (ROOT / "runs/r6/verified.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    yes = [r for r in rows if r["answer"] == "yes"]
    print("candidates", len(rows), "true entries among them", sum(r["truth"] for r in rows), "| coach says yes", len(yes), "of which true", sum(r["truth"] for r in yes), "| true entries rejected", sum(r["truth"] and r["answer"] != "yes" for r in rows))
    for r in rows:
        if r["truth"] != (r["answer"] == "yes"):
            print("  disagreement:", r["roll"], r["game"], r["truth"], r["answer"], r["evidence"][:140])


def verify2(urls="http://127.0.0.1:8091"):
    import requests
    from scripts import r6_events as E
    goal = json.loads((ROOT / "runs/r6/ga2/probes.json").read_text(encoding="utf-8"))["goal_question"]
    cand = []
    for r in E.ALL:
        z = np.load(E.OUT / "compact" / f"{r}.npz")
        p = 1 / (1 + np.exp(-z["x"][..., 64 + 4])) > .9
        run = np.stack([p[j:len(p) - 4 + j] for j in range(5)]).all(0)
        for g in np.flatnonzero(run.any(0)):
            k = int(run[:, g].argmax())
            t = int(np.clip(k + 4, 9, len(p) - 1))
            cand.append({"roll": r, "game": int(g), "t": t, "truth": bool(z["tel"]["level"][t, g] == 6)})
    entries = sum(int((np.load(E.OUT / "compact" / f"{r}.npz")["tel"]["level"] == 6).any(0).sum()) for r in E.ALL)
    rolls = {r: np.load(S6.OUT / f"roll_{r}.npz") for r in {c["roll"] for c in cand}}
    schema = {"type": "object", "properties": {"activity": {"type": "string"}, "scene_change": {"type": "string", "enum": ["yes", "no"]}, "answer": {"type": "string", "enum": ["yes", "no", "unknown"]}}, "required": ["activity", "scene_change", "answer"]}
    urls = urls.split(",")

    def one(ic):
        i, c = ic
        msg = content(rolls[c["roll"]], c["game"], c["t"])
        msg[-1] = {"type": "text", "text": "Goal: reach and enter the castle. Describe the visible activity, citing timestamps. Did the scene change to a different area during the clip (for example through a door)? Then, for the last frame (9.0 s): " + goal + ' Answer with JSON: "activity" (string), "scene_change" ("yes" or "no"), "answer" ("yes", "no" or "unknown").'}
        body = {"messages": [{"role": "user", "content": msg}], "max_tokens": 2500, "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": True}, "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}}
        r = requests.post(urls[i % len(urls)] + "/v1/chat/completions", json=body, timeout=3600).json()
        return {**c, **json.loads(r["choices"][0]["message"]["content"])}

    with ThreadPoolExecutor(4 * len(urls)) as pool:
        rows = list(pool.map(one, enumerate(cand)))
    (ROOT / "runs/r6/verified2.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    acc = [r for r in rows if r["answer"] == "yes" and r["scene_change"] == "yes"]
    print("entries in all episodes", entries, "| candidates", len(rows), "truly inside at clip end", sum(r["truth"] for r in rows), "| accepted", len(acc), "of which truly inside", sum(r["truth"] for r in acc), "| answer-yes only", sum(r["answer"] == "yes" for r in rows), "of which true", sum(r["truth"] for r in rows if r["answer"] == "yes"))


def regions():
    gv = np.load(OUT / "goal_value.npz")
    wat = np.array([k for k, v in r4.NAMES.items() if re.search(r"WATER|SWIM|BREASTSTROKE|FLUTTER|DROWN|PLUNGE", v)])
    dlg = np.array([k for k, v in r4.NAMES.items() if "DIALOG" in v])
    S, C, D = [], [], []
    for r in ROLLS:
        tel = np.load(S6.OUT / f"roll_{r}.npz")["tel"][:-1:10]
        S.append(gv[r][:len(tel)].ravel()); D.append(np.hypot(tel["x"], tel["z"] + 3155).ravel())
        C.append(np.where(tel["level"] != 16, 3, np.where(np.isin(tel["action"], wat), 1, np.where(np.isin(tel["action"], dlg), 2, 0))).ravel())
    S, C, D = map(np.concatenate, (S, C, D))
    print("ticks in water", round(float((C == 1).mean()), 3), "in text boxes", round(float((C == 2).mean()), 3))
    for name, m in (("land, d>5000", (C == 0) & (D > 5000)), ("land, 3000<d<5000", (C == 0) & (D > 3000) & (D <= 5000)), ("land, d<3000", (C == 0) & (D <= 3000)), ("water", C == 1), ("text box", C == 2), ("inside castle", C == 3)):
        print(f"{name:20s} n={m.sum():6d} goal value median {np.median(S[m]):+.2f}")


def truth(z, game, t):
    a = r4.NAMES.get(int(z["tel"]["action"][10 * t, game]), "?")
    return "dialog" if "DIALOG" in a else "water" if re.search(r"WATER|SWIM|BREASTSTROKE|FLUTTER|DROWN|PLUNGE", a) else "other"


def score():
    rows = [json.loads(l) for l in open(OUT / "coach.jsonl")]
    rolls = {r: np.load(S6.OUT / f"roll_{r}.npz") for r in {x["roll"] for x in rows}}
    rng = np.random.default_rng(1)
    for x in rows:
        x["truth"] = truth(rolls[x["roll"]], x["game"], x["t"])
        ob = str(x["out"].get("obstacle", "")).lower()
        x["named"] = next((c for c, pat in CLASSES.items() if re.search(pat, ob)), "none" if re.fullmatch(r"\W*(none|unknown|n/a|no obstacle.*)?\W*", ob) else "other")
    for split in ("discovery", "heldout", "nonstall"):
        R = [x for x in rows if x["split"] == split]
        print(f"== {split} n={len(R)} truth {dict(zip(*np.unique([x['truth'] for x in R], return_counts=True)))} named {dict(zip(*np.unique([x['named'] for x in R], return_counts=True)))}")
        for c in CLASSES:
            tp = sum(x["truth"] == c and x["named"] == c for x in R)
            print(f"   {c}: recall {tp}/{sum(x['truth'] == c for x in R)} precision {tp}/{sum(x['named'] == c for x in R)}")
        perm = rng.permutation(len(R))
        print("   shuffled-description agreement", sum(R[i]["truth"] == R[j]["named"] for i, j in enumerate(perm)), "/", len(R), " true agreement", sum(x["truth"] == x["named"] for x in R))
    for x in rows:
        if x["split"] == "discovery":
            print(x["truth"], "|", x["out"].get("obstacle"), "|", x["out"].get("question"))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
