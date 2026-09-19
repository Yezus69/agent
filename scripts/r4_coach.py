import base64
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OUT = REPO / "runs/r4"
CLIPS = OUT / "clips"
EXE = REPO / "binaries/v2/sm64.us.strict.exe"
BUTTONS = ("A", "B", "Z")
T, HZ = 200, 10
DOOR = (0.0, -3155.0)
BRIEF = " ".join(yaml.safe_load(open(REPO / "couch/configs/sm64.yaml"))["brief"].split())
HUB = Path.home() / ".cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots"


def babble(n, rng):
    stick, left, hold = np.zeros(n, int), np.zeros(n, int), np.zeros((n, 3), int)

    def act(frames):
        new = left == 0
        stick[new] = rng.integers(0, 25, new.sum())
        left[new] = rng.integers(3, 21, new.sum())
        left[:] -= 1
        start = (hold == 0) & (rng.random((n, 3)) < 0.05)
        tap = start & (rng.random((n, 3)) < 0.5)
        hold[start & ~tap] = rng.integers(2, 11, (start & ~tap).sum())
        a = np.concatenate([stick[:, None], (hold > 0) | tap], 1).astype(int)
        hold[hold > 0] -= 1
        return a

    return act


def phases(n, rng):
    mode, left, stick = np.zeros(n, int), np.zeros(n, int), np.full(n, 12)
    inner = babble(n, rng)

    def act(frames):
        a = inner(frames)
        for j in np.flatnonzero(left == 0):
            mode[j] = rng.choice(4, p=[0.2, 0.4, 0.2, 0.2])
            left[j] = rng.integers(*[(35, 90), (50, 180), (40, 120), (20, 60)][mode[j]])
            stick[j] = rng.choice([20, 21, 22, 23, 24, 10, 14, 0, 2, 4])
        left[:] -= 1
        rest, run, press = mode == 0, mode == 1, mode == 3
        a[rest] = [12, 0, 0, 0]
        a[run, 0] = stick[run]
        a[run, 1:] &= rng.random((run.sum(), 3)) < 0.15
        a[press, 0] = np.where(rng.random(press.sum()) < 0.5, 12, a[press, 0])
        return a

    return act


def nitrogen(n, rng):
    from couch.adapter.sm64 import BUTTONS as ALL
    from couch.prior.nitrogen import NitroGen, to_sm64

    ng = NitroGen("cuda")
    ng.net.num_inference_timesteps = 8
    cols = [0] + [1 + ALL.index(b) for b in BUTTONS]
    state = {"g": 0, "chunk": None}

    def act(frames):
        if state["g"] % 12 == 0:
            out = np.array([[to_sm64(step)[cols] for step in c] for c in ng.act(frames)])
            out[:, :, 1:] = out[:, :, 1:] > 0
            state["chunk"] = out
        a = state["chunk"][:, state["g"] % 12]
        state["g"] += 1
        return a

    return act


POLICIES = {"babble": babble, "phases": phases, "nitrogen": nitrogen}


def collect(policy, seed, ticks, adapter="1", episode="2400"):
    from couch.adapter.fleet import make

    n, seed = 8, int(seed)
    rng = np.random.default_rng([seed, list(POLICIES).index(policy)])
    act = POLICIES[policy](n, rng)
    CLIPS.mkdir(parents=True, exist_ok=True)
    env = make(n, OUT / "sims" / f"{policy}{seed}", seed, shards=2, adapters=(int(adapter),), buttons=BUTTONS, episode_ticks=int(episode), exe=EXE)
    pool = ThreadPoolExecutor(8)
    enc = lambda f: cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    buf, count, t0 = [{"jpg": [], "act": [], "tel": []} for _ in range(n)], np.zeros(n, int), time.time()
    try:
        frames = env.frames.copy()
        for g in range(int(ticks)):
            a, tel = act(frames), env.telem()
            for j, b in enumerate(pool.map(enc, frames)):
                buf[j]["jpg"].append(b)
                buf[j]["act"].append(a[j])
                buf[j]["tel"].append(tel[j])
            frames = env.step(a).copy()
            done = env.dones()
            for j in range(n):
                if done[j]:
                    buf[j] = {"jpg": [], "act": [], "tel": []}
                elif len(buf[j]["jpg"]) == T:
                    b, buf[j] = buf[j], {"jpg": [], "act": [], "tel": []}
                    o = np.cumsum([0] + [len(x) for x in b["jpg"]])
                    name = f"{policy}{seed}_{j}_{count[j]:03d}"
                    np.savez(CLIPS / f"{name}.npz", jpg=np.frombuffer(b"".join(b["jpg"]), np.uint8), off=o, act=np.array(b["act"], np.int8), tel=np.array(b["tel"]))
                    count[j] += 1
            if g % 500 == 0:
                print(f"{g} ticks {count.sum()} clips {time.time() - t0:.0f}s", flush=True)
    finally:
        env.close()
        pool.shutdown()
    print(f"{policy} seed {seed}: {count.sum()} clips in {time.time() - t0:.0f}s")


def load(name):
    z = np.load(CLIPS / f"{name}.npz")
    return z["jpg"], z["off"], z["act"], z["tel"]


def frame(z, i):
    return cv2.imdecode(z[0][z[1][i] : z[1][i + 1]], 1)


CLASS_RULES = [
    ("death", r"DEATH|DROWNING|ELECTROCUTION|SUFFOCATION"),
    ("knockback", r"_KB|BONK|BURNING|SHOCKED|LAVA_BOOST|THROWN|BLOWN|SQUISHED|STUCK"),
    ("door", r"DOOR|WARP|TELEPORT|EXIT|UNLOCKING|ENTERING"),
    ("swim", None),
    ("dialog", None),
    ("ledge", None),
    ("jump", r"WALL_KICK"),
    ("dive", r"DIVE|SLID|ROLLOUT"),
    ("punch", r"PUNCH|KICK|GROUND_POUND"),
    ("crouch", r"CROUCH|CRAWL"),
    ("idle", r"LAND_STOP"),
    ("walk", r"_LAND$|LAND_"),
    ("fall", r"FREEFALL"),
]
GROUPS = {0x0C0: "swim", 0x100: "dialog", 0x140: "ledge", 0x080: "jump", 0x000: "idle", 0x040: "walk", 0x180: "other"}
CLASSES = ["idle", "walk", "jump", "swim", "dive", "punch", "crouch", "ledge", "knockback", "death", "dialog", "door"]
FINE = {"jump": r"^ACT_(JUMP|DOUBLE_JUMP|TRIPLE_JUMP|BACKFLIP|SIDE_FLIP|LONG_JUMP|STEEP_JUMP|WATER_JUMP|WALL_KICK_AIR|SPECIAL_TRIPLE_JUMP)$", "punch": r"^ACT_(PUNCHING|MOVE_PUNCHING|JUMP_KICK)$", "dive": r"^ACT_DIVE$", "crouch": r"^ACT_(START_CROUCHING|CROUCHING|START_CRAWLING|CRAWLING|CROUCH_SLIDE)$", "pound": r"^ACT_GROUND_POUND$"}


def act_names():
    out = {}
    for line in open(REPO / "extern/sm64-port/include/sm64.h"):
        m = re.match(r"#define (ACT_\w+)\s+(0x[0-9A-Fa-f]{8})", line)
        if m and not m[1].startswith(("ACT_FLAG", "ACT_GROUP", "ACT_ID_")):
            out.setdefault(int(m[2], 16), m[1])
    return out


NAMES = act_names()


def klass(a):
    name = NAMES.get(int(a), "?")
    if a == 0:
        return "door"
    for c, pat in CLASS_RULES:
        if (pat and re.search(pat, name)) or (pat is None and GROUPS[a & 0x1C0] == c):
            return c
    return GROUPS[a & 0x1C0]


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def key(name):
    _, _, act, tel = load(name)
    cls = np.array([klass(a) for a in tel["action"]])
    names = [NAMES.get(int(a), "?") for a in tel["action"]]
    timeline, s = [], 0
    for i in range(1, T + 1):
        if i == T or cls[i] != cls[s]:
            timeline.append([s / HZ, i / HZ, cls[s]])
            s = i
    ev, wet = [], cls == "swim"
    edges = [{"t": a / HZ, "what": "entered_water"} for a, b in runs(wet) if a > 0 and b - a >= 3] + [{"t": b / HZ, "what": "left_water"} for a, b in runs(wet) if b < T and b - a >= 3]
    for a, b in runs(~wet):
        if 0 < a and b < T and b - a < 10:
            wet[a:b] = True
    for a, b in runs(wet):
        if b - a >= 5:
            ev += [{"t": a / HZ, "what": "entered_water"}] * int(a > 0) + [{"t": b / HZ, "what": "left_water"}] * int(b < T)
    wedges = tel["health"].astype(int) >> 8
    drops = np.flatnonzero((np.diff(wedges) < 0) & (tel["action"][1:] != 0)) + 1
    last = -99
    for i in drops:
        if i - last > 30:
            ev.append({"t": i / HZ, "what": "lost_health", "cause": "water" if wet[i] else "hit"})
        last = i
    dead = ((tel["flags"] & 2) > 0) | (cls == "death")
    ev += [{"t": a / HZ, "what": "died"} for a, b in runs(dead) if a > 0]
    lv = tel["level"].astype(int)
    ev += [{"t": i / HZ, "what": "new_level", "to": int(lv[i])} for i in range(1, T) if lv[i] != lv[i - 1] and lv[i] > 0 and lv[i - 1] > 0]
    ar = tel["area"].astype(int)
    ev += [{"t": i / HZ, "what": "new_level", "area": int(ar[i])} for i in range(1, T) if lv[i] == lv[i - 1] > 0 and ar[i] != ar[i - 1] and ar[i] > 0 and ar[i - 1] > 0]
    ev += [{"t": a / HZ, "t1": b / HZ, "what": "long_idle"} for a, b in runs(cls == "idle") if b - a > 30]
    step = np.r_[0, np.hypot(np.diff(tel["x"]), np.diff(tel["z"]))]
    pos, ok = np.stack([tel["x"], tel["y"], tel["z"]], 1), (act[:, 0] != 12) & ~np.isin(cls, ["dialog", "death", "door"])
    pushing = np.zeros(T, bool)
    for i in range(19, T):
        if ok[i - 19 : i + 1].all() and len(set(act[i - 19 : i + 1, 0])) == 1 and act[i, 0] in (0, 2, 4, 10, 14, 20, 22, 24) and np.abs(pos[i] - pos[i - 19]).max() < 80:
            pushing[i - 19 : i + 1] = True
    ev += [{"t": a / HZ, "t1": b / HZ, "what": "stuck", "as": max(set(cls[a:b]), key=list(cls[a:b]).count)} for a, b in runs(pushing)]
    ev += [{"t": a / HZ, "t1": b / HZ, "what": "dialog"} for a, b in runs(cls == "dialog") if b - a >= 5]
    fine = []
    for kind, pat in FINE.items():
        hit = np.array([bool(re.match(pat, n)) for n in names])
        last = -99
        for a, b in runs(hit):
            if a - last > 5 or kind == "jump":
                fine.append({"t": a / HZ, "what": kind, "act": names[a]})
            last = b
    live = lv == 16
    d = np.hypot(tel["x"] - DOOR[0], tel["z"] - DOOR[1])
    net = float(d[live][0] - d[live][-1]) if live.sum() > 1 else 0.0
    path = float(step[1:][live[1:] & live[:-1]].sum())
    sec = [sorted({c for c in set(cls[k : k + HZ]) if (cls[k : k + HZ] == c).sum() >= 3}) for k in range(0, T, HZ)]
    maj = [max(set(cls[k : k + HZ]), key=list(cls[k : k + HZ]).count) for k in range(0, T, HZ)]
    stuck = [bool(pushing[k : k + HZ].sum() >= 5) for k in range(0, T, HZ)]
    return {"clip": name, "timeline": timeline, "events": sorted(ev, key=lambda e: e["t"]), "edges": edges, "fine": sorted(fine, key=lambda e: e["t"]), "net_toward_door": net, "path": path, "door_dist": [float(d[0]), float(d[-1])], "sec": sec, "maj": maj, "stuck": stuck, "levels": sorted(set(lv.tolist())), "health": [int(wedges[0]), int(wedges.min())], "buttons": act[:, 1:].sum(0).tolist(), "neutral": float((act[:, 0] == 12).mean())}


STRATA = {
    "water": lambda k: any(e["what"] == "entered_water" for e in k["events"]),
    "swim": lambda k: sum(c == "swim" for c in k["maj"]) >= 8,
    "health": lambda k: any(e["what"] == "lost_health" for e in k["events"]),
    "died": lambda k: any(e["what"] == "died" for e in k["events"]),
    "jumps": lambda k: sum(e["what"] == "jump" for e in k["fine"]) >= 2,
    "bz": lambda k: sum(e["what"] in ("punch", "dive", "crouch", "pound") for e in k["fine"]) >= 3,
    "idle": lambda k: any(e["what"] == "long_idle" for e in k["events"]),
    "run": lambda k: k["path"] > 3000 and abs(k["net_toward_door"]) > 1500,
    "stuck": lambda k: any(e["what"] == "stuck" for e in k["events"]),
    "level": lambda k: any(e["what"] == "new_level" and "to" in e for e in k["events"]),
    "dialog": lambda k: any(e["what"] == "dialog" for e in k["events"]),
    "knock": lambda k: any("knockback" in s for s in k["sec"]),
    "ledge": lambda k: any("ledge" in s for s in k["sec"]),
}


def build(total="150", sub="60", seed="0"):
    rng = np.random.default_rng(int(seed))
    names = sorted(p.stem for p in CLIPS.glob("*.npz"))
    with ThreadPoolExecutor(12) as pool:
        keys = list(pool.map(key, names))
    with open(OUT / "key.jsonl", "w") as f:
        for k in keys:
            f.write(json.dumps(k) + "\n")
    member = {s: [k["clip"] for k in keys if fn(k)] for s, fn in STRATA.items()}
    print("available:", {s: len(v) for s, v in member.items()}, "of", len(keys))

    def draw(n, per, pool_names):
        chosen = []
        for s in sorted(member, key=lambda s: len(member[s])):
            have = [c for c in chosen if c in member[s]]
            cand = [c for c in rng.permutation([c for c in member[s] if c in pool_names and c not in chosen]).tolist()]
            chosen += cand[: max(0, per - len(have))]
        rest = rng.permutation([c for c in pool_names if c not in chosen]).tolist()
        by = {p: [c for c in rest if c.startswith(p)] for p in POLICIES}
        while len(chosen) < n and any(by.values()):
            for p in by:
                if by[p] and len(chosen) < n:
                    chosen.append(by[p].pop())
        return sorted(chosen)

    full = draw(int(total), 12, names)
    small = sorted(np.random.default_rng(5).permutation(draw(int(sub), 5, full)).tolist()[:48])
    order = small + np.random.default_rng(6).permutation([c for c in full if c not in small]).tolist()
    json.dump({"V2": full, "V1": order, "V3": order, "V0": small}, open(OUT / "eval.json", "w"), indent=0)
    for tag, s in (("full", full), ("sub", small)):
        print(tag, len(s), {k: sum(c in member[k] for c in s) for k in member}, {p: sum(c.startswith(p) for c in s) for p in POLICIES})


def serve(port="8091", gpu="2", slots="4", budget="2048", ctx="16384"):
    d = next(HUB.iterdir())
    cmd = ["C:/Users/Asav/tools/llamacpp/llama-server.exe", "-m", str(d / "Qwen3.8-27B-UD-Q4_K_M.gguf"), "--mmproj", str(d / "mmproj-F16.gguf"), "--host", "127.0.0.1", "--port", port]
    cmd += ["-np", slots, "-c", str(int(ctx) * int(slots)), "-ngl", "99", "-fa", "on", "--jinja", "-b", "2048", "-ub", "2048", "--image-max-tokens", "256", "-t", "4"]
    cmd += ["-ctk", "q8_0", "-ctv", "q8_0", "--reasoning-budget", budget, "--reasoning-budget-message", " I have thought enough; I will answer now."]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu)
    OUT.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(cmd, env=env, stdout=open(OUT / f"server_{port}.log", "wb"), stderr=subprocess.STDOUT, creationflags=0x00000208)
    (OUT / f"server_{port}.pid").write_text(str(p.pid))
    print(p.pid)


VARIANTS = {"V1": (5, False), "V2": (5, True), "V3": (10, True), "V0": (5, True)}
SCHEMA = {
    "type": "object",
    "properties": {
        "timeline": {"type": "array", "maxItems": 20, "items": {"type": "object", "properties": {"t0": {"type": "number"}, "t1": {"type": "number"}, "did": {"type": "string"}}, "required": ["t0", "t1", "did"]}},
        "events": {"type": "array", "maxItems": 12, "items": {"type": "object", "properties": {"t": {"type": "number"}, "what": {"type": "string"}}, "required": ["t", "what"]}},
        "mistake": {"type": "object", "properties": {"t": {"type": ["number", "null"]}, "what": {"type": "string"}, "instead": {"type": "string"}}, "required": ["t", "what", "instead"]},
        "unsure": {"type": "array", "maxItems": 5, "items": {"type": "string"}},
    },
    "required": ["timeline", "events", "mistake", "unsure"],
}
ASK = (
    "You are the coach of a student who is learning to play this game. You are given {n} frames from a {s}-second recording of the student's play, in order, one every {dt} s. "
    "The time of each frame, in seconds from the start of the recording, is printed in the bottom-left corner of the frame; cite those times.{trace} "
    "Report what the character actually did on screen, not what the student may have intended. Answer with JSON:\n"
    '"timeline": consecutive segments that cover the whole recording; "t0" and "t1" are the segment\'s start and end in seconds and "did" is a short verb phrase of what the character did during it. Start a new segment whenever what the character is doing changes, including short actions.\n'
    '"events": notable things that happened at one moment, each with its time "t" in seconds and a short "what".\n'
    '"mistake": the single most costly mistake in the recording with respect to the objective: "t" is the time in seconds at which it began (null if there was none), "what" says what went wrong (or none), and "instead" says what the player should have been trying to do at that moment.\n'
    '"unsure": things you could not determine from the frames.'
)
TRACE = " After the frames there is a log of the student's own controller inputs for every half second: the direction the stick was pushed relative to the screen (up means away from the camera, into the screen) and the buttons that were pressed."
DIRS = {(0, 0): "neutral", (0, 1): "up", (0, -1): "down", (-1, 0): "left", (1, 0): "right", (-1, 1): "up-left", (1, 1): "up-right", (-1, -1): "down-left", (1, -1): "down-right"}


def stick_name(cell):
    i, j = cell % 5 - 2, cell // 5 - 2
    ang = np.round(np.arctan2(j, i) / (np.pi / 4)) * (np.pi / 4)
    return DIRS[(int(np.round(np.cos(ang))), int(np.round(np.sin(ang)))) if (i or j) else (0, 0)]


def trace(act):
    rows = []
    for k in range(0, T, 5):
        names = [stick_name(c) for c in act[k : k + 5, 0]]
        b = [n for n, col in zip(BUTTONS, act[k : k + 5, 1:].T) if col.any()]
        rows.append(f"{k / HZ:.1f}-{(k + 5) / HZ:.1f} s: stick {max(set(names), key=names.count)}; buttons {'+'.join(b) if b else 'none'}")
    return "\n".join(rows)


def stamp(im, t, size=(448, 336)):
    im = cv2.resize(im, size, interpolation=cv2.INTER_CUBIC)
    text = f"{t:.1f} s"
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(im, (0, im.shape[0] - h - 12), (w + 10, im.shape[0]), (0, 0, 0), -1)
    cv2.putText(im, text, (5, im.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def content(name, variant):
    step, with_trace = VARIANTS[variant]
    z = load(name)
    ticks = range(0, T, step)
    out = [{"type": "text", "text": BRIEF + "\n\n" + ASK.format(n=len(ticks), s=T // HZ, dt=step / HZ, trace=TRACE if with_trace else "")}]
    for i in ticks:
        jpg = cv2.imencode(".jpg", stamp(frame(z, i), i / HZ), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        if variant != "V0":
            out.append({"type": "text", "text": f"{i / HZ:.1f} s:"})
        out.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode()}})
    if with_trace:
        out.append({"type": "text", "text": "Controller input log:\n" + trace(z[2])})
    return out


def ask(url, name, variant, budget=2048):
    body = {"messages": [{"role": "user", "content": content(name, variant)}], "max_tokens": budget + 3000, "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": True}}
    body["response_format"] = {"type": "json_schema", "json_schema": {"name": "r", "schema": SCHEMA}}
    t0 = time.time()
    r = requests.post(url + "/v1/chat/completions", json=body, timeout=3600).json()
    c, think = r["choices"][0], r["choices"][0]["message"].get("reasoning_content") or ""
    nthink = len(requests.post(url + "/tokenize", json={"content": think}).json()["tokens"])
    row = {"clip": name, "variant": variant, "finish": c["finish_reason"], "wall_s": time.time() - t0, "prompt_tokens": r["usage"]["prompt_tokens"], "completion_tokens": r["usage"]["completion_tokens"], "think_tokens": nthink, "timings": r.get("timings"), "think": think}
    try:
        row["out"] = json.loads(c["message"]["content"])
    except ValueError:
        row["raw"] = c["message"]["content"]
    return row


def coach(variant, urls="http://127.0.0.1:8091", per="3", limit="0", names=None):
    urls, path = urls.split(","), OUT / f"coach_{variant}.jsonl"
    todo = names.split(",") if names else json.load(open(OUT / "eval.json"))[variant]
    done = {json.loads(l)["clip"] for l in open(path)} if path.exists() else set()
    todo = [c for c in todo if c not in done][: int(limit) or None]
    f, t0 = open(path, "a"), time.time()
    with ThreadPoolExecutor(len(urls) * int(per)) as pool:
        for k, row in enumerate(pool.map(lambda kc: ask(urls[kc[0] % len(urls)], kc[1], variant), enumerate(todo))):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{k + 1}/{len(todo)} {row['clip']} {row['finish']} think {row['think_tokens']} wall {row['wall_s']:.0f}s elapsed {time.time() - t0:.0f}s", flush=True)
    open(OUT / f"coach_{variant}.time.jsonl", "a").write(json.dumps({"clips": len(todo), "wall_s": time.time() - t0, "servers": len(urls), "per": int(per)}) + "\n")


CLASS_RE = {
    "idle": r"\bstand(s|ing)? (still|idle|motionless|in place|on|at|by|near|in front|next)|\bstood (still|idle|motionless|in place|on|at|by|near|in front|next)|\bidl|motionless|stationary|remain\w* (still|in place)|stay\w* (still|in place|put)|not mov|no movement|without moving|\bwait|(does|did) nothing",
    "walk": r"\bwalk|\br[ua]n(s|ning)?\b|\bjog|\bmov(e|es|ed|ing)\b|\bhead(s|ed|ing)\b|\btravel|\bapproach|\bturn|\bcircl|\bwander|\badvanc|\bproceed|\bcross|\bsprint|\bdash|\bstep",
    "jump": r"\bjump|\bleap|\bhop|backflip|\bflip|somersault|airborne|in the air|mid-?air|\bbounc",
    "fall": r"\bf[ae]ll(s|ing|en)?\b|\bdrop(s|ped|ping)?\b|plummet|\btumbl|\bdescend",
    "swim": r"\bsw[iau]m|(in|into|through|under|across) (the )?(shallow |open |deep )?(water\b|moat|lake|pond)|underwater|submerge|paddl|\bwad(e|es|ing)\b|\bsurfac|\bfloat|\btread",
    "dive": r"\bdiv(e|es|ed|ing)\b|\bdove\b|\bslid|belly|\blung|\broll",
    "punch": r"punch|\bkick|\battack|\bswing|\bjab\b|\bstrik|pound|\bstomp",
    "crouch": r"crouch|\bcrawl|\bduck|\bsquat|\bkneel",
    "ledge": r"ledge|\bhang|grab\w* (on ?to )?(the |a )?(ledge|edge|tree|pole)|pull\w* (himself |itself )?up|climb\w* (up |onto |on )?(the |a )?(tree|pole|ledge|edge)|shimm|slid\w* down the (tree|pole)",
    "knockback": r"knock|bonk|collid|crash|\bbump|recoil|stagger|\bhurt|damage|\bburn|thrown back|bounces? off",
    "death": r"\bdie[sd]?\b|\bdeath|\bdead\b|\bdying|\bdrown|(los\w*|lost) a life|life lost|game over",
    "dialog": r"dialog|text ?box|message|\bread(s|ing)?\b|\btalk|\bspeak|lakitu|cutscene|cut-scene|camera ?man|conversation|\bletter|\btext\b",
    "door": r"(open|through|enter)\w* (the )?(front |castle |wooden )*door|enter\w* (the )?(castle|building|room|painting|course|level)|inside the castle|castle interior|transition|\bfade|black screen|\bload|star select|new (area|level|room)|\bwarp",
}
EVENT_RE = {
    "entered_water": r"(f[ae]ll|jump|div|dove|land|plung|drop|walk|r[ua]n|step|slip|slid|roll|tumbl|went|goes|wad)\w*\b.{0,30}\b(in|into) (the )?(shallow |open |deep )?(water\b|moat|lake|pond)|enter\w* (the )?(water\b|moat|lake|pond)|splash",
    "left_water": r"out of the (water|moat|lake|pond)|(exit|leav|left|climb|emerg)\w*.{0,20}(water|moat|lake|pond)|(onto|reach\w*) (the )?(shore|bank|dry land)|ashore",
    "lost_health": r"health|power meter|damage|\bhurt|injur|\bburn|hit by|(los|drain|deplet|decreas)\w*.{0,20}(power|air|wedge|energy|life meter)",
    "died": CLASS_RE["death"],
    "new_level": r"enter\w* (the )?(castle|building|door|painting|course|level|room)|(goes|went|walk\w*|r[au]n\w*|pass\w*|step\w*) (in|into|through|inside) (the )?(castle(?! wall)|door|painting)|inside the castle(?! wall)|castle interior|new (area|level|room)|star select|transition|black screen|\bfade",
    "long_idle": CLASS_RE["idle"],
    "stuck": r"stuck|against (a|the) (wall|fence|slope|hill|ledge|tree|cliff|castle)|(into|at) (a|the) (wall|fence)|no progress|without (making )?(any )?(forward )?progress|blocked|obstacle|same spot|slid\w* back|slip\w* back|fail\w* to climb|unable to|can(not|'t) (climb|get|move)|(r[au]n\w*|walk\w*|sw[ia]m\w*|push\w*) in place|not (getting|going) anywhere|without moving forward",
    "dialog": CLASS_RE["dialog"],
}
HALLU_RE = {
    "enemy": r"enem|goomba|bob-?omb(?!('s)? (painting|battlefield|room|course))|koopa|chain chomp|monster|\bboo\b|piranha|\bfoe",
    "coin": r"(collect|grab|pick|gather|g[eo]t|earn)\w*.{0,25}coin",
    "star": r"(collect|grab|pick|g[eo]t|obtain|earn)\w* (a |the |another )?(power )?star\b",
}
NEG = r"\b(no|not|never|without|avoid\w*|fail\w*|instead of|rather than|before|but)\b|n't"
POINT = ("entered_water", "left_water", "lost_health", "died", "new_level")


def classes(text):
    text = text.lower()
    got = {c for c, pat in CLASS_RE.items() if re.search(pat, text)}
    if "swim" in got:
        got -= {"dive"} - ({"dive"} if re.search(r"slid|belly", text) else set())
        got -= {"walk"} - ({"walk"} if re.search(r"\bwalk|\br[ua]n", text) else set())
    return {"jump" if c == "fall" else c for c in got}


def mentions(out):
    tl = [(float(s["t0"]), float(s["t1"]), s["did"], "tl") for s in out["timeline"]]
    pts = [(float(e["t"]), float(e["t"]), e["what"], "ev") for e in out["events"]]
    if out["mistake"]["t"] is not None:
        pts.append((float(out["mistake"]["t"]), float(out["mistake"]["t"]), out["mistake"]["what"], "mk"))
    return tl, pts


def event_mentions(out):
    tl, pts = mentions(out)
    got = {k: [] for k in EVENT_RE}
    for t0, t1, text, src in tl + pts:
        for k, pat in EVENT_RE.items():
            if src == "mk" and k not in ("entered_water", "lost_health", "died"):
                continue
            m = re.search(pat, text.lower())
            if not m or (k in ("died", "lost_health", "new_level", "dialog") and re.search(NEG, text.lower()[max(0, m.start() - 25) : m.start()])):
                continue
            if k == "long_idle" and src == "tl" and (t1 - t0 < 2 or classes(text) & {"walk", "jump", "dive", "swim", "punch", "crouch"}):
                continue
            long = k in POINT and t1 - t0 > 4
            got[k].append(((t1, t1) if k == "left_water" else (t0, t0)) if long else (t0, t1))
    wet = [(t0, t1, "swim" in classes(text)) for t0, t1, text, _ in tl]
    for i, (t0, t1, w) in enumerate(wet):
        if w and i and not wet[i - 1][2]:
            got["entered_water"].append((t0, t0))
        if w and i + 1 < len(wet) and not wet[i + 1][2]:
            got["left_water"].append((t1, t1))
    return got


def gap(a, b):
    return max(0.0, a[0] - b[1], b[0] - a[1])


def med(x, q=50):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def wilson(k, n, z=1.96):
    if not n:
        return "n/a"
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = {p:.2f} [{max(0, c - h):.2f}, {min(1, c + h):.2f}]"


def score_events(keys, outs):
    rec = {k: [] for k in EVENT_RE}
    prec = {k: [] for k in EVENT_RE}
    for k, out in zip(keys, outs):
        got = event_mentions(out)
        for e in k["events"]:
            span = (e["t"], e.get("t1", e["t"]))
            ds = [gap(span, m) for m in got[e["what"]]]
            signed = [(m[0] + m[1]) / 2 - e["t"] for m in got[e["what"]]]
            rec[e["what"]].append((min(ds) if ds else None, signed[int(np.argmin(ds))] if ds else None))
        for what, ms in got.items():
            kept = []
            for m in sorted(ms):
                if not kept or m[0] - kept[-1][1] > 2:
                    kept.append(m)
            spans = [(e["t"], e.get("t1", e["t"])) for e in k["events"] + k["edges"] if e["what"] == what]
            if what == "entered_water":
                kept = [m for m in kept if m[0] > 0.5]
            prec[what] += [min([gap(m, s) for s in spans], default=None) for m in kept]
    return rec, prec


def per_second(k, out):
    tl, _ = mentions(out)
    rows = []
    for s in range(T // HZ):
        said = set()
        for t0, t1, text, _ in tl:
            if min(t1, s + 1) - max(t0, s) >= 0.3:
                said |= classes(text)
        truth = {"jump" if c == "fall" else c for c in k["sec"][s]} | ({"idle", "stuck"} if k["stuck"][s] else set())
        rows.append((truth, said, "jump" if k["maj"][s] == "fall" else k["maj"][s]))
    return rows


def fine_hits(k, out, tol=1.0):
    tl, pts = mentions(out)
    hits = []
    for e in k["fine"]:
        c = "punch" if e["what"] == "pound" else e["what"]
        near = lambda t0, t1: gap((e["t"], e["t"]), (t0, t1)) <= tol
        strict = any(near(t0, t1) and c in classes(x) for t0, t1, x, _ in pts + [m for m in tl if m[1] - m[0] <= 3])
        loose = any(near(t0, t1) and c in classes(x) for t0, t1, x, _ in pts + tl)
        hits.append((e["what"], strict, loose))
    return hits


def fine_precision(k, out, tol=1.0):
    tl, pts = mentions(out)
    hits = []
    for t0, t1, x, _ in pts + [m for m in tl if m[1] - m[0] <= 3]:
        for c in classes(x) & {"jump", "punch", "dive", "crouch"}:
            near = [(e["t"], e["t"]) for e in k["fine"] if ("punch" if e["what"] == "pound" else e["what"]) == c] + [(a, b) for a, b, kc in k["timeline"] if c == kc == "dive"]
            hits.append((c, any(gap(e, (t0, t1)) <= tol for e in near)))
    return hits


def rows_of(variant):
    rows = {}
    for l in open(OUT / f"coach_{variant}.jsonl"):
        r = json.loads(l)
        if "out" in r:
            rows[r["clip"]] = r
    return rows


def report_variant(tag, keys, rows, rng, lines):
    names = [c for c in sorted(rows) if c in keys]
    K, O = [keys[c] for c in names], [rows[c]["out"] for c in names]
    perm = rng.permutation(len(names))
    perm = np.where(perm == np.arange(len(names)), np.roll(perm, 1), perm)
    P = [O[i] for i in perm]
    lines.append(f"\n===== {tag}: {len(names)} clips =====")
    rec, prec = score_events(K, O)
    rec0, _ = score_events(K, P)
    lines.append("(i) coarse events: recall at +-2 s | +-4 s | shuffled-coach control at +-2 s | median abs timing error of matches within 4 s | precision at +-2 s | +-4 s")
    allr, allr0, errs = [], [], []
    for what in EVENT_RE:
        d, d0 = [x[0] for x in rec[what]], [x[0] for x in rec0[what]]
        m4 = [x for x in d if x is not None and x <= 4]
        pr = prec[what]
        lines.append(f"  {what:14s} R2 {wilson(sum(x is not None and x <= 2 for x in d), len(d)):28s} R4 {wilson(sum(x is not None and x <= 4 for x in d), len(d)):28s} ctrl {wilson(sum(x is not None and x <= 2 for x in d0), len(d0)):28s} med|err| {med(m4):.2f}  P2 {wilson(sum(x is not None and x <= 2 for x in pr), len(pr)):26s} P4 {wilson(sum(x is not None and x <= 4 for x in pr), len(pr))}")
        allr += d
        allr0 += d0
        errs += m4
    for cause in ("water", "hit"):
        d = [x[0] for x, e in zip(rec["lost_health"], [e for k in K for e in k["events"] if e["what"] == "lost_health"]) if e["cause"] == cause]
        lines.append(f"  lost_health by cause {cause:5s} R2 {wilson(sum(x is not None and x <= 2 for x in d), len(d))}")
    core = [x[0] for w in ("entered_water", "left_water", "died", "new_level", "long_idle", "dialog") for x in rec[w]]
    lines.append(f"  visible-state events only (water in/out, death, new level, long idle, dialog): R2 {wilson(sum(x is not None and x <= 2 for x in core), len(core))}  R4 {wilson(sum(x is not None and x <= 4 for x in core), len(core))}")
    hit = [x for x in allr if x is not None]
    lines.append(f"  ALL            R2 {wilson(sum(x <= 2 for x in hit), len(allr))}  R4 {wilson(sum(x <= 4 for x in hit), len(allr))}  ctrl R2 {wilson(sum(x is not None and x <= 2 for x in allr0), len(allr0))}")
    lines.append(f"  timing: median abs error {med(errs):.2f} s over matches within 4 s; median over every event with any same-type mention in the clip {med(hit):.2f} s (n={len(hit)}); never mentioned {len(allr) - len(hit)}/{len(allr)}")
    pt = [x[1] for w in POINT for x in rec[w] if x[0] is not None and x[0] <= 4]
    lines.append(f"  point events signed error (coach minus key), matches within 4 s: median {med(pt):+.2f} s, IQR [{med(pt, 25):+.2f}, {med(pt, 75):+.2f}] (n={len(pt)})")
    secs = [r for k, o in zip(K, O) for r in per_second(k, o)]
    secs0 = [r for k, o in zip(K, P) for r in per_second(k, o)]
    lines.append("(ii) per-second class agreement")
    lines.append(f"  coach names at least one class present in that second: {wilson(sum(bool(t & s) for t, s, _ in secs), len(secs))}; shuffled control {wilson(sum(bool(t & s) for t, s, _ in secs0), len(secs0))}")
    lines.append(f"  coach names the majority class of that second:        {wilson(sum(m in s or (m == 'walk' and 'stuck' in t and 'idle' in s) for t, s, m in secs), len(secs))}; shuffled control {wilson(sum(m in s for t, s, m in secs0), len(secs0))}")
    for pol in POLICIES:
        sub = [r for c, k, o in zip(names, K, O) if c.startswith(pol) for r in per_second(k, o)]
        lines.append(f"  {pol:9s} any-class {wilson(sum(bool(t & s) for t, s, _ in sub), len(sub)):30s} majority {wilson(sum(m in s or (m == 'walk' and 'stuck' in t and 'idle' in s) for t, s, m in sub), len(sub))}")
    for c in CLASSES:
        lines.append(f"  {c:10s} recall {wilson(sum(c in s for t, s, _ in secs if c in t), sum(c in t for t, s, _ in secs)):30s} precision {wilson(sum(c in t for t, s, _ in secs if c in s), sum(c in s for t, s, _ in secs))}")
    lines.append("  what the coach says during seconds whose majority class is X (share of those seconds naming each class; several classes may be named)")
    for c in CLASSES:
        sel = [s for t, s, m in secs if m == c]
        if len(sel) >= 10:
            share = sorted(((sum(d in s for s in sel) / len(sel), d) for d in CLASSES), reverse=True)[:4]
            lines.append(f"    {c:10s} n={len(sel):4d}: " + ", ".join(f"{d} {v:.2f}" for v, d in share) + f", nothing matched {sum(not s for s in sel) / len(sel):.2f}")
    fh = [h for k, o in zip(K, O) for h in fine_hits(k, o)]
    fh0 = [h for k, o in zip(K, P) for h in fine_hits(k, o)]
    lines.append("(iii) fine motor events, recall within +-1 s: strict (point events and segments <= 3 s) | loose (any segment) | shuffled control strict")
    for w in [*FINE, "all"]:
        sel, sel0 = [h for h in fh if w in (h[0], "all")], [h for h in fh0 if w in (h[0], "all")]
        lines.append(f"  {w:7s} strict {wilson(sum(h[1] for h in sel), len(sel)):30s} loose {wilson(sum(h[2] for h in sel), len(sel)):30s} ctrl {wilson(sum(h[1] for h in sel0), len(sel0))}")
    fp = [h for k, o in zip(K, O) for h in fine_precision(k, o)]
    fp0 = [h for k, o in zip(K, P) for h in fine_precision(k, o)]
    for w in ("jump", "punch", "dive", "crouch"):
        lines.append(f"  {w:7s} precision of coach mentions (point events and segments <= 3 s; a key event of that kind within +-1 s) {wilson(sum(h[1] for h in fp if h[0] == w), sum(h[0] == w for h in fp)):28s} ctrl {wilson(sum(h[1] for h in fp0 if h[0] == w), sum(h[0] == w for h in fp0))}")
    lines.append("(iv) mistake attribution on clips with a fall into water, a hit or a death (first such event te): mistake.t in [te-3, te+0.5] | mistake.t null | regex says 'what' names it")
    tot, ok, null, named = 0, 0, 0, 0
    for k, o in zip(K, O):
        bad = [e for e in k["events"] if e["what"] in ("entered_water", "died") or (e["what"] == "lost_health" and e["cause"] == "hit")]
        if bad:
            te, mt = bad[0]["t"], o["mistake"]["t"]
            tot, null = tot + 1, null + (mt is None)
            ok += mt is not None and te - 3 <= mt <= te + 0.5
            named += bool(re.search(EVENT_RE[bad[0]["what"]] + "|water|moat|lake", o["mistake"]["what"].lower()))
    lines.append(f"  timing {wilson(ok, tot)}; null {wilson(null, tot)}; names it {wilson(named, tot)}")
    inst = [o["mistake"]["instead"].lower() for o in O]
    generic = [bool(re.search(r"front door|castle|painting", x)) for x in inst]
    local = [bool(re.search(r"bridge|path|edge|ledge|steps|stairs|shore|bank|fence|tree|slope|hill|turn|jump|swim|climb|press", x)) for x in inst]
    lines.append(f"  mistake.t null in all clips {wilson(sum(o['mistake']['t'] is None for o in O), len(O))}; mistake.t == 0 {wilson(sum(o['mistake']['t'] == 0 for o in O), len(O))}")
    lines.append(f"  'instead' names the castle door / paintings {wilson(sum(generic), len(O))}; names any local object or motor verb {wilson(sum(local), len(O))}; only the generic goal {wilson(sum(g and not l for g, l in zip(generic, local)), len(O))}")
    lines.append("(v) hallucination: clips where the coach asserts something the key excludes")
    for h, pat in HALLU_RE.items():
        bad = [c for c, k, o in zip(names, K, O) if 9 not in k["levels"] and any((m := re.search(pat, x.lower())) and not re.search(NEG, x.lower()[max(0, m.start() - 25) : m.start()]) for _, _, x, _ in sum(mentions(o), []))]
        lines.append(f"  {h:12s} {wilson(len(bad), sum(9 not in k['levels'] for k in K))}  {bad[:6]}")
    for what in ("died", "new_level", "lost_health", "dialog", "entered_water"):
        free = [(c, o) for c, k, o in zip(names, K, O) if not any(e["what"] == what for e in k["events"]) and not (what == "entered_water" and any("swim" in s for s in k["sec"]))]
        bad = [c for c, o in free if [m for m in event_mentions(o)[what] if what != "entered_water" or m[0] > 0.5]]
        lines.append(f"  {what:12s} claimed in clips without one: {wilson(len(bad), len(free))}  {bad[:6]}")
    toward = [(k["net_toward_door"], " ".join(x for _, _, x, _ in sum(mentions(o), [])).lower()) for k, o in zip(K, O) if abs(k["net_toward_door"]) > 1500 and k["levels"] == [16]]
    said = [(n > 0, bool(re.search(r"(toward|towards|to|approach\w*|closer to) the (castle|bridge|door|entrance)", x)), bool(re.search(r"away from the (castle|bridge|door|entrance)", x))) for n, x in toward]
    lines.append(f"  direction (clips with |net displacement toward the door| > 1500): coach commits in {sum(a != b for _, a, b in said)}/{len(said)}; correct when it commits {wilson(sum((t and a and not b) or (not t and b and not a) for t, a, b in said), sum(a != b for _, a, b in said))}")
    R = [rows[c] for c in names]
    wall = [r["wall_s"] for r in R]
    lines.append(f"(vii) per request: wall median {np.median(wall):.0f} s, reasoning tokens median {np.median([r['think_tokens'] for r in R]):.0f}, completion tokens median {np.median([r['completion_tokens'] for r in R]):.0f}, prefill {np.median([r['timings']['prompt_ms'] for r in R]) / 1000:.1f} s, decode {np.median([r['timings']['predicted_per_second'] for r in R]):.1f} tok/s per slot, finish_reason length: {sum(r['finish'] == 'length' for r in R)}")
    return names


def score(*variants):
    keys = {k["clip"]: k for k in map(json.loads, open(OUT / "key.jsonl"))}
    lines = []
    allrows = {v: rows_of(v) for v in variants or VARIANTS if (OUT / f"coach_{v}.jsonl").exists()}
    for v, rows in allrows.items():
        report_variant(v + " (all scored clips)", keys, rows, np.random.default_rng(0), lines)
        bad = sum(1 for l in open(OUT / f"coach_{v}.jsonl") if "out" not in json.loads(l))
        times = [json.loads(l) for l in open(OUT / f"coach_{v}.time.jsonl")] if (OUT / f"coach_{v}.time.jsonl").exists() else []
        lines.append(f"  unparsed outputs: {bad}; batches: " + "; ".join(f"{t['clips']} clips in {t['wall_s']:.0f} s on {t['servers']} GPU(s) x {t['per']} slots = {3600 * t['clips'] / t['wall_s'] / t['servers']:.0f} clips/hour per 4090" for t in times))
    common = set.intersection(*[set(r) for r in allrows.values()]) if len(allrows) > 1 else set()
    if common:
        lines.append(f"\n########## paired comparison on the {len(common)} clips every variant saw ##########")
        for v, rows in allrows.items():
            report_variant(v + " (common clips)", keys, {c: rows[c] for c in common}, np.random.default_rng(0), lines)
    lines.append("\n########## fixed text-to-class map ##########")
    tables = {"CLASS_RE (timeline 'did' -> coarse classes; fall is merged into jump; next to swim, dive needs slid|belly and walk needs walk|run)": CLASS_RE, "EVENT_RE (any item text -> event; water entry and exit are also derived from swim / non-swim segment boundaries)": EVENT_RE, "HALLU_RE": HALLU_RE, "NEG (within 25 characters before a died / lost_health / new_level / dialog / hallucination match)": {"neg": NEG}}
    for name, table in tables.items():
        lines += [name] + [f"  {k}: {v}" for k, v in table.items()]
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def sheet(name, ticks, cols, size=(320, 240)):
    z = load(name)
    tiles = [stamp(frame(z, i), i / HZ, size) for i in ticks]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    return np.vstack([np.hstack(tiles[r : r + cols]) for r in range(0, len(tiles), cols)])


def key_text(k):
    tl = []
    for a, b, c in k["timeline"]:
        if tl and tl[-1][2] == c:
            tl[-1][1] = b
        elif b - a >= 0.3:
            tl.append([a, b, c])
    return "KEY timeline: " + " ".join(f"{a:.1f}-{b:.1f}:{c}" for a, b, c in tl) + "\nKEY events: " + json.dumps(k["events"]) + "\nKEY fine: " + " ".join(f"{e['t']:.1f}:{e['what']}" for e in k["fine"])


def examples(variant="V2", n="10", seed="0"):
    keys = {k["clip"]: k for k in map(json.loads, open(OUT / "key.jsonl"))}
    rows, rng = rows_of(variant), np.random.default_rng(int(seed))
    want = [c for s in ("level", "died", "water", "health", "dialog", "stuck", "idle", "bz", "jumps", "run") for c in rng.permutation([c for c in sorted(rows) if STRATA[s](keys[c])]).tolist()[:1]]
    want = list(dict.fromkeys(want))
    want += [c for c in rng.permutation(sorted(rows)).tolist() if c not in want][: int(n) - len(want)]
    (OUT / "examples").mkdir(exist_ok=True)
    for c in want:
        cv2.imwrite(str(OUT / "examples" / f"{c}.png"), sheet(c, range(0, T, 5), 8))
        r = rows[c]
        text = f"{c}  variant {variant}\n\nCONTROLLER TRACE GIVEN TO THE COACH\n{trace(load(c)[2])}\n\nCOACH OUTPUT\n{json.dumps(r['out'], indent=1)}\n\nANSWER KEY (telemetry, never shown to the coach)\n{key_text(keys[c])}\n\nCOACH REASONING ({r['think_tokens']} tokens)\n{r['think']}\n"
        (OUT / "examples" / f"{c}.txt").write_text(text, encoding="utf-8")
    print(want)


def audit(variant="V2", n="30", seed="1"):
    keys = {k["clip"]: k for k in map(json.loads, open(OUT / "key.jsonl"))}
    rows, rng = rows_of(variant), np.random.default_rng(int(seed))
    items = []
    for c in sorted(rows):
        got = event_mentions(rows[c]["out"])
        for e in keys[c]["events"]:
            ds = [gap((e["t"], e.get("t1", e["t"])), m) for m in got[e["what"]]]
            items.append({"clip": c, "kind": "recall", "what": e["what"], "t": e["t"], "t1": e.get("t1", e["t"]), "regex_match_2s": bool(ds and min(ds) <= 2)})
        for what, ms in got.items():
            spans = [(e["t"], e.get("t1", e["t"])) for e in keys[c]["events"] if e["what"] == what]
            for m in ms:
                if what != "entered_water" or m[0] > 0.5:
                    items.append({"clip": c, "kind": "precision", "what": what, "t": m[0], "t1": m[1], "regex_match_2s": bool(spans and min(gap(m, s) for s in spans) <= 2)})
    pick = [items[i] for i in rng.permutation(len(items))[: int(n)]]
    (OUT / "audit").mkdir(exist_ok=True)
    text = []
    for j, it in enumerate(pick):
        lo, hi = max(0, int(it["t"] * HZ) - 30), min(T - 1, int(it["t1"] * HZ) + 30)
        cv2.imwrite(str(OUT / "audit" / f"{j:02d}.jpg"), sheet(it["clip"], range(lo - lo % 5, hi + 1, 5), 7, (240, 180)))
        o = rows[it["clip"]]["out"]
        near = [f"  {s['t0']}-{s['t1']}: {s['did']}" for s in o["timeline"] if s["t1"] >= lo / HZ - 1 and s["t0"] <= hi / HZ + 1] + [f"  EV {e['t']}: {e['what']}" for e in o["events"] if lo / HZ - 1 <= e["t"] <= hi / HZ + 1]
        text.append(f"--- {j:02d} {json.dumps(it)}\n" + "\n".join(near) + f"\n  MISTAKE {json.dumps(o['mistake'])}\n  {key_text(keys[it['clip']])}")
    (OUT / "audit" / "items.txt").write_text("\n".join(text), encoding="utf-8")
    json.dump(pick, open(OUT / "audit" / "items.json", "w"), indent=1)


def mistakes(variant="V2", n="20", seed="2"):
    keys = {k["clip"]: k for k in map(json.loads, open(OUT / "key.jsonl"))}
    rows, rng = rows_of(variant), np.random.default_rng(int(seed))
    bad = {c: [e for e in keys[c]["events"] if e["what"] in ("entered_water", "died") or (e["what"] == "lost_health" and e["cause"] == "hit")] for c in sorted(rows)}
    pick = [c for c in rng.permutation([c for c in bad if bad[c]]).tolist()][: int(n)]
    (OUT / "audit").mkdir(exist_ok=True)
    text = []
    for c in pick:
        te = bad[c][0]["t"]
        lo, hi = max(0, int(te * HZ) - 40), min(T - 1, int(te * HZ) + 20)
        cv2.imwrite(str(OUT / "audit" / f"mistake_{c}.jpg"), sheet(c, range(lo - lo % 5, hi + 1, 5), 7, (240, 180)))
        text.append(f"--- {c} first bad event {json.dumps(bad[c][0])}\n  MISTAKE {json.dumps(rows[c]['out']['mistake'])}\n  {key_text(keys[c])}")
    (OUT / "audit" / "mistakes.txt").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
