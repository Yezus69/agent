import collections
import json
import queue
import threading
import time
import zlib
from concurrent.futures import Future
from pathlib import Path

import cv2
import numpy as np

AFTER, WAIT, RISK, GAP, HOLD, HIST, BAND, EVERY, HEIGHT = 20, 70, 400, 30, 5, 36000, 0.9, 50, 8.0
HUD = (("band_drop", 0, 1), ("lives_drop", 1, -1), ("coin_rise", 2, 1), ("star_rise", 3, 1))
REWARD = {"success": 1.0, "partial": 0.5, "fail": 0.0}
SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["success", "partial", "fail", "abstain"]}, "word": {"type": "string"}, "one_line": {"type": "string"}},
          "required": ["verdict", "word", "one_line"], "additionalProperties": False}
INSTRUCT = "You judge short gameplay clips of a learning agent. Answer only with the requested JSON. Never run commands, never read or write files."


def safe(s, k=60):
    return "".join(c if c.isalnum() else "_" for c in str(s))[:k]


def read(run):
    rows, p = {}, Path(run) / "attempts.jsonl"
    if p.exists():
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            rows.setdefault(r["id"], {}).update(r)
    return list(rows.values())


def number(run):
    out = collections.Counter()
    for r in read(run):
        g, _, k = str(r.get("id", "")).rpartition("#")
        if k.isdigit():
            out[g] = max(out[g], int(k))
    return out


def hud_events(obs):
    h = [(t, x) for t, _, _, x in obs if x[0] >= 0]
    out = {}
    for name, c, sign in HUD:
        v = [(t, max(x[c], 1) if c == 0 else x[c]) for t, x in h if x[c] >= 0]
        runs, k = [], 0
        while k < len(v):
            j = k
            while j < len(v) and v[j][1] == v[k][1]:
                j += 1
            runs.append((v[k][0], v[k][1], j - k))
            k = j
        hit = next((t for t, x, m in runs if runs and sign * (x - runs[0][1]) > 0 and m >= HOLD), None)
        if hit is not None:
            out[name] = int(hit)
    return out


def senses(obs):
    foot = [(t, f) for t, _, f, _ in obs if f is not None]
    v0 = next((f[1] for _, f in foot if f[2] > 0.5), None)
    air = next((k for k, (_, f) in enumerate(foot) if f[4] > 0.5), None)
    land = next((k for k in range(air + 1, len(foot)) if foot[k][1][3] > 0.5), None) if air is not None else None
    gain = None if v0 is None or land is None or foot[land][1][2] <= 0.5 else round(float(v0 - foot[land][1][1]), 1)
    landed, hud = gain is not None and gain > HEIGHT, hud_events(obs)
    event = foot[land][0] if landed else min(hud.values()) if hud else None
    word = "landed_higher" if landed else "landed" if land is not None else "airborne" if air is not None else "grounded"
    return {"own_landed": landed, "own_height_gain": gain, "own_box_change": None, "own_hud": hud, "own_reward": 1.0 if landed else 0.0, "own_word": word, "event": event}


def window(a):
    return a["tick0"] - 10, max(a["tick0"] + 40, a["tick1"] + AFTER)


def unjpeg(b):
    return np.ascontiguousarray(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1])


def strip(clip, a, k=10):
    z = np.load(clip)
    t, jp, off = z["tick"], z["jpg"], z["off"]
    lo, hi = window(a)
    m = np.flatnonzero((t >= lo) & (t <= hi))
    if not len(m):
        return [], []
    m = m[np.unique(np.linspace(0, len(m) - 1, min(k, len(m))).round().astype(int))]
    return [unjpeg(jp[off[j]:off[j + 1]].tobytes()) for j in m], [(int(t[j]) - a["tick0"]) / 10 for j in m]


def card(img, label, hw=(240, 320)):
    img = img if img.shape[:2] == hw else cv2.resize(img, hw[::-1])
    bar = np.zeros((18, img.shape[1], 3), np.uint8)
    cv2.putText(bar, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def compose(goal, frames, times):
    out = [card(goal, "GOAL (the moment the agent was practising)")] if goal is not None else []
    cards = [card(f, f"frame {j + 1}  t={s:+.1f}s") for j, (f, s) in enumerate(zip(frames, times))]
    for j in range(0, len(cards), 2):
        pair = cards[j:j + 2]
        out.append(np.hstack([pair[0], np.full((pair[0].shape[0], 6, 3), 128, np.uint8), pair[1]]) if len(pair) == 2 else pair[0])
    return [cv2.resize(x, (x.shape[1] * 2, x.shape[0] * 2), interpolation=cv2.INTER_NEAREST) for x in out]


def prompt(game, name, note, times, goal=True):
    lead = "Image 1 is the GOAL: a remembered moment the agent was told to practise reaching or doing" + (f" ('{name}')" if name else "") + (f"; the player's note for it: \"{note}\". " if note else ". ") if goal else ""
    first = 2 if goal else 1
    return (f"These images show {game} played by a learning agent. {lead}Images {first}-{first + (len(times) + 1) // 2 - 1} are {len(times)} frames of ONE ATTEMPT in time order, two frames per image "
            f"side by side (left = earlier, right = later), each with its number and time in the black bar above it; t=0 is when the agent started the attempt (a short burst of "
            f"button presses), frames before t=0 are context, the last frame is at t={times[-1]:+.1f} s.\n"
            "What happened in this attempt relative to the goal? Answer as JSON:\n"
            "- verdict: success (the attempt did what the goal shows or the note describes), partial (it did part of it or came close), fail (it did not), "
            "abstain (the frames do not let you tell).\n"
            "- word: one word for what you saw the player character do or what happened to it.\n"
            "- one_line: one sentence describing the attempt.\n"
            "Abstain rather than guess when you are unsure.")


class Fake:
    def __init__(self, delay=0.2, weekly=10, seed=0):
        self.delay, self.weekly, self.seed, self.calls, self.texts = delay, weekly, seed, 0, []

    def meter(self):
        return self.weekly

    def ask(self, text, frames=(), schema=None, key=None, model=None, **kw):
        f, self.calls = Future(), self.calls + 1
        self.texts.append(text)
        v = ("success", "partial", "fail", "fail", "abstain")[zlib.crc32(f"{self.seed}{key}".encode()) % 5]

        def go():
            time.sleep(self.delay)
            f.set_result({"verdict": v, "word": {"success": "pound", "partial": "jump", "fail": "walk", "abstain": "unclear"}[v], "one_line": f"fake {len(frames)} images"})
        threading.Thread(target=go, daemon=True).start()
        return f

    def close(self, final=True):
        pass


class Judge:
    def __init__(self, client, model, cap=200, random=150, audit=None, audit_model="gpt-6.1-sol", audit_hour=20, audit_max=200, weekly=95, flight=4, effort="medium",
                 frames=10, game="a video game", seed=0, clock=time.time, wait=60.0):
        self.client, self.model, self.cap, self.random, self.audit, self.audit_model = client, model, cap, random, audit, audit_model
        self.audit_hour, self.audit_max, self.weekly, self.flight, self.effort, self.frames, self.game = audit_hour, audit_max, weekly, flight, effort, frames, game
        self.rng, self.clock, self.lock, self.wait = np.random.default_rng(seed + 5), clock, threading.Lock(), wait
        self.q, self.qa = queue.Queue(64), queue.Queue(16)
        self.seen, self.picks, self.judged, self.audits, self.t0, self.threads, self.halt = collections.deque(), collections.deque(), collections.deque(), collections.deque(), None, [], False
        self.count, self.audited = collections.Counter(), 0

    def start(self, run):
        self.run, self.dir, self.t0 = Path(run).resolve(), Path(run).resolve() / "judge", self.clock()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run / "attempts.jsonl"
        self.threads = [threading.Thread(target=self.work, args=(self.q, self.primary), daemon=True) for _ in range(self.flight)]
        self.threads += [threading.Thread(target=self.work, args=(self.qa, self.second), daemon=True)] if self.audit is not None else []
        for t in self.threads:
            t.start()

    def write(self, r, name=None):
        with self.lock:
            with open(self.dir / name if name else self.path, "a") as fh:
                fh.write(json.dumps(r) + "\n")

    def rate(self, dq, now, hour=3600.0):
        while dq and now - (dq[0][0] if isinstance(dq[0], tuple) else dq[0]) > hour:
            dq.popleft()
        return len(dq) * hour / max(600.0, min(hour, now - self.t0))

    def select(self, a, flags):
        with self.lock:
            now = self.clock()
            self.seen.append(now)
            q = min(1.0, self.random / max(self.rate(self.seen, now), 1e-9))
            self.rate(self.picks, now)
            rand = sum(lane == "random" for _, lane in self.picks)
            lane = None
            if self.rng.random() < q and rand < self.random:
                lane = "random"
            elif (a.get("near") or flags) and len(self.picks) - rand < self.cap - self.random and len(self.picks) < self.cap:
                lane = "near" if a.get("near") else "flag"
            if lane:
                self.picks.append((now, lane))
                self.count["picked_" + lane] += 1
            return lane, round(q, 4)

    def offer(self, line, goal):
        try:
            self.q.put_nowait((line, goal, None))
        except queue.Full:
            self.count["skip_backlog"] += 1
            self.write({"id": line["id"], "vlm": {"verdict": "skipped", "why": "backlog", "judge": self.model}})

    def work(self, q, fn):
        while True:
            try:
                item = q.get(timeout=0.2)
            except queue.Empty:
                if self.halt:
                    return
                continue
            try:
                fn(*item)
            except Exception as e:
                self.count["errors"] += 1
                self.write({"id": item[0]["id"], "vlm" if fn == self.primary else "audit": {"verdict": "error", "why": f"{type(e).__name__}: {str(e)[:100]}"}})
            finally:
                q.task_done()

    def images(self, line, goal):
        clip, t = Path(line["clip"]), self.clock()
        while not clip.exists() and self.clock() - t < self.wait and not self.halt:
            time.sleep(0.1)
        if not clip.exists():
            return None
        frames, times = strip(clip, line, self.frames)
        if not frames:
            return None
        ex = None if goal is None or goal.get("jpg") is None else unjpeg(goal["jpg"])
        paths = []
        for k, im in enumerate(compose(ex, frames, times)):
            paths.append(self.dir / f"{safe(line['id'], 90)}_{k}.jpg")
            cv2.imwrite(str(paths[-1]), np.ascontiguousarray(im[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        return prompt(self.game, (goal or {}).get("name", ""), (goal or {}).get("note", ""), times, ex is not None), paths

    def call(self, client, model, line, text, paths, tag):
        m0 = client.meter()
        if m0 is not None and m0 >= self.weekly:
            self.count[f"skip_meter_{tag}"] += 1
            return None, {"verdict": "skipped", "why": f"meter {m0} >= {self.weekly}", "judge": model, "meter0": m0}
        t0 = time.time()
        try:
            ans = client.ask(text, paths, schema=SCHEMA, effort=self.effort, key=f"judge:{tag}:{line['id']}", model=model, scale=1, cap=self.weekly, timeout=300.0).result(400)
        except Exception as e:
            ans = {"error": f"{type(e).__name__}: {str(e)[:100]}"}
        m1, dt = client.meter(), round(time.time() - t0, 2)
        self.write({"id": line["id"], "tag": tag, "judge": model, "time": round(time.time(), 2), "secs": dt, "meter0": m0, "meter1": m1, "prompt": text, "images": [str(p) for p in paths], "answer": ans}, "calls.jsonl")
        v = ans.get("verdict") if isinstance(ans, dict) and ans.get("verdict") in ("success", "partial", "fail", "abstain") else "error"
        self.count[f"{tag}_{v}"] += 1
        return ans, {"verdict": v, "reward": REWARD.get(v), "word": ans.get("word") if v != "error" else None, "judge": model, "one_line": ans.get("one_line") if v != "error" else None,
                     "meter0": m0, "meter1": m1, "secs": dt}

    def primary(self, line, goal, _):
        got = self.images(line, goal)
        if got is None:
            self.count["skip_noclip"] += 1
            self.write({"id": line["id"], "vlm": {"verdict": "skipped", "why": "no clip", "judge": self.model}})
            return
        _, r = self.call(self.client, self.model, line, *got, "vlm")
        self.write({"id": line["id"], "vlm": r | {"at": round(time.time(), 2)}})
        if self.audit is None or r["verdict"] == "skipped":
            return
        with self.lock:
            now = self.clock()
            self.judged.append(now)
            qa = min(1.0, self.audit_hour / max(self.rate(self.judged, now), 1e-9))
            self.rate(self.audits, now)
            if self.audited >= self.audit_max or len(self.audits) >= self.audit_hour or self.rng.random() >= qa:
                return
            self.audits.append(now)
            self.audited += 1
        try:
            self.qa.put_nowait((line, got, round(qa, 4)))
        except queue.Full:
            self.count["skip_audit_backlog"] += 1

    def second(self, line, got, qa):
        _, r = self.call(self.audit, self.audit_model, line, *got, "audit")
        self.write({"id": line["id"], "audit": r | {"q": qa, "at": round(time.time(), 2)}})

    def stats(self):
        return {"judge_queue": self.q.qsize(), "audit_queue": self.qa.qsize(), "audited": self.audited} | {"judge_" + k: v for k, v in self.count.items()}

    def close(self, wait=120.0):
        t = time.time()
        while (self.q.unfinished_tasks or self.qa.unfinished_tasks) and time.time() - t < wait:
            time.sleep(0.2)
        self.halt = True
        for th in self.threads:
            th.join(max(1.0, wait - (time.time() - t)))
        for c in (self.client, self.audit):
            if c is not None and hasattr(c, "close"):
                c.close()


class Attempts:
    def __init__(self, run, n, base=0, tick0=0, late=0, judge=None, hz=10.0):
        self.run, self.n, self.base, self.tick0, self.late, self.judge, self.hz = Path(run), n, base, tick0, late, judge, hz
        self.path, self.lock = self.run / "attempts.jsonl", judge.lock if judge is not None else threading.Lock()
        self.open, self.new, self.wait, self.goals, self.back, self.band = {}, {}, [], {}, collections.defaultdict(list), {}
        self.on, self.last, self.d = np.full(n, -10 ** 9), np.full(n, -10 ** 9), np.zeros(n, bool)
        self.err, self.ps, self.count = [collections.deque(maxlen=HIST) for _ in range(n)], {}, collections.Counter()

    def write(self, r, name="attempts.jsonl"):
        with self.lock:
            with open(self.run / name, "a") as fh:
                fh.write(json.dumps(r) + "\n")

    def goal(self, i, gid, name, note, frame):
        ok, jp = cv2.imencode(".jpg", np.ascontiguousarray(frame[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90]) if frame is not None else (False, None)
        self.goals[i] = {"goal": gid, "name": name, "note": note or "", "jpg": jp.tobytes() if ok else None}

    def threshold(self, g, tick):
        c = self.band.get(g)
        if c is None or tick - c[1] >= EVERY:
            v = self.ps.get(g)
            c = (float(np.quantile(np.fromiter(v, float, len(v)), BAND)) if v is not None and len(v) >= 100 else None, tick)
            self.band[g] = c
        return c[0]

    def sense(self, tick, d, died, meter):
        risk = (np.asarray(meter) == 255) | (np.asarray(meter) == 6)
        self.on = np.where(risk & (tick - self.last > GAP), tick, self.on)
        self.last = np.where(risk, tick, self.last)
        self.d = np.asarray(d, bool)
        for i in np.flatnonzero((self.d & (tick > self.tick0)) | np.asarray(died, bool)):
            t, why = (tick, "reset") if self.d[i] else (int(self.on[i]) if tick - self.last[i] <= RISK else tick - self.late, "death")
            self.back[i].append((t, why))
            if i in self.open:
                self.open[i]["death_tick"] = t
            for a in [a for a in self.wait if a["body"] == i]:
                if t <= a["tick1"] + AFTER:
                    a["end"], a["death_tick"] = why, t
                self.close(a)

    def begin(self, i, tick, goal, attempt, p, clip, ticks):
        th, g = self.threshold(goal, tick), self.goals.get(i) if (self.goals.get(i) or {}).get("goal") == goal else None
        self.new[i] = {"id": f"{goal}#{attempt}", "body": int(i), "goal": goal, "attempt": int(attempt), "name": (g or {}).get("name", ""), "tick0": int(tick) + 1,
                        "row0": int(self.base + tick + 1 - self.tick0), "len": int(ticks), "pads": [], "p0": round(float(p), 4), "band": None if th is None else round(th, 4),
                        "near": bool(th is not None and p >= th), "clip": str(Path(clip).resolve()), "_goal": g, "_obs": []}
        self.count["begun"] += 1

    def cut(self, i, why):
        a = self.new.get(i) or self.open.get(i)
        if a is not None and "_cut" not in a:
            a["_cut"] = "reset" if why == "death" and self.d[i] else why

    def step(self, tick, own, busy, pads, err, foot, hud, p, cmd, gid):
        for i in range(self.n):
            if np.isfinite(err[i]):
                self.err[i].append(float(err[i]))
            if cmd[i] and gid[i] is not None:
                self.ps.setdefault(gid[i], collections.deque(maxlen=HIST)).append(float(p[i]))
        for i, a in list(self.open.items()):
            if own[i] and tick >= a["tick0"]:
                a["pads"].append([int(x) for x in pads[i]])
                a["tick1"] = int(tick)
            if not busy[i] or "_cut" in a or i in self.new:
                self.finish(i, a)
        for i, a in list(self.new.items()):
            self.open[i] = a
            if not busy[i] or "_cut" in a:
                self.finish(i, a)
        self.new = {}
        for a in list(self.open.values()) + self.wait:
            i = a["body"]
            if a["tick0"] - 1 <= tick <= a.get("tick1", tick) + AFTER:
                a["_obs"].append((int(tick), float(err[i]), [float(x) for x in foot[i]] if foot is not None else None, [int(x) for x in hud[i]]))
        for a in list(self.wait):
            i = a["body"]
            if a["end"] in ("death", "reset") or (tick >= a["tick1"] + AFTER + self.late and (self.last[i] < a["tick0"] or tick - self.last[i] > WAIT or tick >= a["tick1"] + AFTER + RISK)):
                self.close(a)
        for i in [i for i in list(self.back) if self.back[i]]:
            if cmd[i] and gid[i] is not None and (th := self.threshold(gid[i], tick)) is not None and p[i] >= th:
                for t, why in self.back.pop(i):
                    self.write({"body": int(i), "death_tick": int(t), "why": why, "goal": gid[i], "arrive_tick": int(tick), "secs": round((tick - t) / self.hz, 1), "p": round(float(p[i]), 4), "band": round(th, 4)}, "returns.jsonl")

    def finish(self, i, a):
        a["end"] = "chunk" if len(a["pads"]) >= a["len"] else a.get("_cut", "chunk")
        a.setdefault("tick1", a["tick0"] - 1)
        a["row1"] = int(self.base + a["tick1"] - self.tick0)
        del self.open[i]
        self.wait.append(a)

    def flags(self, a, own):
        o, i, out = a["_obs"], a["body"], []
        e = np.array([x[1] for x in o if x[0] >= a["tick0"]], float)
        h = np.array(self.err[i], float)
        if len(h) >= 100 and np.isfinite(e).any() and np.nanmax(e) > np.percentile(h, 95):
            out.append("err")
        if own["own_word"] in ("landed", "landed_higher"):
            out.append("land")
        if own["own_hud"]:
            out.append("hud")
        return out

    def close(self, a):
        if a in self.wait:
            self.wait.remove(a)
        own = senses(a["_obs"])
        flags = self.flags(a, own)
        lane, q = self.judge.select(a, flags) if self.judge is not None else (None, None)
        line = {"id": a["id"], "body": a["body"], "goal": a["goal"], "row0": a["row0"], "row1": a["row1"], "end": a["end"], "reward": own["own_reward"], "word": own["own_word"], "judge": "own"}
        line |= {k: v for k, v in a.items() if k not in line and not k.startswith("_") and k != "len"} | own
        line |= {"event_row": None if own["event"] is None else int(a["row0"] + own["event"] - a["tick0"]), "flags": flags, "lane": lane, "sampled_random": lane == "random", "q": q, "vlm": None, "audit": None}
        self.write(line)
        self.count["end_" + a["end"]] += 1
        self.count["own_" + own["own_word"]] += 1
        if lane:
            self.judge.offer(line, a["_goal"])
    def flush(self, tick):
        for i in list(self.open):
            self.cut(i, "censored")
        self.step(tick, np.zeros(self.n, bool), np.zeros(self.n, bool), np.zeros((self.n, 1), int), np.full(self.n, np.nan), None, np.full((self.n, 4), -1), np.zeros(self.n), np.zeros(self.n, bool), [None] * self.n)
        for a in list(self.wait):
            self.close(a)
        for i in list(self.back):
            for t, why in self.back.pop(i):
                self.write({"body": int(i), "death_tick": int(t), "why": why, "goal": None, "arrive_tick": None, "secs": None}, "returns.jsonl")

    def stats(self):
        return {"attempts_" + k: v for k, v in self.count.items()} | {"attempts_open": len(self.open) + len(self.wait)}
