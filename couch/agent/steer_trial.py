import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def picture(frame):
    return cv2.resize(frame, (96, 72), interpolation=cv2.INTER_AREA)


def pixels(image):
    return cv2.resize(image[9:67, 4:92], (12, 9), interpolation=cv2.INTER_AREA).reshape(-1).astype(np.float32) / 255


class SteerTrial:
    def __init__(self, pair_file, n, seed, run_dir, arms=("motor", "off", "shuffle")):
        with np.load(pair_file, allow_pickle=False) as p:
            self.p = {k: p[k] for k in p.files}
        self.arms = tuple(arms)
        if not self.arms or len(set(self.arms)) != len(self.arms) or set(self.arms)-{"motor", "off", "shuffle"}:
            raise ValueError(self.arms)
        self.rng = np.random.default_rng([seed, 12451])
        self.n = n
        self.run = Path(run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        self.out = open(self.run/"steer_trials.jsonl", "x", buffering=1)
        self.blocks, self.open = {}, {}
        self.idle = np.zeros(n, np.int64)
        self.last_x = self.last_lid = self.last_lit = self.goals = None
        self.number = 0

    def log(self, data):
        self.out.write(json.dumps(data, separators=(",", ":")) + "\n")

    def close(self, tick):
        for b, tr in self.open.items():
            if not tr["scored"]:
                self.log(dict(event="end", id=tr["id"], body=b, tick=int(tick), actual=-1, why="end_of_run"))
            self.log(dict(event="followup", id=tr["id"], body=b, tick=int(tick), alive_ticks=int(tick-tr["t"]), censored=True))
        self.open.clear()
        self.out.close()

    def draw(self, b, k):
        key = (b, k)
        if not self.blocks.get(key):
            self.blocks[key] = list(self.rng.permutation(len(self.arms)*2))
        val = int(self.blocks[key].pop())
        return self.arms[val//2], val%2

    def stratum(self, e, x, past):
        p = self.p
        sim = e @ p["starts"].T
        dist = np.sqrt(np.mean((x[:,None]-p["raw_starts"])**2, axis=2))
        motion = np.sqrt(np.mean((x-past)**2, axis=1))
        fit = (sim >= p["start_cos"]) & (dist <= p["start_dist"]) & (motion[:,None] >= p["min_motion"])
        sim = np.where(fit, sim, -2)
        return np.where(fit.any(axis=1), sim.argmax(axis=1), -1)

    def classify(self, k, change):
        q = float(change @ self.p["axis"][k])
        lower, upper = self.p["edges"][k]
        label = 0 if q <= lower else 1 if q >= upper else -1
        return label, q

    def save_pair(self, tr, final):
        path = self.run/"steer_frames"
        path.mkdir(exist_ok=True)
        img = np.concatenate([tr["img"], final], axis=1)[:,:,::-1]
        cv2.imwrite(str(path/f'{tr["id"]:06d}.jpg'), img)

    @torch.no_grad()
    def step(self, tick, frames, e_now, lid, lit, late=None):
        if self.goals is None:
            self.goals = torch.zeros_like(e_now)
        active = np.zeros(self.n, bool)
        snap = tick % 10 == 0
        if snap:
            imgs = [picture(f) for f in frames]
            x = np.stack([pixels(i) for i in imgs])
        for b, tr in list(self.open.items()):
            age = tick - tr["t"]
            crossed = tr["lid"] != int(lid[b])
            if late is not None and 0 < age <= 10:
                tr["late"] += int(late[b])
            if not tr["scored"] and (crossed or age >= 10):
                label, q, why = -1, None, "boundary" if crossed else "unreadable"
                if not crossed and snap and lit[b]:
                    label,q = self.classify(tr["pair"], x[b]-tr["x"])
                    why = "reached" if label >= 0 else "ambiguous"
                self.log(dict(event="end", id=tr["id"], body=b, tick=tick, actual=label, score=q, why=why, late=tr["late"]))
                if snap:
                    self.save_pair(tr, imgs[b])
                tr["scored"] = True
            if crossed or age >= 30:
                self.log(dict(event="followup", id=tr["id"], body=b, tick=tick, alive_ticks=age, boundary=crossed, censored=False))
                del self.open[b]
            elif age < 9 and lit[b] and tr["arm"] != "off":
                active[b] = True
        if snap:
            if self.last_x is not None:
                strata = self.stratum(e_now.detach().float().cpu().numpy(), x, self.last_x)
                eligible = (strata >= 0) & lit & self.last_lit & (self.last_lid == lid) & (tick >= self.idle)
                for b_ in np.flatnonzero(eligible):
                    b, pair = int(b_), int(strata[b_])
                    k = int(self.p["group"][pair])
                    if b in self.open:
                        continue
                    arm, goal = self.draw(b,k)
                    delivered = int(self.rng.integers(2)) if arm == "shuffle" else goal
                    target = torch.as_tensor(self.p["delta"][pair,delivered],device=e_now.device)
                    self.goals[b] = F.normalize(e_now[b].float()+target, dim=0)
                    tr = dict(id=self.number, t=tick, k=k, pair=pair, body=b, arm=arm, goal=goal, delivered=delivered, lid=int(lid[b]))
                    self.log(dict(event="start", **tr))
                    self.number += 1
                    self.open[b] = dict(tr,x=x[b].copy(),img=imgs[b],scored=False,late=0)
                    self.idle[b] = tick+50
                    active[b] = arm != "off"
            self.last_x, self.last_lid, self.last_lit = x, np.asarray(lid).copy(), np.asarray(lit).copy()
        return self.goals, torch.as_tensor(active,device=e_now.device)
