import json
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from couch.agent.avatar import Avatar
from couch.agent.explore import FULL, NEUTRAL, SXY, wrap
from couch.agent.reward import mass
from couch.agent.spot import Spot

CHECK = ("This is one 640x480 frame from Super Mario 64. Judge each statement about THIS frame only and answer JSON only, a list of {n} booleans in order: {statements}. "
         "Be strict: true only when it is clearly visible in the frame.")


def stick(du, gain=120.0):
    err = wrap(np.arctan2(SXY[FULL, 0], SXY[FULL, 1]) - np.arctan2(du, gain))
    return int(FULL[np.argmin(np.abs(err))])


BACK = int(FULL[np.argmin(np.abs(wrap(np.arctan2(SXY[FULL, 0], SXY[FULL, 1]) - np.pi)))])


class Plan:
    def __init__(self, n, spec, buttons, log, seed=0, device="cuda", ask=None, workers=4, cap=4000, after=12, hold=8, radius=(15.0, 90.0), far=(5.0, 80.0), pay=10.0, touch=0.5, touch_cap=30, approach=2.0):
        self.n, self.spec, self.log, self.after, self.hold, self.radius, self.far_range, self.pay_each, self.touch, self.touch_cap, self.approach = n, spec, log, after, hold, radius, far, pay, touch, touch_cap, approach
        self.det = {k: (Spot(v["detector"], device), float(v.get("thr", 0.5))) for k, v in spec["objects"].items()}
        self.run = {k: np.zeros(n, int) for k in self.det}
        self.ctx = {k: (Avatar(v["probe"], device), float(v.get("least", 3.0)), int(v.get("window", 200)), int(v.get("sightings", 3))) for k, v in spec.get("context", {}).items()}
        self.sight = {k: np.zeros((n, w), bool) for k, (_, _, w, _) in self.ctx.items()}
        self.size, self.wtime = {k: np.zeros((n, 8)) for k in self.ctx}, np.zeros(n, int)
        self.best = {k: np.zeros(n) for k in list(self.det) + list(self.ctx)}
        self.geo, self.ep = [{} for _ in range(n)], np.zeros(n, int)
        self.feet = Spot(spec["avatar"], device)
        self.verbs = {k: np.array([[b in s.split("+") for b in buttons] for s in v], np.int64) for k, v in spec["verbs"].items()}
        self.steps = spec["steps"]
        self.rng = np.random.default_rng([seed, 5])
        self.step, self.count, self.busy, self.wait, self.clock = np.zeros(n, int), np.zeros(n, int), np.full(n, -1), np.zeros(n, int), np.zeros(n, int)
        self.verb, self.r, self.far, self.seg, self.touched = [None] * n, self.rng.uniform(*radius, n), self.rng.uniform(*far, n), np.full(n, -1), np.zeros(n, int)
        self.driving, self.back, self.pay, self.due = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, np.float32), np.full(n, -1)
        self.ask, self.pool, self.pending, self.calls, self.cap = ask, ThreadPoolExecutor(workers), {}, 0, cap
        self.dir = Path(tempfile.mkdtemp(prefix="plan_"))
        self.confirmed, self.window = [], []
        self.fu, self.fv = np.full(n, 160.0), np.full(n, 160.0)

    def reset(self, i):
        self.step[i], self.count[i], self.busy[i], self.wait[i], self.seg[i], self.touched[i], self.due[i], self.driving[i], self.back[i] = 0, 0, -1, 0, -1, 0, -1, False, False
        self.r[i], self.far[i], self.wtime[i] = self.rng.uniform(*self.radius), self.rng.uniform(*self.far_range), 0
        for k in self.run:
            self.run[k][i] = 0
        for k in self.sight:
            self.sight[k][i] = False
        for k in self.best:
            self.best[k][i] = 0.0

    def judge(self, frame, statements):
        from PIL import Image

        from couch.agent.label import ask

        p = self.dir / f"{uuid.uuid4().hex}.png"
        Image.fromarray(frame).resize((frame.shape[1] * 2, frame.shape[0] * 2), Image.NEAREST).save(p)
        a = (self.ask or ask)(p, CHECK.format(n=len(statements), statements=json.dumps(statements)), tag="check", timeout=3)
        p.unlink(missing_ok=True)
        return [bool(x) for x in a] if isinstance(a, list) and len(a) == len(statements) else None

    def __call__(self, act, frames, patches, d, on):
        n = len(frames)
        self.clock = np.where(d, 0, self.clock + 1)
        for i in np.flatnonzero(d):
            self.reset(i)
            self.ep[i] += 1
        self.busy[~on] = -1
        det, score = {}, {}
        for k, (s, thr) in self.det.items():
            p, base, h = s(patches)
            p = p.cpu().numpy()
            seen = p >= thr
            self.run[k] = np.where(seen, self.run[k] + 1, 0)
            det[k] = (seen, base.cpu().numpy(), h.cpu().numpy())
            score[k] = np.where(seen, p, 0.0)
        for k, (a, least, w, _) in self.ctx.items():
            m = mass(a.prob(patches).float()).cpu().numpy()
            hit = m >= least
            if a.g is not None:
                hit &= (a.gate(patches) > 0.5).cpu().numpy()
            self.sight[k][np.arange(n), self.clock % w] = hit
            self.size[k][np.arange(n), self.clock % 8] = np.where(hit, m, 0.0)
            score[k] = np.where(hit, np.minimum(m / least, 2.0), 0.0)
        pf, feet, _ = self.feet(patches)
        pf, feet = pf.cpu().numpy(), feet.cpu().numpy()
        ok = pf >= self.feet.thr
        self.fu, self.fv = np.where(ok, feet[:, 0], self.fu), np.where(ok, feet[:, 1], self.fv)
        out = act.cpu().numpy().copy()
        self.pay[:] = 0
        self.driving[:] = False
        for i in np.flatnonzero(on & ~d):
            if self.step[i] >= len(self.steps):
                continue
            st = self.steps[self.step[i]]
            if "wait" in st:
                s = self.size[st["wait"]][i]
                now = s[self.clock[i] % 8]
                self.wtime[i] += 1
                if (0 < now < 0.8 * s.max()) or self.wtime[i] >= int(st.get("timeout", 40)):
                    self.step[i], self.wtime[i] = self.step[i] + 1, 0
                out[i, 0], out[i, 1:] = NEUTRAL, 0
                self.driving[i] = True
                continue
            obj = st.get("goto") or st.get("near")
            seen, base, _ = det[obj]
            for name in (obj, st.get("context")):
                if name and score[name][i] > self.best[name][i]:
                    self.pay[i] += self.approach * (score[name][i] - self.best[name][i])
                    self.best[name][i] = score[name][i]
            rr, ff = st.get("radius", self.radius), st.get("far", self.far_range)
            self.r[i], self.far[i] = min(max(self.r[i], rr[0]), rr[1]), min(max(self.far[i], ff[0]), ff[1])
            du, dv = base[i, 0] - self.fu[i], self.fv[i] - base[i, 1]
            c = st.get("context")
            firm = self.run[obj][i] >= 5 and (c is None or self.sight[c][i].sum() >= self.ctx[c][3])
            seen = seen & (self.run[obj] >= 2)
            atop = firm and abs(du) < 20 and -45 < dv < 8
            near = firm and abs(du) < self.r[i] and ((-45 < dv <= self.far[i]) if st.get("ground", True) else dv > 30)
            close = firm and st.get("ground", True) and -45 < dv < self.far[i] - 15
            if st.get("near") and atop and self.touched[i] < self.touch_cap:
                self.pay[i] += self.touch
                self.touched[i] += 1
            if self.busy[i] >= 0:
                v = self.verbs[self.verb[i]]
                out[i, 0], out[i, 1:1 + v.shape[1]] = NEUTRAL if (atop or not seen[i]) else stick(du), v[self.busy[i]]
                self.busy[i] = self.busy[i] + 1 if self.busy[i] + 1 < len(v) else -1
                self.driving[i] = True
                if self.busy[i] < 0:
                    self.due[i] = self.clock[i] + self.after if "check" in st else -1
                continue
            if self.due[i] >= 0 or self.wait[i] > 0:
                if self.due[i] >= 0 and self.clock[i] >= self.due[i] and (ok[i] or self.clock[i] >= self.due[i] + 10) and i not in self.pending and self.calls < self.cap:
                    self.pending[i] = (self.pool.submit(self.judge, frames[i].copy(), st["check"]), self.step[i], self.seg[i], self.clock[i])
                    self.calls, self.due[i] = self.calls + 1, -1
                self.wait[i] = max(self.wait[i] - 1, 0)
                out[i, 0], out[i, 1:] = NEUTRAL, 0
                self.driving[i] = True
                continue
            if "goto" in st:
                if seen[i]:
                    out[i, 0], out[i, 1:] = stick(du), 0
                    self.driving[i] = True
                    verb = st.get("verb_near")
                    if near and verb:
                        self.busy[i], self.verb[i], self.seg[i] = 0, verb, self.clock[i]
                    elif near:
                        self.step[i], self.count[i] = self.step[i] + 1, 0
                continue
            if seen[i]:
                self.driving[i] = True
                if self.back[i] and close:
                    out[i, 0], out[i, 1:] = BACK, 0
                    continue
                self.back[i] = False
                out[i, 0], out[i, 1:] = stick(du), 0
                if near:
                    self.busy[i], self.verb[i], self.seg[i] = 0, st["do"], self.clock[i]
                    self.geo[i] = {"du": round(float(du), 1), "dv": round(float(dv), 1), "r": round(float(self.r[i]), 1), "far": round(float(self.far[i]), 1)}
        for i, (f, step, seg, tick) in list(self.pending.items()):
            if not f.done():
                continue
            del self.pending[i]
            try:
                ans = f.result()
            except Exception:
                ans = None
            st = self.steps[step]
            row = {"env": int(i), "ep": int(self.ep[i]), "tick": int(tick), "step": int(step), "verb": st.get("do") or st.get("verb_near"), "answer": ans, **self.geo[i]}
            self.window.append(row)
            with open(self.log, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            if ans is None or self.step[i] != step:
                continue
            good = [k for k, a in enumerate(ans) if a]
            if good:
                self.pay[i] += self.pay_each * len(good)
                self.confirmed.append((int(i), int(seg), int(tick)))
            if st.get("advance", 0) in good:
                self.count[i] += 1
                if self.count[i] >= int(st.get("repeat", 1)):
                    self.step[i], self.count[i] = self.step[i] + 1, 0
            self.wait[i], self.back[i] = self.hold, not good
            self.r[i], self.far[i] = self.rng.uniform(*self.radius), self.rng.uniform(*self.far_range)
        return torch.as_tensor(out, device=act.device), self.driving.copy()

    def label(self, i):
        return f"p{self.step[i]}{'V' if self.busy[i] >= 0 else ''}"

    def stats(self):
        w, self.window = self.window, []
        return {"checks": len(w), "confirmed": sum(1 for r in w if r["answer"] and any(r["answer"])), "advanced": sum(1 for r in w if r["answer"] and r["answer"][self.steps[r["step"]].get("advance", 0)]),
                "calls": self.calls, "steps": np.bincount(self.step, minlength=len(self.steps) + 1).tolist()}
