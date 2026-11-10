from dataclasses import dataclass

import cv2
import numpy as np
import torch

from couch.agent.see import CELL, GH, GW, D


@dataclass
class Body:
    seen: bool
    xy: np.ndarray
    feet: np.ndarray
    h: float
    disp: float
    mask: np.ndarray
    score: float
    v: np.ndarray


class Self:
    def __init__(self, device, buttons, reps=3, wait=13):
        self.dev = torch.device(device)
        self.plan = [(b, k) for _ in range(reps) for b in buttons for k in range(2 + wait)]
        self.wait, self.i = wait, 0
        self.ref = self.ref_tok = self.change = None
        self.masks, self.toks = [], []
        self.w = self.mu = None
        self.b = 0.0
        self.X, self.Y = [], []
        self.last = None
        self.known = False
        self.n_fit = 0

    def discover(self, obs):
        if self.i >= len(self.plan):
            return None
        b, k = self.plan[self.i]
        if k == 0:
            self.ref, self.ref_tok, self.change = obs.rgb.astype(np.int16), obs.raw, np.zeros(obs.rgb.shape[:2], bool)
        else:
            self.change |= np.abs(obs.rgb.astype(np.int16) - self.ref).max(-1) > 40
        self.i += 1
        if k == 1 + self.wait:
            self.masks.append(self.change)
            self.toks.append(self.ref_tok)
            if self.i >= len(self.plan):
                self.found()
        return (b, k < 2)

    def found(self):
        inter = np.logical_and.reduce(self.masks).astype(np.uint8)
        inter = cv2.morphologyEx(inter, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(inter)
        if n < 2:
            return
        big = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
        area = int(st[big, cv2.CC_STAT_AREA])
        if not 60 <= area <= 12000:
            return
        m = torch.from_numpy(cv2.resize((lab == big).astype(np.float32), (GW, GH), interpolation=cv2.INTER_AREA)).to(self.dev).view(-1)
        for tok in self.toks:
            x = tok.view(-1, D)
            keep = (m > 0.25) | (m < 0.02)
            self.X.append(x[keep])
            self.Y.append((m[keep] > 0.1).float())
        self.fit()
        self.known = True

    def fit(self):
        X, Y = torch.cat(self.X), torch.cat(self.Y)
        if len(X) > 60000:
            keep = torch.randperm(len(X), device=self.dev)[:40000]
            X, Y = X[keep], Y[keep]
            self.X, self.Y = [X], [Y]
        wt = torch.where(Y > 0.5, 0.5 / Y.sum().clamp(min=1), 0.5 / (1 - Y).sum().clamp(min=1)) * len(Y)
        self.mu = (X * wt[:, None]).sum(0) / wt.sum()
        Xc = (X - self.mu) * wt.sqrt()[:, None]
        yb = float((Y * wt).sum() / wt.sum())
        A = Xc.T @ Xc + 1.0 * torch.eye(D, device=self.dev)
        self.w = torch.linalg.solve(A, Xc.T @ ((Y - yb) * wt.sqrt()))
        self.b = yb
        self.n_fit += 1

    def locate(self, obs, hud_tok):
        none = Body(False, np.array([160.0, 150.0]), np.array([160.0, 170.0]), 40.0, 0.0, np.zeros((GH, GW), bool), 0.0, np.zeros(2))
        if not self.known or obs.dark:
            return none
        s = ((obs.raw.view(-1, D) - self.mu) @ self.w + self.b).view(GH, GW).cpu().numpy()
        s[hud_tok] = -1.0
        yy, xx = np.mgrid[0:GH, 0:GW]
        prior = np.ones_like(s)
        if self.last is not None:
            ly, lx = self.last[1] / CELL, self.last[0] / CELL
            prior = 0.6 + 0.4 * np.exp(-((yy - ly) ** 2 + (xx - lx) ** 2) / (2 * 6.0 ** 2))
        sp = s * prior
        j = int(sp.argmax())
        cy, cx = divmod(j, GW)
        peak = float(s[cy, cx])
        if peak < 0.45:
            self.last = None
            return none
        n, lab = cv2.connectedComponents((s > max(0.25, 0.35 * peak)).astype(np.uint8), connectivity=8)
        blob = (lab == lab[cy, cx]) & (np.abs(yy - cy) <= 5) & (np.abs(xx - cx) <= 4)
        wgt = np.where(blob, np.clip(s, 0, None), 0)
        x, y = float((wgt * xx).sum() / wgt.sum() * CELL + CELL / 2), float((wgt * yy).sum() / wgt.sum() * CELL + CELL / 2)
        rows = np.flatnonzero(blob.any(1))
        top, bot = rows.min() * CELL, (rows.max() + 1) * CELL
        px = cv2.resize(blob.astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST).astype(bool)
        disp = float(np.median(obs.disp[px]))
        v = np.median(obs.flow[px], 0).astype(np.float64) if obs.flow is not None else np.zeros(2)
        self.last = (x, y)
        return Body(True, np.array([x, y]), np.array([x, float(bot)]), float(bot - top), disp, blob, peak, v)

    def learn(self, obs, body, hud_tok, rng):
        if not body.seen or body.score < 0.75 or not 3 <= body.mask.sum() <= 70:
            return
        s = ((obs.raw.view(-1, D) - self.mu) @ self.w + self.b).view(GH, GW)
        blob = torch.from_numpy(body.mask).to(self.dev)
        pos = blob & (s > 0.6)
        far = torch.from_numpy(cv2.dilate(body.mask.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).to(self.dev) & ~torch.from_numpy(hud_tok).to(self.dev)
        if int(pos.sum()) < 2 or int(far.sum()) < 40:
            return
        idx = torch.from_numpy(rng.choice(int(far.sum()), 24, replace=False)).to(self.dev)
        self.X += [obs.raw[pos], obs.raw[far][idx]]
        self.Y += [torch.ones(int(pos.sum()), device=self.dev), torch.zeros(24, device=self.dev)]
