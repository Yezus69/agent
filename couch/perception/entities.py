import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as tf

PATH = str(Path.home() / "models/owlv2-base-patch16-ensemble")
SLOTS, FIELDS, CELL = 8, ("id", "cls", "x", "y", "w", "h", "vx", "vy", "age", "conf", "vis"), 16
KIND = {"avatar": 1, "enemy": 2, "object": 3, "pickup": 4}
REC = np.dtype({"names": list(FIELDS), "formats": ["u1", "u1", "f2", "f2", "f2", "f2", "f2", "f2", "u2", "f2", "u1"], "offsets": [0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18], "itemsize": 20})
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def pack(ent):
    e = np.asarray(ent, np.float32).reshape(-1, SLOTS, len(FIELDS))
    r = np.zeros(e.shape[:2], REC)
    for j, k in enumerate(FIELDS):
        dt = REC.fields[k][0]
        r[k] = np.clip(np.rint(e[..., j]), 0, np.iinfo(dt).max) if dt.kind == "u" else e[..., j]
    return r


def unpack(rec):
    return np.stack([np.asarray(rec[k], np.float32) for k in FIELDS], -1)


def roster(chain):
    c = json.load(open(chain)) if isinstance(chain, (str, Path)) else chain
    return [{"id": int(e["id"]), "phrase": str(e["phrase"]), "kind": e["kind"]} | ({"alts": [str(x) for x in e["alts"]]} if e.get("alts") else {}) for e in c.get("entities", []) if e.get("kind") in KIND and 0 < int(e["id"]) < 256]


def queries(ents):
    return [q for e in ents for q in [e["phrase"]] + e.get("alts", [])]


def nms(b, s, iou=0.3):
    keep, o = [], np.argsort(-s)
    x0, y0, x1, y1 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    area = b[:, 2] * b[:, 3]
    while len(o):
        i, o = o[0], o[1:]
        keep.append(i)
        iw = np.clip(np.minimum(x1[i], x1[o]) - np.maximum(x0[i], x0[o]), 0, None)
        ih = np.clip(np.minimum(y1[i], y1[o]) - np.maximum(y0[i], y0[o]), 0, None)
        o = o[iw * ih / (area[i] + area[o] - iw * ih + 1e-6) < iou]
    return keep


class Owl:
    def __init__(self, phrases, device, size=640, path=PATH):
        from transformers import AutoProcessor, Owlv2ForObjectDetection
        self.dev, self.size = torch.device(device), size
        self.m = Owlv2ForObjectDetection.from_pretrained(path).to(self.dev).eval().half()
        t = AutoProcessor.from_pretrained(path)(text=list(phrases), return_tensors="pt").to(self.dev)
        with torch.no_grad():
            q = self.m.owlv2.get_text_features(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        self.q = (q.pooler_output if hasattr(q, "pooler_output") else q).half()

    @torch.no_grad()
    def __call__(self, frames):
        x = torch.as_tensor(frames).to(self.dev).permute(0, 3, 1, 2).float() / 255
        B, _, h, w = x.shape
        s = max(h, w)
        sq = torch.full((B, 3, s, s), 0.5, device=self.dev)
        sq[:, :, :h, :w] = x
        sq = tf.interpolate(sq, (self.size, self.size), mode="bilinear", antialias=True)
        fm, _ = self.m.image_embedder(((sq - MEAN.to(sq)) / STD.to(sq)).half(), interpolate_pos_encoding=True)
        f = fm.flatten(1, 2)
        lg, _ = self.m.class_predictor(f, self.q[None].expand(B, -1, -1), torch.ones(B, len(self.q), dtype=torch.bool, device=self.dev))
        return lg.float().sigmoid().cpu().numpy(), (self.m.box_predictor(f, fm, True).float() * s).cpu().numpy()


class Entities:
    def __init__(self, entities, n, device, det=None, det_device=None, hz=2.5, size=640, thr=0.2, tau=0.5, lost=20, dlost=5, per=3, sync=False, scene=0.9, hudn=3):
        self.ents, self.n, self.dev = list(entities), n, torch.device(device)
        self.qid = np.array([e["id"] for e in self.ents], np.int64)
        self.qcls = np.array([KIND[e["kind"]] for e in self.ents], np.int64)
        self.qe = np.array([j for j, e in enumerate(self.ents) for _ in [e["phrase"]] + e.get("alts", [])])
        self.det = det if det is not None else Owl(queries(self.ents), det_device or device, size)
        self.period, self.thr, self.tau, self.lost, self.dlost, self.per, self.sync, self.scene, self.hudn = max(1, round(10 / hz)), thr, tau, lost, dlost, per, sync, scene, hudn
        self.t, self.last, self.fut, self.pool = 0, np.full(n, -10 ** 9), None, ThreadPoolExecutor(1)
        self.id, self.cls = np.zeros((n, SLOTS), np.int64), np.zeros((n, SLOTS), np.int64)
        self.c, self.wh, self.v = np.zeros((n, SLOTS, 2), np.float32), np.zeros((n, SLOTS, 2), np.float32), np.zeros((n, SLOTS, 2), np.float32)
        self.born, self.conf, self.vis = np.zeros((n, SLOTS), np.int64), np.zeros((n, SLOTS), np.float32), np.zeros((n, SLOTS), bool)
        self.miss, self.dmiss, self.tmpl = np.zeros((n, SLOTS), np.int64), np.zeros((n, SLOTS), np.int64), None
        self.prevd, self.plast, self.hud, self.extra = [[] for _ in range(n)], [None] * n, None, {}
        self.stats = {"det_frames": 0, "det_batches": 0, "det_lag": 0}

    def offer(self, i, eid, b, s):
        j = np.flatnonzero(self.qid == eid)
        if len(j):
            self.extra.setdefault(int(i), []).append((int(j[0]), np.asarray(b, np.float32), float(s)))

    def clear(self, mask):
        for a in (self.id, self.cls, self.c, self.wh, self.v, self.conf, self.vis, self.miss, self.dmiss):
            a[mask] = 0

    def grid(self, hw):
        yy, xx = torch.meshgrid(torch.arange(hw[0], device=self.dev), torch.arange(hw[1], device=self.dev), indexing="ij")
        return torch.stack([xx.flatten() * CELL + CELL / 2, yy.flatten() * CELL + CELL / 2], -1).float()

    def feats(self, pn, c, wh):
        d = (self.g[None] - torch.as_tensor(c, device=self.dev)[:, None]) / torch.as_tensor(np.maximum(wh / 2, CELL / 2), device=self.dev)[:, None]
        w = torch.exp(-0.5 * (d ** 2).sum(-1))
        return tf.normalize(torch.einsum("kp,kpd->kd", w, pn), dim=-1)

    def track(self, pn):
        on = self.id > 0
        if not on.any():
            return
        pred = self.c + self.v
        sim = torch.einsum("nsd,npd->nsp", self.tmpl, pn)
        P = torch.as_tensor(pred, device=self.dev)
        dist = (self.g[None, None] - P[:, :, None]).norm(dim=-1)
        R = torch.as_tensor(np.clip(1.5 * self.wh.max(-1), 32, 96) + 2 * np.abs(self.v).max(-1), device=self.dev)
        sim = sim.masked_fill(dist > R[..., None], -1)
        peak, arg = sim.max(-1)
        near = (self.g[None, None] - self.g[arg][:, :, None]).norm(dim=-1) <= 1.5 * CELL
        w = torch.exp((sim - peak[..., None]) / 0.05) * near
        meas = ((w[..., None] * self.g).sum(2) / w.sum(-1, keepdim=True).clamp_min(1e-6)).cpu().numpy()
        peak = peak.float().cpu().numpy()
        ok = on & (peak >= self.tau)
        new = np.where(ok[..., None], 0.7 * meas + 0.3 * pred, pred)
        self.v = np.where(ok[..., None], 0.5 * self.v + 0.5 * (new - self.c), 0.9 * self.v).astype(np.float32)
        self.c = np.where(on[..., None], new, self.c).astype(np.float32)
        self.vis, self.miss = ok, np.where(ok, 0, self.miss + on)
        self.clear(on & (self.miss > self.lost))

    def detect(self, idx, frames):
        sc, bx = self.det(frames)
        sc = np.stack([sc[..., self.qe == j].max(-1) for j in range(len(self.ents))], -1) if len(self.qe) != len(self.ents) else sc
        out = []
        for s, b in zip(sc, bx):
            q, s = s.argmax(-1), s.max(-1)
            ok = np.flatnonzero((s >= self.thr) & (b[:, 2] * b[:, 3] < 0.8 * frames.shape[1] * frames.shape[2]))
            dets = []
            for j in np.unique(q[ok]):
                k = ok[q[ok] == j]
                keep = [k[i] for i in nms(b[k], s[k])][:1 if self.qcls[j] == KIND["avatar"] else self.per]
                dets += [(int(j), b[i], float(s[i])) for i in keep]
            out.append(sorted(dets, key=lambda d: -d[2]))
        return idx, out

    def merge(self, t0, idx, dets, pn0, ext=False):
        dt = self.t - t0
        self.stats["det_lag"] = dt
        gw = int(self.g[:, 0].max().item() // CELL + 1)
        if self.hud is None:
            self.hud = np.zeros((len(self.ents), len(self.g)), np.float32)
        for r, (i, ds) in enumerate(zip(idx, dets)):
            used = np.zeros(SLOTS, bool)
            moved = not ext and self.plast[i] is not None and float((pn0[r] * self.plast[i]).sum(-1).mean()) < self.scene
            keep = []
            for j, b, s in ds:
                c = int(np.clip(b[1] // CELL, 0, len(self.g) // gw - 1) * gw + np.clip(b[0] // CELL, 0, gw - 1))
                if moved and self.qcls[j] != KIND["avatar"]:
                    same = any(jj == j and np.abs(bb - b).max() <= 2 for jj, bb, _ in self.prevd[i])
                    self.hud[j, c] = self.hud[j, c] + 1 if same else self.hud[j, c] * 0.5
                if self.hud[j, c] < self.hudn:
                    keep.append((j, b, s))
            if not ext:
                self.prevd[i], self.plast[i] = ds, pn0[r]
            for j, _, _ in set((j, 0, 0) for j, _, _ in ds) - set((j, 0, 0) for j, _, _ in keep):
                self.stats[f"hud_{self.qid[j]}"] = self.stats.get(f"hud_{self.qid[j]}", 0) + 1
            for j, b, s in keep:
                eid, cls = self.qid[j], self.qcls[j]
                c0 = self.c[i] - self.v[i] * dt
                cand = np.flatnonzero((self.id[i] == eid) & ~used)
                gate = np.maximum(np.maximum(b[2:].max(), self.wh[i, cand].max(-1) if len(cand) else 0), 32)
                cand = cand[np.linalg.norm(c0[cand] - b[:2], axis=-1) <= gate] if cls != KIND["avatar"] else cand
                ft = self.feats(pn0[r][None], b[None, :2], b[None, 2:])[0]
                if len(cand):
                    k = cand[np.argmin(np.linalg.norm(c0[cand] - b[:2], axis=-1))]
                    self.tmpl[i, k] = tf.normalize(self.tmpl[i, k] + ft, dim=-1)
                else:
                    free = [0] if cls == KIND["avatar"] else [k for k in range(1, SLOTS) if self.id[i, k] == 0 and not used[k]]
                    if not free and cls != KIND["avatar"]:
                        k = 1 + int(np.argmin(np.where(used[1:], np.inf, self.conf[i, 1:])))
                        if used[k] or self.conf[i, k] >= s:
                            continue
                        free = [k]
                    if not free or used[free[0]]:
                        continue
                    k = free[0]
                    self.id[i, k], self.cls[i, k], self.born[i, k], self.v[i, k] = eid, cls, t0, 0
                    self.tmpl[i, k] = ft
                used[k] = True
                self.c[i, k], self.wh[i, k], self.conf[i, k], self.vis[i, k], self.miss[i, k], self.dmiss[i, k] = b[:2] + self.v[i, k] * dt, b[2:], s, True, 0, 0
            if ext:
                continue
            self.dmiss[i] += (self.id[i] > 0) & ~used
            m = np.zeros_like(self.vis)
            m[i] = self.dmiss[i] >= self.dlost
            self.clear(m)

    def step(self, frames, patches, tok=None, done=None):
        self.t += 1
        p = patches.to(self.dev).float()
        pn = tf.normalize(p.reshape(self.n, -1, p.shape[-1]), dim=-1)
        if self.tmpl is None:
            self.g, self.tmpl = self.grid(p.shape[1:3] if p.ndim == 4 else (np.shape(frames)[1] // CELL, np.shape(frames)[2] // CELL)), torch.zeros(self.n, SLOTS, pn.shape[-1], device=self.dev)
        if done is not None and np.any(done):
            self.clear(np.asarray(done, bool))
            self.last[np.asarray(done, bool)] = -10 ** 9
        self.track(pn)
        if self.extra:
            idx, lag = np.array(sorted(self.extra)), self.stats["det_lag"]
            self.merge(self.t, idx, [self.extra[i] for i in idx], pn[idx], ext=True)
            self.extra, self.stats["det_lag"] = {}, lag
        if self.fut is not None and self.fut[2].done():
            self.merge(self.fut[0], *self.fut[2].result(), self.fut[1])
            self.fut = None
        if self.fut is None:
            idx = np.flatnonzero(self.t - self.last >= self.period)
            if len(idx):
                self.last[idx] = self.t
                self.stats["det_frames"] += len(idx)
                self.stats["det_batches"] += 1
                f = np.ascontiguousarray(np.asarray(frames)[idx])
                self.fut = (self.t, pn[idx], self.pool.submit(self.detect, idx, f))
                if self.sync:
                    self.merge(self.fut[0], *self.fut[2].result(), self.fut[1])
                    self.fut = None
        return self.out()

    def out(self):
        on = self.id > 0
        e = np.concatenate([self.id[..., None], self.cls[..., None], self.c, self.wh, self.v, np.where(on, self.t - self.born, 0)[..., None], self.conf[..., None], self.vis[..., None]], -1).astype(np.float32)
        return e * on[..., None]
