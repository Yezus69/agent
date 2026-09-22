import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.perception.encoder import Encoder, prep


class Eyes:
    def __init__(self, device, hw=(240, 320), batch_size=1):
        self.device = torch.device(device)
        self.hw = tuple(16 * (int(v) // 16) for v in hw)
        if min(self.hw) < 16:
            raise ValueError("frame dimensions must be at least 16")
        self.encoder = Encoder(self.device, self.hw, batch_size=batch_size)

    @torch.inference_mode()
    def __call__(self, frames):
        x = prep(frames, self.device, long_side=max(self.hw))
        if tuple(x.shape[-2:]) != self.hw:
            x = F.interpolate(x, self.hw, mode="bilinear", align_corners=False, antialias=True)
        patches, cls = self.encoder(x)
        return patches.half(), cls.half()


def _box(box):
    box = np.asarray(box, dtype=np.float32)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("box must contain four finite coordinates")
    if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError("box must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return box.tolist()


class Targets:
    def __init__(self, path, device):
        self.path, self.device = Path(path), torch.device(device)
        self.path.mkdir(parents=True, exist_ok=True)
        self.names, self.errors = [], {}
        self._data, self._stamp, self._grids = {}, {}, {}
        self.refresh()

    def refresh(self):
        files = {p.stem: p for p in sorted(self.path.glob("*.pt"))}
        changed = False
        for name in self._data.keys() - files.keys():
            del self._data[name]
            changed = True
        for name in self._stamp.keys() - files.keys():
            del self._stamp[name]
            self.errors.pop(name, None)
        for name, path in files.items():
            stamp = None
            try:
                stat = path.stat()
                stamp = (stat.st_mtime_ns, stat.st_size)
                if self._stamp.get(name) == stamp:
                    continue
                value = torch.load(path, map_location=self.device, weights_only=True)
                desc = torch.as_tensor(value["desc"], device=self.device, dtype=torch.float32)
                if desc.ndim != 2 or desc.shape[1] != 768 or not len(desc):
                    raise ValueError("desc must have shape [k,768], k > 0")
                if not torch.isfinite(desc).all() or (desc.norm(dim=1) == 0).any():
                    raise ValueError("desc must be finite and nonzero")
                if not isinstance(value["fixed"], bool):
                    raise ValueError("fixed must be a bool")
                self._data[name] = {
                    "desc": F.normalize(desc, dim=1), "fixed": value["fixed"], "box": _box(value["box"]),
                    "hi": float(value.get("hi", 0.6))
                }
                self._stamp[name] = stamp
                self.errors.pop(name, None)
                changed = True
            except Exception as exc:
                if stamp is not None:
                    self._stamp[name] = stamp
                self.errors[name] = str(exc)
        self.names = sorted(self._data)
        return changed

    def _grid(self, p):
        if p not in self._grids:
            if p < 1:
                raise ValueError("patch grid cannot be empty")
            rows = min((r for r in range(1, math.isqrt(p) + 1) if p % r == 0),
                       key=lambda r: abs(math.log((p / r / r) / (4 / 3))))
            cols = p // rows
            y, x = torch.meshgrid(
                (torch.arange(rows, device=self.device) + 0.5) / rows,
                (torch.arange(cols, device=self.device) + 0.5) / cols, indexing="ij"
            )
            self._grids[p] = torch.stack((x.flatten(), y.flatten()), dim=1)
        return self._grids[p]

    def _inside(self, p, box):
        xy = self._grid(p)
        x0, y0, x1, y1 = box
        mask = (xy[:, 0] >= x0) & (xy[:, 0] < x1) & (xy[:, 1] >= y0) & (xy[:, 1] < y1)
        if not mask.any():
            centre = xy.new_tensor([(x0 + x1) / 2, (y0 + y1) / 2])
            mask[(xy - centre).square().sum(1).argmin()] = True
        return mask

    @torch.inference_mode()
    def add(self, name, patches, box, fixed=False, mask=None):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError("invalid target name")
        box = _box(box) if mask is None else None
        patches = torch.as_tensor(patches, device=self.device, dtype=torch.float32)
        if patches.ndim != 2 or patches.shape[1] != 768:
            raise ValueError("patches must have shape [P,768]")
        patches = patches - patches.mean(0, keepdim=True)
        if mask is not None:
            mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool).flatten()
            grid = self._grid(len(patches))
            xy, hx, hy = grid[mask], 0.5 / len(grid[:, 0].unique()), 0.5 / len(grid[:, 1].unique())
            box = _box([max(float(xy[:, 0].min()) - hx, 0.0), max(float(xy[:, 1].min()) - hy, 0.0),
                        min(float(xy[:, 0].max()) + hx, 1.0), min(float(xy[:, 1].max()) + hy, 1.0)])
        exemplar = patches[self._inside(len(patches), box) if mask is None else mask].mean(0, keepdim=True)
        if not torch.isfinite(exemplar).all() or exemplar.norm() == 0:
            raise ValueError("target exemplar must be finite and nonzero")
        self.refresh()
        desc = F.normalize(exemplar, dim=1)
        if name in self._data:
            desc = torch.cat((self._data[name]["desc"], desc), dim=0)
        self._save(name, {"desc": desc.cpu(), "fixed": bool(fixed), "box": box,
                          "hi": self._data[name]["hi"] if name in self._data else 0.6})

    @property
    def hi(self):
        return {name: self._data[name]["hi"] for name in self.names}

    def set_hi(self, name, hi):
        self.refresh()
        value = self._data[name]
        self._save(name, {"desc": value["desc"].cpu(), "fixed": value["fixed"], "box": value["box"], "hi": float(hi)})

    def _save(self, name, value):
        fd, tmp = tempfile.mkstemp(dir=self.path, suffix=".tmp")
        os.close(fd)
        try:
            torch.save(value, tmp)
            os.replace(tmp, self.path / f"{name}.pt")
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        self.refresh()

    @torch.inference_mode()
    def match(self, patches):
        patches = torch.as_tensor(patches, device=self.device, dtype=torch.float32)
        if patches.ndim != 3 or patches.shape[2] != 768:
            raise ValueError("patches must have shape [n,P,768]")
        n, p, _ = patches.shape
        out = torch.empty((n, len(self.names), 4), device=self.device, dtype=torch.float32)
        if not self.names:
            return out
        patches = patches - patches.mean(1, keepdim=True)
        xy, features = self._grid(p), F.normalize(patches, dim=-1)
        for k, name in enumerate(self.names):
            value = self._data[name]
            if value["fixed"]:
                x0, y0, x1, y1 = value["box"]
                feature = F.normalize(patches[:, self._inside(p, value["box"])].mean(1), dim=-1)
                out[:, k, 0] = (x0 + x1) / 2
                out[:, k, 1] = (y0 + y1) / 2
                out[:, k, 2] = (feature @ value["desc"].T).amax(-1).clamp(-1, 1)
                out[:, k, 3] = (x1 - x0) * (y1 - y0)
                continue
            sim = (features @ value["desc"].T).amax(-1).clamp(-1, 1)
            peak, index = sim.max(-1)
            weights = torch.where(sim >= 0.9 * peak[:, None], sim.clamp_min(0), 0)
            mass = weights.sum(-1, keepdim=True)
            centre = weights @ xy / mass.clamp_min(1e-12)
            out[:, k, :2] = torch.where(mass > 0, centre, xy[index])
            out[:, k, 2] = peak
            out[:, k, 3] = (sim >= (0.8 * peak).clamp_min(0.3)[:, None]).float().mean(-1)
        return out

    def desc(self, names):
        out = torch.zeros((len(names), 768), device=self.device, dtype=torch.float32)
        for i, name in enumerate(names):
            if name in self._data:
                out[i] = self._data[name]["desc"].mean(0)
        return out


@torch.inference_mode()
def regions(patches, rows, cols, k=10, iters=15, smallest=2, most=24):
    from scipy import ndimage

    f = torch.as_tensor(patches).float()
    f = F.normalize(f - f.mean(0), dim=-1)
    centres = [f[0]]
    for _ in range(k - 1):
        centres.append(f[torch.stack([(f - c).square().sum(-1) for c in centres]).min(0).values.argmax()])
    c = torch.stack(centres)
    for _ in range(iters):
        a = (f @ c.T).argmax(-1)
        c = F.normalize(torch.stack([f[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)]), dim=-1)
    grid, parts = a.view(rows, cols).cpu().numpy(), []
    for j in range(k):
        lab, count = ndimage.label(grid == j)
        parts += [lab == i for i in range(1, count + 1)]
    out = np.full((rows, cols), -1)
    for i, m in enumerate(sorted((m for m in parts if m.sum() >= smallest), key=lambda m: -m.sum())[:most]):
        out[m] = i
    return out


def _gray(frames, device):
    if not torch.is_tensor(frames):
        frames = torch.from_numpy(np.ascontiguousarray(frames))
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("frames must have shape [n,H,W,3]")
    x = frames.to(device).float()
    return (x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114).unsqueeze(1) / 255


def scene(frames, prev_frames, cls, prev_cls):
    device = cls.device if torch.is_tensor(cls) else "cpu"
    gray = _gray(frames, device)
    dark = gray.mean((1, 2, 3))
    motion = torch.zeros_like(dark)
    if prev_frames is not None:
        prev = _gray(prev_frames, device)
        motion = (F.interpolate(gray, (60, 80), mode="area") -
                  F.interpolate(prev, (60, 80), mode="area")).abs().mean((1, 2, 3))
    cut = torch.zeros_like(dark)
    if prev_cls is not None:
        cls = torch.as_tensor(cls).float()
        prev_cls = torch.as_tensor(prev_cls, device=cls.device).float()
        cut = (1 - F.cosine_similarity(cls, prev_cls, dim=-1)).clamp(0, 2)
    return tuple(x.detach().float().cpu().numpy() for x in (motion, cut, dark))


class Sig:
    def __init__(self, names, match, motion, cut, dark, pad, buttons, hi=None):
        self.names, self.buttons, self._hi = tuple(names), tuple(buttons), dict(hi or {})
        self._index = {name: k for k, name in enumerate(self.names)}
        self.match = np.asarray(match, dtype=np.float32).view()
        self.motion, self.cut, self.dark = (np.asarray(v, dtype=np.float32).view() for v in (motion, cut, dark))
        self.pad = np.asarray(pad).view()
        self.T = len(self.motion)
        if self.match.shape != (self.T, len(self.names), 4):
            raise ValueError("match must have shape [T,K,4]")
        if any(v.shape != (self.T,) for v in (self.motion, self.cut, self.dark)):
            raise ValueError("motion, cut and dark must have shape [T]")
        if self.pad.shape != (self.T, 1 + len(self.buttons)):
            raise ValueError("pad must have shape [T,1+len(buttons)]")
        if self.T and (not np.isfinite(self.pad).all() or (self.pad[:, 0] < 0).any() or
                       (self.pad[:, 0] > 24).any() or (self.pad[:, 0] != self.pad[:, 0].astype(int)).any()):
            raise ValueError("stick cells must be integers in 0..24 and pad must be finite")
        for value in (self.match, self.motion, self.cut, self.dark, self.pad):
            value.flags.writeable = False

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            index = [index]
        return Sig(self.names, self.match[index], self.motion[index], self.cut[index], self.dark[index],
                   self.pad[index], self.buttons, self._hi)

    def _field(self, name, col):
        k = self._index.get(name)
        if k is None:
            return np.full(self.T, np.nan, dtype=np.float32)
        value = self.match[:, k, col]
        return value if col == 2 else np.where(self.seen(name) == 1, value, np.nan)

    def x(self, name):
        return self._field(name, 0)

    def y(self, name):
        return self._field(name, 1)

    def score(self, name):
        return self._field(name, 2)

    def area(self, name):
        return self._field(name, 3)

    def seen(self, name, hi=None, lo=None):
        hi = self._hi.get(name, 0.6) if hi is None else hi
        lo = max(hi - 0.2, 0.0) if lo is None else lo
        if not 0 <= lo <= hi <= 1:
            raise ValueError("seen thresholds must satisfy 0 <= lo <= hi <= 1")
        score = self.score(name)
        return np.where(score >= hi, 1.0, np.where(score <= lo, 0.0, np.nan)).astype(np.float32)

    def dist(self, a, b):
        distance = np.hypot(self.x(a) - self.x(b), self.y(a) - self.y(b))
        return np.where((self.seen(a) == 1) & (self.seen(b) == 1), distance, np.nan).astype(np.float32)

    @property
    def stick(self):
        cells = self.pad[:, 0].astype(np.int64)
        xy = np.stack((cells % 5 - 2, cells // 5 - 2), axis=1).astype(np.float32)
        ring = np.abs(xy).max(1).astype(np.int64)
        direction = xy / np.maximum(np.linalg.norm(xy, axis=1, keepdims=True), 1)
        return np.rint(direction * np.array([0, 40, 127], np.float32)[ring, None]) / 127

    def button(self, name):
        if name not in self.buttons:
            return np.full(self.T, np.nan, dtype=np.float32)
        return self.pad[:, 1 + self.buttons.index(name)].astype(np.float32)


def resignal(eyes, targets, frames, pad, buttons):
    targets.refresh()
    matches, motions, cuts, darks = [], [], [], []
    prev_frame, prev_cls = None, None
    for start in range(0, len(frames), 16):
        batch = np.stack(frames[start:start + 16])
        patches, cls = eyes(batch)
        matches.append(targets.match(patches).cpu().numpy())
        previous = np.concatenate((batch[:1] if prev_frame is None else prev_frame, batch[:-1]), axis=0)
        previous_cls = torch.cat((cls[:1] if prev_cls is None else prev_cls, cls[:-1]), dim=0)
        motion, cut, dark = scene(batch, previous, cls, previous_cls)
        if start == 0:
            motion[0] = cut[0] = 0
        motions.append(motion)
        cuts.append(cut)
        darks.append(dark)
        prev_frame, prev_cls = batch[-1:], cls[-1:]
    if not frames:
        pad = np.asarray(pad).reshape(0, 1 + len(buttons))
        return Sig(targets.names, np.empty((0, len(targets.names), 4)), [], [], [], pad, buttons, targets.hi)
    return Sig(targets.names, np.concatenate(matches), np.concatenate(motions), np.concatenate(cuts),
               np.concatenate(darks), pad, buttons, targets.hi)
