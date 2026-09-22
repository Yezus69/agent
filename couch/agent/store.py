import io
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PART = 100


def jpeg(rgb, quality=85):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "JPEG", quality=quality)
    return b.getvalue()


def unjpeg(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def part_path(run, env, ep, tick0):
    return Path(run) / "episodes" / f"e{env:02d}_{ep:05d}_{tick0:06d}.npz"


class Writer:
    def __init__(self, run, env, names_of):
        self.run, self.env, self.names_of, self.tick, self.rows = Path(run), env, names_of, 0, []
        (self.run / "episodes").mkdir(parents=True, exist_ok=True)
        self.ep = 1 + max([int(p.name.split("_")[1]) for p in (self.run / "episodes").glob(f"e{env:02d}_*.npz")], default=-1)

    def add(self, rgb, pad, goal, reward, ns, lat_ms, match, motion, cut, dark, p_success):
        self.rows.append((jpeg(rgb), pad, goal or "", reward, ns, lat_ms, match, motion, cut, dark, p_success))
        self.tick += 1
        if len(self.rows) == PART:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        jp, pad, goal, reward, ns, lat, match, motion, cut, dark, ps = zip(*self.rows)
        off = np.cumsum([0, *map(len, jp)])
        path = part_path(self.run, self.env, self.ep, self.tick - len(self.rows))
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            jpeg=np.frombuffer(b"".join(jp), np.uint8),
            off=off,
            tick0=self.tick - len(self.rows),
            pad=np.array(pad, np.int8),
            goal=np.array(goal, "U48"),
            reward=np.array(reward, np.float32),
            ns=np.array(ns, np.int64),
            lat_ms=np.array(lat, np.float32),
            names=np.array(self.names_of(), "U48"),
            match=np.array(match, np.float32).reshape(len(jp), -1, 4),
            motion=np.array(motion, np.float32),
            cut=np.array(cut, np.float32),
            dark=np.array(dark, np.float32),
            p_success=np.array(ps, np.float32),
        )
        os.replace(tmp, path)
        self.rows = []

    def end_episode(self):
        self.flush()
        self.ep, self.tick = self.ep + 1, 0


class Experience:
    def __init__(self, run):
        self.path = Path(run) / "replay"
        self.path.mkdir(exist_ok=True)
        self.part = 1 + max((int(p.stem) for p in self.path.glob("*.npz") if p.stem.isdigit()), default=-1)
        self.rows, self.count = [], 0
        self.metadata = {}

    def add(self, rows):
        if not len(rows["tick"]):
            return
        self.rows.append(rows)
        self.count += len(rows["tick"])
        if self.count >= 4096:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        path = self.path / f"{self.part:06d}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **{k: np.concatenate([r[k] for r in self.rows]) for k in self.rows[0]}, **self.metadata)
        os.replace(tmp, path)
        self.part, self.rows, self.count = self.part + 1, [], 0


def load(run, env, ep, t0, t1):
    out, t0 = {}, max(t0, 0)
    for path in sorted((Path(run) / "episodes").glob(f"e{env:02d}_{ep:05d}_*.npz")):
        if ".tmp" in path.name or int(path.stem.rsplit("_", 1)[1]) >= t1:
            continue
        z = np.load(path)
        lo, hi = max(t0 - int(z["tick0"]), 0), min(t1 - int(z["tick0"]), len(z["pad"]))
        if hi <= lo:
            continue
        rows = {k: z[k][lo:hi] for k in ("pad", "goal", "reward", "ns", "lat_ms", "match", "motion", "cut", "dark", "p_success")}
        jpg, off = z["jpeg"], z["off"]
        rows["frames"] = [unjpeg(jpg[off[i] : off[i + 1]].tobytes()) for i in range(lo, hi)]
        rows["tick"] = np.arange(lo, hi) + int(z["tick0"])
        names = out.setdefault("names", [])
        added = [name for name in z["names"] if name not in names]
        names.extend(added)
        if added and "match" in out:
            out["match"] = np.pad(out["match"], ((0, 0), (0, len(added)), (0, 0)), constant_values=np.nan)
        aligned = np.full((hi - lo, len(names), 4), np.nan, rows["match"].dtype)
        aligned[:, [names.index(name) for name in z["names"]]] = rows["match"]
        rows["match"] = aligned
        for k, v in rows.items():
            out[k] = v if k not in out else (out[k] + v if k == "frames" else np.concatenate([out[k], v]))
    return out


def emit(run, kind, **event):
    line = json.dumps({"kind": kind, "wall": time.time(), **event}) + "\n"
    if kind == "goal":
        path = Path(run) / "mind"
        path.mkdir(parents=True, exist_ok=True)
        with (path / "attempts.jsonl").open("a", encoding="utf-8") as f:
            f.write(line)
    with open(Path(run) / "events.jsonl", "a", encoding="utf-8") as f:
        f.write(line)


def tail(run, offset=0):
    path = Path(run) / "events.jsonl"
    if not path.exists():
        return [], offset
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n") + 1
    return [json.loads(line) for line in data[:end].splitlines() if line.strip()], offset + end


def sheet(frames, labels, path, cols=6, scale=1):
    h, w = frames[0].shape[:2]
    rows = (len(frames) + cols - 1) // cols
    img = Image.new("RGB", (cols * w * scale, rows * (h * scale + 14)))
    draw = ImageDraw.Draw(img)
    for i, (f, label) in enumerate(zip(frames, labels)):
        x, y = (i % cols) * w * scale, (i // cols) * (h * scale + 14)
        draw.text((x + 2, y + 1), str(label), fill=(255, 255, 0))
        img.paste(Image.fromarray(f).resize((w * scale, h * scale), Image.NEAREST), (x, y + 14))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
