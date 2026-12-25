"""The exam of the eyes outside the code worlds: someone points once at a spot on a picture; ticks later, where is it, seen from the camera?

    exam_outside.py --eyes today|still|ray|perfect|<weights> --out file.json --device cuda:2

Age is counted from the tick of pointing; the finger lies on a picture 0 to 3 ticks older than that.
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yard.clips_outside import H, OUT, T, W, land, lift, load, smooth

AGES, MARKS = (1, 3, 10, 30, 60), 12
BANDS = {"nearer than 2 m": (0, 2), "2 to 5 m": (2, 5), "farther than 5 m": (5, 1e9)}
KINDS = {"real robot": "tum_fr2", "real hand-held": "tum_fr3", "Unreal": "unreal"}
PRESENT = "/home/yezus/agent/runs/lab/steerable/20261221b/code_13047dcf"


# ---- what is asked
def static(c, X):
    """It is really there and stays there: seen again where it should be, and never looked through."""
    seen = through = 0
    for t in range(T):
        uv, z = land(c, t, X[None])
        if z[0] > 0.3 and (uv[0] > 1).all() and (uv[0] < [W - 1, H - 1]).all():
            d = float(c["depth"][t][int(uv[0, 1]), int(uv[0, 0])])
            seen += abs(d / z[0] - 1) < 0.07
            through += d > 1.12 * z[0]
    return seen >= 8 and through <= 0.05 * seen


def choose(c, name, seed=0):
    """Twelve marks, a third of them in every band of distance where the clip has such spots."""
    rng, marks = np.random.default_rng(zlib.crc32(f"{name} {seed}".encode())), []
    x, y = np.meshgrid((np.arange(W) + 0.5 - c["cx"]) / c["fx"], (np.arange(H) + 0.5 - c["cy"]) / c["fy"])
    stretch = np.sqrt(1 + x * x + y * y)
    for tries in range(4000):
        if len(marks) == MARKS:
            break
        p, ago = int(rng.integers(10, 121)), int(rng.integers(0, 4))
        d = c["depth"][p - ago].astype(np.float32)
        lit = cv2.blur(cv2.cvtColor(c["rgb"][p - ago], cv2.COLOR_RGB2GRAY), (9, 9)) > 15  # nobody points at what he cannot see
        lo, hi = list(BANDS.values())[len(marks) % 3] if tries % 100 < 60 else (0, 1e9)
        rows, cols = np.nonzero(smooth(d) & lit & (d > 0.7) & (d < 25) & (d * stretch >= lo) & (d * stretch < hi))
        if len(rows) < 50 or p in [m["at"] for m in marks]:  # eyes take one finger a tick
            continue
        j = int(rng.integers(len(rows)))
        v, u = int(rows[j]), int(cols[j])
        z = float(np.median(d[v - 1:v + 2, u - 1:u + 2]))
        X = np.array([x[v, u] * z, y[v, u] * z, z]) @ c["rot"][p - ago].T.astype(np.float64) + c["pos"][p - ago]
        if static(c, X):
            marks.append(dict(at=p, ago=ago, uv=[(u + 0.5) / W, (v + 0.5) / H], X=X))
    return marks


def covered(c, t, X):
    """Is something in front of it? Many of the robot's pictures have no depth: then the nearest moment that has some decides."""
    for s in sorted(range(max(0, t - 4), min(T, t + 5)), key=lambda s: abs(s - t)):
        uv, z = land(c, s, X[None])
        if z[0] > 0.05 and (uv[0] >= 0).all() and (uv[0] < [W, H]).all():
            d = float(c["depth"][s][int(uv[0, 1]), int(uv[0, 0])])
            if d > 0:
                return d < 0.93 * z[0]
    return False


def heading(rot):
    """Rows right, forward, up of the heading frame of a camera."""
    f = np.array([rot[0, 2], rot[1, 2], 0], np.float64)
    f /= np.linalg.norm(f)
    return np.stack([np.cross(f, [0, 0, 1]), f, [0, 0, 1]])


# ---- the present way, as a control
class Today:
    """For every answer sixteen pictures are lined up by a frozen geometry model, picked as the present system picks them. Told which way is up.
    Every answer comes in a scale of its own; pictures shared with earlier answers bring them to one."""

    def __init__(self, n, device, k):
        sys.path.insert(0, PRESENT)
        from couch.brain import body_place, drive
        self.do, self.drive, self.dev = body_place, drive, device
        self.net = body_place.load_geometry(device)
        self.t, self.views, self.clock, self.small, self.marks, self.shape = -1, {}, {}, None, {}, (n, k, 3)
        self.since, self.walls, self.harm, self.stains, self.diary = np.zeros(n, int), [[]] * n, [[]] * n, [{}] * n, None
        self.up, self.want, self.sizes = None, np.zeros((n, k), bool), [{} for _ in range(n)]

    def look(self, rgb, pads=None):
        self.t += 1
        x = self.views[self.t] = torch.from_numpy(rgb)
        small = torch.nn.functional.avg_pool2d(x.float().mean(-1)[:, None], 8)[:, 0]
        moved = 1 if self.small is None else ((small - self.small).abs().mean((1, 2)) > self.drive.STILL).long().numpy()
        self.clock[self.t], self.small = (self.clock[self.t - 1] if self.t else np.zeros(len(rgb), int)) + moved, small

    def point(self, i, uv, ago=0, k=0):
        self.marks[i, k] = (self.t - ago, torch.tensor(uv, dtype=torch.float32, device=self.dev))

    def place(self, i, k):
        m, uv = self.marks[i, k]
        ticks = self.drive.Drive.pictures(self, i, self.t, (m,))
        q, do = ticks.index(m), self.do
        depth, cam, lens = do.geometry(self.net, torch.stack([self.views[t][i] for t in ticks])[None].to(self.dev), order=range(len(ticks) - 1, -1, -1))
        p = do.seen_from(cam[:, -1], do.world(cam[:, q:q + 1], do.lift(depth[:, q:q + 1], lens[:, q:q + 1], uv[None, None, None]))[:, 0])[0, 0].cpu().numpy()
        size, known = depth[0].flatten(1).median(1).values.tolist(), self.sizes[i]
        near = [next((known[s] / a for s in (t, t - 1, t + 1, t - 2, t + 2) if s in known), None) for t, a in zip(ticks, size)]
        near = [r for r in near if r]
        unit = float(np.median(near)) if near else 1.0
        for t, a in zip(ticks, size):
            known.setdefault(t, a * unit)
        up = self.up[i]
        ahead = np.array([0, 0, 1]) - up[2] * up
        ahead /= np.linalg.norm(ahead)
        return np.stack([np.cross(ahead, up), ahead, up]) @ p * unit, unit

    def belief(self):
        eye, unit = np.zeros(self.shape), np.ones(self.shape[:2])
        for i, k in self.marks:
            if self.want[i, k]:
                eye[i, k], unit[i, k] = self.place(i, k)
        return dict(eye=eye, unit=unit)


class Still(Today):
    """Its first answer, never moved."""

    def __init__(self, n, device, k):
        super().__init__(n, device, k)
        self.first = np.zeros(self.shape)

    def point(self, i, uv, ago=0, k=0):
        super().point(i, uv, ago, k)
        self.first[i, k] = self.place(i, k)[0]

    def belief(self):
        return dict(eye=self.first)


class Perfect:
    """Told where the camera is and how deep every picture is; finds each mark itself from the finger. What it gets wrong is the exam's own error."""

    def __init__(self, n, device, k):
        self.t, self.clips, self.kept = -1, None, np.zeros((n, k, 3))

    def look(self, rgb, pads=None):
        self.t += 1

    def point(self, i, uv, ago=0, k=0):
        self.kept[i, k] = lift(self.clips[i], self.t - ago, np.array([uv]) * [W, H])[0]

    def belief(self):
        eye = np.zeros_like(self.kept)
        for i, c in enumerate(self.clips):
            (x, y, z), ahead = (self.kept[i] - c["pos"][self.t]).T, c["rot"][self.t][:, 2]
            a = np.arctan2(ahead[0], ahead[1])
            eye[i] = np.stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), z], 1) / 3  # in a unit of its own
        return dict(eye=eye)


class Ray(Perfect):
    """The line through the pointed pixel, always the same distance, never moved: it knows the lens and up, but neither depth nor motion."""

    def point(self, i, uv, ago=0, k=0):
        c, t = self.clips[i], self.t - ago
        p = np.array([(uv[0] * W - c["cx"]) / c["fx"], (uv[1] * H - c["cy"]) / c["fy"], 1])
        self.kept[i, k] = heading(c["rot"][t]) @ c["rot"][t] @ (p / np.linalg.norm(p))

    def belief(self):
        return dict(eye=self.kept)


# ---- the sitting
def sit(make, clips, marks, k, rows, device):
    """-> per answer: clip, mark, age, in the picture, something in front of it, true place, told place, unit."""
    seats, out = [(n, j) for n in clips for j in range(0, len(marks[n]), k)], []
    for a in range(0, len(seats), rows):
        here = seats[a:a + rows]
        eyes = make(len(here), device, k)
        if isinstance(eyes, Perfect):  # by kind, never by name: trained eyes must not be told
            eyes.clips = [clips[n] for n, _ in here]
        for t in range(T):
            eyes.look(np.stack([clips[n]["rgb"][t] for n, _ in here]))
            if isinstance(eyes, Today):
                eyes.up = np.stack([clips[n]["rot"][t][2] for n, _ in here]).astype(np.float64)
            due = {}
            for i, (n, j) in enumerate(here):
                for s, m in enumerate(marks[n][j:j + k]):
                    if m["at"] == t:
                        eyes.point(i, m["uv"], ago=m["ago"], k=s)
                    if t - m["at"] in AGES:
                        due[i, s] = (n, j + s, t - m["at"], m["X"])
            if isinstance(eyes, Today):
                eyes.want = np.zeros((len(here), k), bool)
                for q in due:
                    eyes.want[q] = True
            b = eyes.belief()  # on every tick: eyes with a memory write it here
            for (i, s), (n, j, age, X) in due.items():
                c = clips[n]
                uv, z = land(c, t, X[None])
                inside = bool(z[0] > 0.05 and (uv[0] >= 0).all() and (uv[0] < [W, H]).all())
                out.append((n, j, age, inside, bool(inside and covered(c, t, X)), (heading(c["rot"][t]) @ (X - c["pos"][t])).tolist(), np.asarray(b["eye"][i, s], float).tolist(), float(b["unit"][i, s]) if "unit" in b else 1.0))
        del eyes
        torch.cuda.empty_cache()
    return out


def score(answers):
    names, age, sight = np.array([a[0] for a in answers]), np.array([a[2] for a in answers]), np.array([a[3] and not a[4] for a in answers])
    true, told = np.array([a[5] for a in answers]), np.array([a[6] for a in answers])
    assert np.isfinite(told).all()
    far, said = np.linalg.norm(true, axis=1), np.linalg.norm(told, axis=1).clip(1e-6)
    turn = np.degrees(np.arccos(((true * told).sum(1) / far / said).clip(-1, 1)))
    scale = {n: float(np.median(far[names == n] / said[names == n])) for n in np.unique(names)}  # one per clip: the middle of true / told distance
    off = np.linalg.norm(told * np.array([scale[n] for n in names])[:, None] - true, axis=1) / far
    groups = {"all": far > 0, **{b: (far >= lo) & (far < hi) for b, (lo, hi) in BANDS.items()}, **{g: np.char.startswith(names, p) for g, p in KINDS.items()}}
    def cell(w):
        return dict(n=int(w.sum()), **{f"{k}{q}": round(float(np.percentile(x[w], q)), d) if w.any() else None for k, x, d in (("turn", turn, 1), ("place", off, 3)) for q in (50, 75)})
    return {g: {a: {"in": cell(w & (age == a) & sight), "out": cell(w & (age == a) & ~sight)} for a in AGES} for g, w in groups.items()}, scale


def show(table):
    print(f"{'':18s}{'age':>4s} | in sight: direction (deg) and place (% of distance)          | out of sight: outside the picture or covered\n{'':18s}{'':4s} | {'n':>4s} {'deg 50':>7s} {'deg 75':>7s} {'% 50':>7s} {'% 75':>7s}" + " " * 16 + f"| {'n':>4s} {'deg 50':>7s} {'deg 75':>7s} {'% 50':>7s} {'% 75':>7s}")
    for g, ages in table.items():
        for a, both in ages.items():
            cells = [f"{c['n']:4d} " + (" ".join(f"{x:7.1f}" for x in (c["turn50"], c["turn75"], 100 * c["place50"], 100 * c["place75"])) if c["n"] else "      -" * 4 + "   ") for c in (both["in"], both["out"])]
            print(f"{g if a == AGES[0] else '':18s}{a:4d} | {cells[0]}" + " " * 16 + f"| {cells[1]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--eyes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--clips", default="*")
    p.add_argument("--k", type=int, default=MARKS, help="marks per row; a clip fills 12 / k rows")
    p.add_argument("--rows", type=int, default=64, help="rows side by side")
    p.add_argument("--gb", type=float, default=12, help="most memory on the card")
    q = p.parse_args()
    if q.device.startswith("cuda"):
        torch.cuda.set_device(q.device)  # else autocast wakes the first card
        torch.cuda.set_per_process_memory_fraction(min(1, q.gb * 2 ** 30 / torch.cuda.get_device_properties(q.device).total_memory), q.device)
    t0, clips = time.time(), {f.stem: load(f) for f in sorted((OUT / "clips").glob(q.clips + ".npz"))}
    marks = {n: choose(c, n) for n, c in clips.items()}
    print(len(clips), "clips,", sum(map(len, marks.values())), "marks, fewer than twelve on", {n: len(m) for n, m in marks.items() if len(m) < MARKS}, f"{time.time() - t0:.0f} s", flush=True)
    own = {"today": Today, "still": Still, "ray": Ray, "perfect": Perfect}
    if q.eyes in own:
        make = own[q.eyes]
    else:
        from yard.sight import Sight
        make = lambda n, device, k: Sight(q.eyes, n, device, k)
    with torch.inference_mode():
        answers = sit(make, clips, marks, q.k, q.rows, q.device)
    table, scale = score(answers)
    json.dump(dict(eyes=q.eyes, command=" ".join(sys.argv), seconds=round(time.time() - t0), clips=len(clips), marks_per_row=q.k, table=table, scale=scale, answer_fields="clip mark age inside hidden true told unit".split(),
                   answers=answers, marks={n: [{**m, "X": m["X"].tolist()} for m in v] for n, v in marks.items()}), open(q.out, "w"))
    show(table)
    print(f"{time.time() - t0:.0f} s, most memory {torch.cuda.max_memory_reserved(q.device) / 1e9 if q.device.startswith('cuda') else 0:.1f} GB")
