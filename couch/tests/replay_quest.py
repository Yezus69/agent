import argparse
import glob
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from couch.agent.hud import STAR_BOX
from couch.agent.reward import Change

COIN_BOX = (STAR_BOX[0] - 74, STAR_BOX[1], STAR_BOX[2] - 74, STAR_BOX[3])
BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT")


def frame(z, k):
    return cv2.imdecode(z["film_jpg"][z["film_off"][k]:z["film_off"][k + 1]], cv2.IMREAD_COLOR)[..., ::-1]


def sustained(rate, hold=5):
    r = np.where(np.isnan(rate), np.inf, rate)
    return float(np.lib.stride_tricks.sliding_window_view(r, hold).max(1).min()) if len(r) >= hold else np.inf


def digits(path):
    z = {k: v for k, v in np.load(path).items() if k.startswith("film")}
    if not len(z["film_tick"]):
        return []
    level = np.load(path.replace("episodes", "eval_trace"))["level"][z["film_tick"]]
    cut = np.r_[0, np.flatnonzero(np.diff(level)) + 1, len(level)]
    out = []
    for a, b in zip(cut[:-1], cut[1:]):
        S, C, rs, fs, fc = Change(1), Change(1, COIN_BOX), [], False, False
        for k in range(a, b):
            f = frame(z, k)[None]
            seen = f[:, ::8, ::8].mean((1, 2, 3)) >= 20
            fs |= bool(S(f, seen)[0])
            fc |= bool(C(f, seen)[0])
            rs.append(S.rate[0])
        rs = np.array(rs)
        out.append({"level": int(level[a]), "checked": int(np.isfinite(rs).sum()), "star": fs, "coin": fc, "low": sustained(rs)})
    return out


def star(paths):
    with ThreadPoolExecutor(8) as ex:
        segs = [s for r in ex.map(digits, paths) for s in r]
    c = [s for s in segs if s["level"] == 9]
    print(json.dumps({"episodes": len(paths), "segments": len(segs), "frames_checked": sum(s["checked"] for s in segs), "star_fires": sum(s["star"] for s in segs),
                      "lowest_sustained_rate": round(min(s["low"] for s in segs), 3), "course_segments": len(c), "course_frames_checked": sum(s["checked"] for s in c),
                      "course_star_fires": sum(s["star"] for s in c), "course_lowest_sustained_rate": round(min(s["low"] for s in c), 3),
                      "coin_box_fires_course_segments": sum(s["coin"] for s in c), "threshold": Change(1).thr}))


class Spy:
    def __init__(self, counter):
        self.counter, self.hits, self.t = counter, [], 0

    def reset(self, i):
        self.counter.reset(i)

    def __call__(self, i, rgb):
        v = self.counter(i, rgb)
        if v:
            self.hits.append((self.t, i))
        return v


def replay(paths, probe, near):
    import torch

    from couch.agent.avatar import Avatar
    from couch.agent.hud import Counter
    from couch.agent.locate import Locator
    from couch.agent.reward import Quest, probes
    from couch.agent.signals import Eyes

    n = len(paths)
    Z = [{k: v for k, v in np.load(p).items() if k.startswith("film")} for p in paths]
    tr = [np.load(p.replace("episodes", "eval_trace")) for p in paths]
    T = min(len(z["film_tick"]) for z in Z)
    targets = probes([{"probe": probe, "weight": 1.0} | ({"near": near} if near is not None else {})], "cuda")
    spy = Spy(Counter(ROOT / "runs/g2/ec_C1/mind/body/hud.npz", n))
    log = Path(tempfile.mkdtemp()) / "visits.jsonl"
    q = Quest(n, targets, Locator.load(ROOT / "runs/n2/loc1/locator.pt"), Avatar(ROOT / "runs/h0/avatar/avatar.pt", "cuda"), spy, log, BUTTONS)
    eyes = Eyes(torch.device("cuda"), (240, 320), batch_size=n)
    R, ON, END, MASS = np.zeros((T + 1, n)), np.zeros((T + 1, n), bool), np.zeros((T + 1, n), bool), np.zeros((T + 1, n))
    act = torch.zeros(n, 1 + len(BUTTONS), dtype=torch.long, device="cuda")
    with ThreadPoolExecutor(n) as ex:
        for t in range(T + 1):
            spy.t = t
            f = np.stack(list(ex.map(lambda z: frame(z, min(t, T - 1)), Z)))
            patches, _ = eyes(f)
            r, end, on = q(None, f, patches, np.full(n, t == T))
            q.hint(act)
            R[t], ON[t], END[t], MASS[t] = r, on, end, q.mass[:, 0]
    level = np.stack([x["level"][z["film_tick"][:T]] for x, z in zip(tr, Z)], 1)
    c, on = level == 9, ON[:T]
    dying = np.stack([(x["flags"][z["film_tick"][:T]] & 2) != 0 for x, z in zip(tr, Z)], 1)
    tele = [(int(t), int(i)) for t, i in zip(*np.nonzero(dying & ~np.vstack([np.zeros((1, n), bool), dying[:-1]])))]
    ends = [(int(t), int(i)) for t, i in zip(*np.nonzero(END))]
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    for row in rows:
        i, a = row["env"], row["entry"]
        b = next(t for t, j in ends if j == i and t > a)
        row["reward"] = round(float(R[a:b + 1, i].sum()), 2)
    print(json.dumps({"episodes": [p[-24:] for p in paths], "ticks": T, "probe": probe, "near": targets[0].near,
                      "latch": {"precision": round(float((on & c).sum() / max(on.sum(), 1)), 3), "recall": round(float((on & c).sum() / max(c.sum(), 1)), 3), "on_ticks": int(on.sum()), "course_ticks": int(c.sum())},
                      "deaths_telemetry": [{"tick": t, "env": i, "level": int(level[t, i])} for t, i in tele],
                      "deaths_hud": [{"tick": t, "env": i, "level": int(level[min(t, T - 1), i]), "latch_on": bool(ON[t, i] or END[t, i])} for t, i in spy.hits],
                      "latch_ends": [{"tick": t, "env": i} for t, i in ends], "star_events": sum(r["star"] for r in rows),
                      "mass_course_pct": np.percentile(MASS[:T][c], [50, 90, 99]).round(2).tolist() if c.any() else None, "visits": rows}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("star", "replay"))
    ap.add_argument("--probe", default=str(ROOT / "runs/s1/probes/chomp.pt"))
    ap.add_argument("--near", type=float)
    ap.add_argument("--episodes", nargs="+", default=["e00_00005", "e02_00004", "e03_00006", "e05_00003"])
    a = ap.parse_args()
    if a.part == "star":
        star(sorted(glob.glob(str(ROOT / "runs/n2/r2a/episodes/*.npz"))) + sorted(glob.glob(str(ROOT / "runs/n2/r2b/episodes/*.npz"))))
    else:
        real = Path(a.probe).exists()
        replay([str(ROOT / "runs/n2/r2a/episodes" / f"{e}.npz") for e in a.episodes], a.probe if real else str(ROOT / "runs/h0/avatar/avatar.pt"), a.near if real or a.near else 4.0)
