import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.sense import DEATH, HIT, backfill

ROOT = Path("/home/yezus/agent/runs")


def telem(run):
    z = [np.load(p) for p in sorted((run / "telem").glob("t*.npz"))]
    return {k: np.concatenate([x[k] for x in z]) for k in ("level", "health", "action")}


def near(a, b, lo, hi):
    if not len(a):
        return np.zeros(0, bool)
    if not len(b):
        return np.zeros(len(a), bool)
    i = np.searchsorted(b, a - lo)
    return (i < len(b)) & (b[np.minimum(i, len(b) - 1)] <= a + hi)


def score(ev, tick, tel, n):
    T = len(tel["level"])
    ok = tick < T
    lv, hp, act = tel["level"], tel["health"].astype(np.int32), tel["action"]
    same = np.r_[np.zeros((1, n), bool), lv[1:] == lv[:-1]]
    death = same & (hp < 0x100) & np.r_[np.zeros((1, n), bool), hp[:-1] >= 0x100] & (lv == 9)
    drop = same & np.r_[np.zeros((1, n), bool), (hp[1:] >> 8) < (hp[:-1] >> 8)]
    wet = ((act & 0x1C0) == 0xC0)
    cw = np.r_[np.zeros((1, n), np.int64), np.cumsum(wet, 0)]
    wet30 = cw[np.arange(T) + 1] - cw[np.maximum(np.arange(T) - 30, 0)] > 0
    chg = ~same
    cc = np.r_[np.zeros((1, n), np.int64), np.cumsum(chg, 0)]
    lvl20 = cc[np.minimum(np.arange(T) + 21, T)] - cc[np.maximum(np.arange(T) - 20, 0)] > 0
    mask = wet30 | lvl20
    covered = np.zeros(T, bool)
    covered[tick[ok]] = True
    out = {k: 0 for k in ("death_n", "death_true", "death_truth", "death_found", "death_exit", "hit_n", "hit_true", "hit_masked", "hit_truth", "hit_found")}
    for b in range(n):
        dt = tick[ok][(ev[ok, b] & DEATH) > 0]
        tt = np.flatnonzero(death[:, b] & covered)
        out["death_n"] += len(dt)
        out["death_true"] += int(near(dt, tt, 150, 0).sum())
        out["death_truth"] += len(tt)
        out["death_found"] += int(near(tt, dt, 0, 150).sum())
        out["death_exit"] += int(sum((lv[t:min(t + 300, T), b] != 9).any() for t in dt))
        ht = tick[ok][(ev[ok, b] & HIT) > 0]
        hm = mask[ht, b]
        out["hit_masked"] += int(hm.sum())
        ht = ht[~hm]
        dd = np.flatnonzero(drop[:, b] & covered)
        first = dd[np.r_[True, np.diff(dd) > 15]] if len(dd) else dd
        first = first[~mask[first, b]]
        out["hit_n"] += len(ht)
        out["hit_true"] += int(near(ht, dd, 10, 10).sum())
        out["hit_truth"] += len(first)
        out["hit_found"] += int(near(first, ht, 10, 10).sum())
    bh = covered.sum() * n / 36000
    out["body_hours"] = round(float(bh), 2)
    out["death_precision"] = out["death_true"] / out["death_n"] if out["death_n"] else None
    out["death_recall"] = out["death_found"] / out["death_truth"] if out["death_truth"] else None
    out["hit_precision"] = out["hit_true"] / out["hit_n"] if out["hit_n"] else None
    out["hit_recall"] = out["hit_found"] / out["hit_truth"] if out["hit_truth"] else None
    out["death_per_bh"] = round(out["death_n"] / bh, 3) if bh else None
    out["truth_death_per_bh"] = round(out["death_truth"] / bh, 3) if bh else None
    return out


def shifted(ev, rng, bit):
    out = ev & ~np.uint8(bit)
    for b in range(ev.shape[1]):
        out[:, b] |= np.roll(ev[:, b] & bit, int(rng.integers(3000, max(3001, len(ev) - 3000))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default=str(ROOT / "s4/ev"))
    ap.add_argument("--write", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = json.load(open(out / "backfill.json")) if (out / "backfill.json").exists() else {}
    for name in a.runs.split(","):
        run = ROOT / name
        ev, st = backfill(run)
        n = ev.shape[1]
        tick = np.fromfile(run / "store" / "tick.bin", np.int64)[:len(ev) * n].reshape(len(ev), n)[:, 0]
        tel = telem(run)
        sc = score(ev, tick, tel, n)
        ctl = score(shifted(shifted(ev, np.random.default_rng(1), DEATH), np.random.default_rng(2), HIT), tick, tel, n)
        sc["control_death_precision"], sc["control_hit_precision"] = ctl["death_precision"], ctl["hit_precision"]
        chain = (run / "chain.jsonl").exists()
        sense = st.get("sense_extra") is not None and 0 <= st["sense_extra"] <= 40
        death_ok = chain and sc["death_precision"] is not None and sc["death_precision"] >= 0.9
        hit_ok = sense and sc["hit_precision"] is not None and sc["hit_precision"] >= 0.8
        if not death_ok:
            ev &= ~np.uint8(DEATH)
        if not hit_ok:
            ev &= ~np.uint8(HIT)
        meta = {"ev": "backfill", "death": bool(death_ok), "hit": bool(hit_ok), "chain": chain, "sense": bool(sense)} | st
        report[name] = meta | sc
        print(name, json.dumps(report[name]), flush=True)
        if a.write:
            root = run / "store"
            ev.tofile(root / "ev.tmp")
            np.full(ev.shape, 255, np.uint8).tofile(root / "meter.tmp")
            (root / "ev.tmp").replace(root / "ev.bin")
            (root / "meter.tmp").replace(root / "meter.bin")
            json.dump(meta, open(root / "ev.json", "w"))
        json.dump(report, open(out / "backfill.json", "w"), indent=1)


if __name__ == "__main__":
    main()
