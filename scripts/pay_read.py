import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent import far
from couch.agent.one import where
from far_fit import spearman, truth
from one import Novelty
from arrow import telemetry

FIRST_PERSON = 0x0C000227


def low_tenth(x, lit, lid, w, q=0.1):
    T, n = x.shape
    out = np.zeros((T, n), np.float32)
    for b in range(n):
        buf = []
        for t in range(T):
            if t and lid[t, b] != lid[t - 1, b]:
                buf = []
            buf.append(x[t, b] if lit[t, b] else np.nan)
            buf = buf[-w:]
            v = np.asarray(buf)
            ok = np.isfinite(v)
            out[t, b] = np.quantile(v[ok], q) if ok.sum() >= w // 4 else np.nan
    return out


def sense_of(f, D, dev, seed):
    ticks = np.flatnonzero(D["at"] >= 0)
    n = D["lid"].shape[1]
    nov = Novelty(n, dev, every=4, seed=seed, floor=0.25, top=100.0)
    out = np.zeros((len(ticks), n), np.float32)
    for k, t in enumerate(ticks):
        with torch.no_grad():
            e = f(D["tok"][D["at"][t]])
        out[k] = nov(e, D["lit"][t], k)
    return ticks, out, nov


def read(run, fs, dev, seed=0, keep=""):
    import spot_fit
    D = spot_fit.load(run, dev) | {"phis": far.read(run, keys=("phis",))["phis"]}
    T = len(D["lid"])
    tr = truth(run, T)
    T = min(T, len(tr["y"]))
    act = telemetry(run).get("action")
    senses = {}
    for name, f in fs.items():
        ticks, raw, nov = sense_of(f, D, dev, seed)
        if keep:
            Path(keep).mkdir(parents=True, exist_ok=True)
            nov.save(Path(keep) / f"novelty_{name}_{Path(run).name}.pt")
        ok = ticks < T
        senses[name] = (ticks[ok], raw[ok], low_tenth(raw[ok], D["lit"][ticks[ok]], D["lid"][ticks[ok]], 67))
    tk = next(iter(senses.values()))[0]
    senses["recorded"] = (tk, None, np.where(D["phis"][tk] > 0, D["phis"][tk], np.nan))
    out = {"run": str(run), "ticks": int(T)}
    lid, lit, up = D["lid"][tk], D["lit"][tk], tr["up"][tk]
    lives = []
    for b in range(lid.shape[1]):
        cut = np.flatnonzero(np.diff(lid[:, b]) != 0) + 1
        for s, e in zip(np.r_[0, cut], np.r_[cut, len(tk)]):
            if e - s >= 100 and tr["course"][tk[s:e], b].any():
                lives.append((b, s, e, float(up[s:e, b].max()), float(np.where(tr["course"][tk[s:e], b], tr["y"][tk[s:e], b], -1e9).max())))
    L = np.asarray([(l[3], l[4]) for l in lives])
    out["course_lives"], out["lives_above_1600_on_mountain"] = len(lives), int((L[:, 0] > 1.6).sum()) if len(L) else 0
    for name, (_, raw, phis) in senses.items():
        rec, peak = far.records(np.nan_to_num(phis), lid, lit & np.isfinite(phis))
        phis = np.nan_to_num(phis)
        pay = np.asarray([rec[s:e, b].sum() for b, s, e, _, _ in lives])
        row = {"life_pay~mountain_height_spearman": round(spearman(pay, L[:, 0]), 4), "life_pay~highest_point_spearman": round(spearman(pay, L[:, 1]), 4), "life_pay_median": round(float(np.median(pay)), 4), "life_pay_q90": round(float(np.quantile(pay, 0.9)), 4)}
        hi = L[:, 0] > 1.6
        if hi.any():
            rk = np.argsort(np.argsort(-pay))
            row |= {"climbers_pay": np.round(pay[hi], 3).tolist(), "climbers_rank_pct": np.round(100.0 * rk[hi] / len(pay), 1).tolist()}
            mono = []
            for (b, s, e, m, _), h in zip(lives, hi):
                if h:
                    on = (up[s:e, b] > 0.8) & lit[s:e, b]
                    if on.sum() > 30:
                        mono.append(round(spearman(phis[s:e, b][on], up[s:e, b][on]), 3))
            row["climbers_sense~height_within_life"] = mono
        if raw is not None and act is not None:
            c = tr["course"][tk] & lit
            fp = (act[tk] == FIRST_PERSON) & c
            if fp.sum() > 20:
                row["first_person_bonus_sd"] = round(float((raw[fp].mean() - raw[c & ~fp].mean()) / max(raw[c].std(), 1e-9)), 3)
                row["first_person_ticks"] = int(fp.sum())
            pads = D["pad"][tk]
            for name_, cols in (("camera_turn", (4, 5)), ("c_up", (6,)), ("c_down", (7,))):
                on = (pads[..., list(cols)] > 0).any(-1) & c
                if on.sum() > 20:
                    row[name_ + "_held_bonus_sd"] = round(float((raw[on].mean() - raw[c & ~on].mean()) / max(raw[c].std(), 1e-9)), 3)
            moving = c & (np.linalg.norm(np.diff(tr["pos"][tk], axis=0, append=tr["pos"][tk][-1:]), axis=-1) > 30)
            row["moving_bonus_sd"] = round(float((raw[moving].mean() - raw[c & ~moving].mean()) / max(raw[c].std(), 1e-9)), 3)
        out[name] = row
    return out


def main():
    from spot_fit import Spot
    from couch.agent.far import Place, Still
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--spot", default="")
    ap.add_argument("--conv", type=int, default=0)
    ap.add_argument("--keep", default="", help="save each sense's rarity memory at the end of each run here (a start memory for --novelty-from)")
    ap.add_argument("--where", default="/home/yezus/agent/runs/core/senses/token_stats.pt")
    ap.add_argument("--device", default="cuda:2")
    a = ap.parse_args()
    dev = torch.device(a.device)
    tstat = [v.to(dev) for v in torch.load(a.where, map_location="cpu", weights_only=False).values()]
    fs = {"where": lambda x: where(x, *tstat)}
    if a.spot:
        st = torch.load(a.spot, map_location="cpu", weights_only=False)
        if "still" in st:
            fs["still"] = Still(*tstat).to(dev).eval()
            fs["still"].load_state_dict(st["still"])
        if "place" in st:
            fs["place"] = Place(*tstat).to(dev).eval()
            fs["place"].load_state_dict(st["place"])
        if a.conv:
            fs["spot"] = Spot().to(dev).eval()
            fs["spot"].load_state_dict(st["net"])
    for r in a.runs:
        print(json.dumps(read(r, fs, dev, keep=a.keep)), flush=True)


if __name__ == "__main__":
    main()
