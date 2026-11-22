import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.one import HOP, SPAN, STILL, UNIT, Tape, eased, load_net, seams
from ladder import ZONES, zone
from summit import KING, load
from summit import read as ladder_read

CELL, STRIDE, WET, GROUP = 400.0, 30, 0x0C0, 0x1C0
FIELDS = ("level", "pos", "action", "health")


def cells(level, pos):
    return [(int(lv), int(x // CELL), int(y // CELL), int(z // CELL)) for lv, (x, y, z) in zip(level, pos)]


def positioned(D):
    return (D["action"] != 0) & (np.abs(D["pos"]).sum(-1) > 0)


def first_reach(runs):
    out = {}
    for run in runs:
        D = load(run, FIELDS)
        on = positioned(D)
        for b in range(D["level"].shape[1]):
            t = np.flatnonzero(on[:, b])
            for k, c in zip(t, cells(D["level"][t, b], D["pos"][t, b])):
                if c not in out or k < out[c]:
                    out[c] = int(k)
    return out


@torch.no_grad()
def read_depth(net, tp, body, dev, chunk=2000):
    rows = np.arange(tp.oldest, tp.t) % tp.c
    bt = {k: torch.as_tensor(np.asarray(tp.read(k, rows, body)))[None].to(dev) for k in ("lid", "cut", "ok", "first", "lit")}
    y, keep = [], SPAN - 1
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        for s in range(0, len(rows), chunk):
            lo = max(0, s - keep)
            x = torch.as_tensor(tp.frames(rows[lo:s + chunk], body))[None].to(dev)
            y.append(net.depth(x, bt["lit"][:, lo:s + chunk])[0, s - lo:])
    y = torch.cat(y)
    before = seams(bt)[0].cpu()
    whole = bt["lit"][0].cpu() & (before == torch.nn.functional.pad(before, (keep, 0), value=-1)[:len(rows)])
    come, go = (x.cpu() for x in net.depth.read(y)[:2])
    return (come.numpy() * UNIT, go.numpy() * UNIT, eased(-go[None], whole[None])[0].numpy() * UNIT, whole.numpy(), before.numpy(), np.asarray(tp.read("pad", rows, body)), bt["cut"][0].cpu().numpy())


def rank(a, b):
    if len(a) < 20 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return round(float(np.corrcoef(ra, rb)[0, 1]), 4)


def mean(x):
    return round(float(np.mean(x)), 2) if len(x) else None


def mid(x):
    return round(float(np.median(x)), 1) if len(x) else None


def same_place(R, m, early=3000, late=5000):
    cell, age = R["cell"][m], R["age"][m]
    ids, where, n = np.unique(cell, return_inverse=True, return_counts=True)
    keep = n[where] >= 200
    if keep.sum() < 1000:
        return None
    centred = lambda v: (v - (np.bincount(where, v, len(ids)) / n)[where])[keep]
    X = np.c_[centred(age / 1000.0), centred(R["hurts"][m].astype(float)), centred(R["rises"][m].astype(float))]
    out = {"rows": int(keep.sum()), "cells": int((n >= 200).sum())}
    for name, v in (("depth", R["come"][m]), ("way_there", R["go"][m])):
        gap = [(np.median(v[q & (age >= late)]) - np.median(v[q & (age < early)]), min((q & (age >= late)).sum(), (q & (age < early)).sum()))
               for q in (cell == c for c in ids[n >= 200]) if (q & (age >= late)).sum() >= 30 and (q & (age < early)).sum() >= 30]
        slope = np.linalg.lstsq(X, centred(v.astype(float)), rcond=None)[0]
        out[name] = {"late_less_early": round(float(np.average([g for g, _ in gap], weights=[w for _, w in gap])), 1) if gap else None, "cells_compared": len(gap),
                     "per_1000_ticks_in_scene": round(float(slope[0]), 1), "per_hurt": round(float(slope[1]), 1), "per_counter_rise": round(float(slope[2]), 1)}
    return out


def score(net, tape, run, reach, dev):
    tp, D = Tape(tape), load(run, FIELDS + ("cam_yaw",))
    if tp.t > tp.c:
        raise SystemExit(f"{tape}: the ring wrapped, so its rows no longer line up with the telemetry")
    T, B = D["level"].shape
    on = positioned(D)
    far = HOP * round(float(net.depth.far) / HOP) * UNIT
    R = {k: [] for k in ("come", "go", "high", "true", "level", "zone", "king", "wet", "body", "cell", "age", "hurts", "rises")}
    S = {k: [] for k in ("dhigh", "dtrue", "moved", "level", "pressed", "turned", "wet0", "wet1", "dking", "dhigh10", "dtrue10")}
    jitter, bodies, read = [], [], {}
    for b in range(B):
        come, go, high, whole, before, pad, cut = read_depth(net, tp, b, dev)
        read[b] = (high, whole)
        n = min(len(come) - 1, T)
        come, go, high, whole, before, pad = come[1:n + 1], go[1:n + 1], high[1:n + 1], whole[1:n + 1], before[1:n + 1], pad[1:n + 1]
        lv, pos, act, yaw = D["level"][:n, b], D["pos"][:n, b], D["action"][:n, b].astype(np.int64), D["cam_yaw"][:n, b].astype(np.float64) * (np.pi / 32768)
        true = np.array([reach.get(c, -1) for c in cells(lv, pos)], np.float64)
        ok = whole & on[:n, b] & (true >= 0)
        z, wet, king = zone(lv, pos, act), (lv == 16) & ((act & GROUP) == WET), np.linalg.norm(pos - KING, axis=1)
        t = np.flatnonzero(ok)
        ev = np.asarray(tp.read("ev", np.arange(tp.oldest + 1, tp.oldest + n + 1) % tp.c, b)).astype(np.float32)
        since = np.maximum.accumulate(np.where(np.r_[True, lv[1:] != lv[:-1]], np.arange(n), 0))
        counts = [np.cumsum(ev[:, k] > 0) for k in (2, 1)]
        for k, v in (("come", come), ("go", go), ("high", high), ("true", true), ("level", lv), ("zone", z), ("king", king), ("wet", wet), ("age", np.arange(n) - since),
                     ("cell", (lv.astype(np.int64) * 1000 + np.floor(pos[:, 0] / CELL).astype(np.int64) + 500) * 1000 + np.floor(pos[:, 2] / CELL).astype(np.int64) + 500),
                     ("hurts", counts[0] - counts[0][since]), ("rises", counts[1] - counts[1][since])):
            R[k].append(v[t])
        R["body"].append(np.full(len(t), b))
        for k, (dp, dt) in ((STRIDE, ("dhigh", "dtrue")), (100, ("dhigh10", "dtrue10"))):
            a = np.arange(0, n - k, 10)
            a = a[ok[a] & ok[a + k] & (before[a] == before[a + k]) & (lv[a] == lv[a + k])]
            S[dp].append(high[a + k] - high[a]), S[dt].append(true[a + k] - true[a])
            if k == STRIDE:
                win = np.lib.stride_tricks.sliding_window_view(pad, k, axis=0)[a]
                S["moved"].append(np.linalg.norm(pos[a + k] - pos[a], axis=1)), S["level"].append(lv[a]), S["wet0"].append(wet[a]), S["wet1"].append(wet[a + k]), S["dking"].append(king[a + k] - king[a])
                S["pressed"].append(((win[:, 0] != STILL).any(-1) | (win[:, 4:8] > 0).any((1, 2))))
                S["turned"].append(np.abs(np.angle(np.exp(1j * (yaw[a + k] - yaw[a])))))
        step = np.flatnonzero(ok[1:] & ok[:-1] & (before[1:] == before[:-1]))
        jitter.append(high[step + 1] - high[step])
        last = np.maximum.accumulate(np.where(whole, np.arange(n), -1))
        held = high[np.maximum(last, 0)]
        known = (last >= 0) & (before[np.maximum(last, 0)] == before)
        gain = (held[1:] - held[:-1]) * (known[1:] & known[:-1])
        deep = int(z[on[:n, b]].max()) if on[:n, b].any() else -1
        bodies.append((ZONES[deep] if deep >= 0 else "none", float(gain.sum()), float(wet[on[:n, b]].mean()) if on[:n, b].any() else 0.0, float(high[whole][0]) if whole.any() else 0.0,
                       float(high[whole].max()) if whole.any() else 0.0))
    R, S = {k: np.concatenate(v) for k, v in R.items()}, {k: np.concatenate(v) for k, v in S.items()}
    course, grounds, castle, edge = R["level"] == 9, R["level"] == 16, R["level"] == 6, R["come"] >= far
    out = {"rows": int(len(R["come"])), "bodies": B, "frontier_ticks": round(far, 1),
           "frontier": {"share_of_rows": mean(edge), "by_zone": {name: int((edge & (R["zone"] == k)).sum()) for k, name in enumerate(ZONES)}, "in_the_moat": int((edge & R["wet"]).sum()),
                        "bodies": int(len(np.unique(R["body"][edge])))},
           "depth_rank_with_first_reach": {"all": rank(R["come"], R["true"]), "course": rank(R["come"][course], R["true"][course]), "grounds": rank(R["come"][grounds], R["true"][grounds]),
                                           "castle": rank(R["come"][castle], R["true"][castle])},
           "course_rank_of_height_with_nearness_to_king": rank(R["high"][course], -R["king"][course]),
           "medians_by_zone_ticks": {name: {"rows": int((R["zone"] == k).sum()), "depth": mid(R["come"][R["zone"] == k]), "way_there": mid(R["go"][R["zone"] == k]), "height": mid(R["high"][R["zone"] == k]),
                                            "first_reach": mid(R["true"][R["zone"] == k])} for k, name in enumerate(ZONES)},
           "moat": {"rows": int(R["wet"].sum()), "depth": mid(R["come"][R["wet"]]), "way_there": mid(R["go"][R["wet"]]), "height": mid(R["high"][R["wet"]]),
                    "grounds_dry_height": mid(R["high"][grounds & ~R["wet"]]), "castle_height": mid(R["high"][castle]), "course_height": mid(R["high"][course])},
           "one_tick_change_of_height_ticks": {"sd": mean(np.concatenate(jitter).std()[None]), "p99_abs": mean(np.percentile(np.abs(np.concatenate(jitter)), 99)[None])}}
    out["same_place"] = {name: same_place(R, m) for name, m in (("course", course), ("grounds", grounds), ("castle", castle))}
    strides = {}
    for name, m in (("all", np.ones(len(S["dhigh"]), bool)), ("course", S["level"] == 9), ("grounds", S["level"] == 16), ("castle", S["level"] == 6)):
        way_in, way_back = m & (S["dtrue"] >= 15), m & (S["dtrue"] <= -15)
        still = m & (S["moved"] < 50) & S["pressed"]
        camera = still & (S["turned"] > np.pi / 6)
        strides[name] = {"way_in": [int(way_in.sum()), mean(S["dhigh"][way_in])], "way_back": [int(way_back.sum()), mean(S["dhigh"][way_back])], "still_with_pad": [int(still.sum()), mean(S["dhigh"][still])],
                         "still_camera_turned_30_deg": [int(camera.sum()), mean(S["dhigh"][camera]), mean(np.abs(S["dhigh"][camera]))], "rank_with_first_reach_change": rank(S["dhigh"][m], S["dtrue"][m])}
    into, out_of = ~S["wet0"] & S["wet1"] & (S["level"] == 16), S["wet0"] & ~S["wet1"] & (S["level"] == 16)
    strides["moat"] = {"into": [int(into.sum()), mean(S["dhigh"][into])], "out_of": [int(out_of.sum()), mean(S["dhigh"][out_of])], "swimming": [int((S["wet0"] & S["wet1"]).sum()), mean(S["dhigh"][S["wet0"] & S["wet1"]])]}
    c = S["level"] == 9
    strides["course_toward_king"] = {"rank": rank(S["dhigh"][c], -S["dking"][c]), "nearer_300": [int((c & (S["dking"] < -300)).sum()), mean(S["dhigh"][c & (S["dking"] < -300)])],
                                     "further_300": [int((c & (S["dking"] > 300)).sum()), mean(S["dhigh"][c & (S["dking"] > 300)])]}
    out["three_second_change_of_height_ticks"] = strides
    out["ten_second_rank_with_first_reach_change"] = rank(S["dhigh10"], S["dtrue10"])
    gate = {"pass": [], "turn_back": []}
    for v in ladder_read(run, details=True).get("visits", []):
        high, whole = read[v["body"]]
        for c in v["wall"]:
            a, e = c["start"] + 1, (c["pass"] + 50 if c["pass"] is not None else c["stop"]) + 1
            lo, hi = np.flatnonzero(whole[:a + 1]), np.flatnonzero(whole[:min(e, len(high) - 1) + 1])
            if len(lo) and len(hi):
                gate["pass" if c["pass"] is not None else "turn_back"].append(float(high[hi[-1]] - high[lo[-1]]))
    out["gate_contacts_change_of_height_ticks"] = {k: [len(v), mean(v)] for k, v in gate.items()}
    by = {}
    for deep, paid, wet, start, top in bodies:
        by.setdefault(deep, []).append((paid, wet, top - start))
    out["bodies_by_deepest_zone"] = {k: {"bodies": len(v), "paid_ticks_mean": mean([p for p, _, _ in v]), "share_of_time_in_moat": mean([w for _, w, _ in v]), "best_climb_ticks_mean": mean([c for _, _, c in v])}
                                     for k, v in sorted(by.items(), key=lambda kv: ZONES.index(kv[0]) if kv[0] in ZONES else -1)}
    return out


def main():
    ap = argparse.ArgumentParser(description="what the depth read says on a tape it was not fitted on, beside the game's telemetry (evaluation only; nothing here is fitted or kept): where its frontier "
                                             "lies, depth's rank agreement with the earliest tick any reference body stood in the same 400-unit cell, whether the same 400-unit cell reads the same "
                                             "early and late in a scene and after a hurt or a counter rise (a read that does not is a clock, R895), and what would be paid, the change of the way "
                                             "there: by zone, over 3 s on the way in, the way back, standing still with the pad or the camera moving, into and out of the moat, toward the King, at "
                                             "gate contacts, and summed over each body")
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--tape", required=True)
    ap.add_argument("--run", required=True, help="that tape's actor run folder, for its telemetry")
    ap.add_argument("--reference", nargs="+", required=True, help="run folders from power-on whose telemetry gives the earliest tick each cell was reached")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev, out = torch.device(a.device), {}
    reach = first_reach(a.reference)
    for ckpt in a.ckpts:
        net, state, _ = load_net(ckpt, dev)
        out[ckpt] = {"updates": state.get("updates", 0)} | score(net, a.tape, a.run, reach, dev)
        print(json.dumps({ckpt: out[ckpt]}, indent=1), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
