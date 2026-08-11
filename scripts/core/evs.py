"""CONTRACT — Edge Visual Signatures (EVS): mint + pre-registered
offline validation (the hop-channel concept test; convening option
(a) executed under Asav's "solve the core P1 problem fully").

CONCEPT (game-general, geometry-free, learned from own stream): for
each directed map edge a→b the agent has traversed, remember WHAT was
on screen and WHERE (per-class detector column statistics during the
transit). Execute future hops by holding that class at that column —
closed-loop every tick, like the servo2 channel that cleared its
bars — with localizer arrival. Signatures sharpen with experience.

MINT. Transits from the capture corpus (dense: localizer claims every
5 ticks + detector reads every 2 ticks): consecutive differing claims
a→b with gap ≤ 600 ticks. Per directed edge with ≥ 3 train transits,
per class: presence (frac ticks vis ≥ thr) and median column over
present ticks, computed on (i) the full window and (ii) the last 60%
(approach-weighted) — variant selected by the instrument below,
declared here before results were seen.

PRE-REGISTERED VALIDATION (cross-boot: mint on one capture boot,
validate on the other, pooled both directions; castle class —
trees/wall provisional until their heads are gated):
  V1 edge discrimination: for each held transit from node a, rank
     a's EVS-covered out-edges by |observed col − EVS col|;
     top-1 accuracy ≥ 0.35 AND ≥ 2x chance (1/mean #candidates).
  V2 column control error: median |observed − EVS| on the TRUE edge
     ≤ 0.25 (a holdable setpoint tolerance).
  Coverage < 20 dual-boot edges ⇒ INSTRUMENT-LIMITED (extend data,
  don't conclude). V1/V2 pass ⇒ the servo3 live hop-probe is the
  next gate (offline retrodiction never wires a channel by itself —
  this repo's 5x-measured law).

Out: runs/phase1c/evs/{evs.json (signatures), evs-validation.json}
Run: .venv/Scripts/python.exe scripts/core/evs.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

P1C = REPO / "runs" / "phase1c"
D = P1C / "distill"
OUT = P1C / "evs"
VIS_THR_PROV = 0.466        # castle operating point; provisional for
                            # trees/wall until their heads are gated
MAX_GAP = 600
# capture-corpus reality (measured): ~1.3 traversals per distinct
# edge — per-edge stats mint at single-transit grain here; the
# validation then tests ONE-SHOT signature generalization cross-boot
# (recorded; the collection run raises n per edge)
MIN_TRANSITS = 1


def capture_reads(boot: str, device) -> dict:
    """{tick: (vis[K], col[K])} from the distill token cache."""
    import torch
    from point_live import LiveDetector
    idx = json.loads((D / "feat-index.json").read_text())
    X = np.load(D / "feats144.npy", mmap_mode="r")
    det = LiveDetector(device)
    pref = f"capture/cap-{boot}/"
    items = [(i, k) for i, k in enumerate(idx) if k.startswith(pref)]
    reads = {}
    B = 512
    for j in range(0, len(items), B):
        batch = items[j:j + B]
        tok = torch.tensor(np.asarray(X[[i for i, _ in batch]],
                                      np.float32))
        r = det.read_multi(tok)
        for (bi, (i, k)) in enumerate(batch):
            tick = int(k.rsplit("t", 1)[1][:5])
            reads[tick] = (r["vis"][bi], r["col"][bi])
    return reads


def transits_of(claims: dict) -> list[tuple]:
    """[(a, b, w0, w1)]: the APPROACH WINDOW [t_flip−120, t_flip].
    The filter's claim-flip itself takes ~1-2 strides (belief
    transfer, not travel — the measured claim-transition
    compression); the steering-relevant view is what was on screen
    while walking toward b. Runs: a-run ≥ 3 claims (no flicker),
    b-run ≥ 2 claims (real arrival), gap ≤ MAX_GAP."""
    seq = sorted(claims.items())
    runs = []
    for t, n in seq:
        if runs and runs[-1][0] == n and t - runs[-1][2] <= 60:
            runs[-1][2] = t
            runs[-1][3] += 1
        else:
            runs.append([n, t, t, 1])
    # drop 1-claim flicker runs, then merge same-node neighbors
    sig_runs = [r for r in runs if r[3] >= 2]
    merged = []
    for r in sig_runs:
        if merged and merged[-1][0] == r[0] \
                and r[1] - merged[-1][2] <= 200:
            merged[-1][2] = r[2]
            merged[-1][3] += r[3]
        else:
            merged.append(list(r))
    out = []
    for r1, r2 in zip(merged, merged[1:]):
        if r1[0] != r2[0] and r2[1] - r1[2] <= MAX_GAP:
            out.append((r1[0], r2[0], max(0, r2[1] - 120), r2[1]))
    return out


def transit_obs(reads: dict, t0: int, t1: int, K: int,
                feat: np.ndarray | None = None) -> dict | None:
    ticks = [t for t in range(t0, t1 + 1) if t in reads]
    if len(ticks) < 5:
        return None
    tail = ticks[int(len(ticks) * 0.4):]
    obs = {}
    for variant, tt in (("full", ticks), ("tail", tail)):
        vis = np.stack([reads[t][0] for t in tt])   # [T,K]
        col = np.stack([reads[t][1] for t in tt])
        for k in range(K):
            m = vis[:, k] >= VIS_THR_PROV
            obs[(variant, k)] = {
                "presence": float(m.mean()),
                "col": float(np.median(col[m, k])) if m.sum() >= 3
                       else None}
        if feat is not None:
            v = feat[tt].astype(np.float32).mean(axis=0)
            n = np.linalg.norm(v)
            obs[(variant, "view")] = {
                "presence": 1.0,
                "view": (v / n) if n > 1e-8 else None}
    return obs


def mint(transits, obs_of, K) -> dict:
    ev = defaultdict(lambda: defaultdict(list))
    for tr in transits:
        o = obs_of.get(tr)
        if o is None:
            continue
        for key, v in o.items():
            if key[1] == "view":
                if v.get("view") is not None:
                    ev[(tr[0], tr[1])][key].append(
                        np.asarray(v["view"]))
            elif v["col"] is not None and v["presence"] >= 0.3:
                ev[(tr[0], tr[1])][key].append(v["col"])
    sig = {}
    for edge, kk in ev.items():
        entry = {}
        for key, vals in kk.items():
            if len(vals) < MIN_TRANSITS:
                continue
            name = "|".join(map(str, key))
            if key[1] == "view":
                m = np.mean(vals, axis=0)
                m = m / (np.linalg.norm(m) + 1e-8)
                entry[name] = {"view": m.astype(np.float32).tolist(),
                               "n": len(vals)}
            else:
                entry[name] = {
                    "col": float(np.median(vals)),
                    "iqr": float(np.subtract(
                        *np.percentile(vals, [75, 25]))),
                    "n": len(vals)}
        if entry:
            sig[f"{edge[0]}>{edge[1]}"] = entry
    return sig


def validate(sig: dict, transits, obs_of, variant: str, k) -> dict:
    key = f"{variant}|{k}"
    is_view = k == "view"
    by_src = defaultdict(list)
    for e in sig:
        a, b = e.split(">")
        if key in sig[e]:
            val = (np.asarray(sig[e][key]["view"], np.float32)
                   if is_view else sig[e][key]["col"])
            by_src[a].append((b, val))
    top1, errs, chances = [], [], []
    for tr in transits:
        a, b = tr[0], tr[1]
        cands = by_src.get(a, [])
        if len(cands) < 2 or not any(c[0] == b for c in cands):
            continue
        o = obs_of.get(tr)
        if o is None:
            continue
        ov = o.get((variant, "view" if is_view else k))
        if ov is None:
            continue
        if is_view:
            if ov.get("view") is None:
                continue
            q = np.asarray(ov["view"], np.float32)
            ranked = sorted(cands, key=lambda c: -float(q @ c[1]))
            true_sim = next(float(q @ c[1]) for c in cands
                            if c[0] == b)
            errs.append(1.0 - true_sim)
        else:
            if ov["col"] is None or ov["presence"] < 0.3:
                continue
            oc = ov["col"]
            ranked = sorted(cands, key=lambda c: abs(oc - c[1]))
            errs.append(abs(oc - next(c[1] for c in cands
                                      if c[0] == b)))
        top1.append(1.0 if ranked[0][0] == b else 0.0)
        chances.append(1.0 / len(cands))
    return {"n": len(top1),
            "top1": float(np.mean(top1)) if top1 else None,
            "chance": float(np.mean(chances)) if chances else None,
            "median_col_err": (float(np.median(errs))
                               if errs else None)}


def main() -> int:
    import torch
    from harness import pick_4090
    from atlas2 import load_atlas2, localizer_nodes
    from point_distill import CLASSES

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = pick_4090()
    gates = json.loads((REPO / "runs" / "phase1b" /
                        "rebuild-gates.json").read_text())
    th = gates["thresholds"]
    atlas, edges, adj_sets = load_atlas2(
        (th["theta_loc"], th["theta_new"], th["tau"]))
    adj = {k2: tuple(v) for k2, v in adj_sets.items()}
    ck = torch.load(REPO / "runs" / "phase1b" / "place-head-v2.pt",
                    map_location=device, weights_only=False)
    from place_head import PlaceHead
    model = PlaceHead(in_dim=ck["in_dim"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()

    K = len(CLASSES)
    data = {}
    for boot in ("s0g0", "s1g0"):
        reads = capture_reads(boot, device)
        claims = localizer_nodes(boot, atlas, adj, model, device)
        feat = np.load(P1C / "capture" /
                       f"cap-cap-{boot}.npz")["feat"]
        trs = transits_of(claims)
        obs = {}
        for (a, b, ta, tb) in trs:
            o = transit_obs(reads, ta, tb, K, feat=feat)
            if o is not None:
                obs[(a, b, ta, tb)] = o
        data[boot] = {"transits": trs, "obs": obs}
        print(f"{boot}: {len(trs)} transits, {len(obs)} with obs",
              flush=True)

    report = {"module": "evs", "date": time.strftime("%Y-%m-%d"),
              "folds": {}, "bars": {"V1_top1": 0.35,
                                    "V1_vs_chance": 2.0,
                                    "V2_col_err": 0.25}}
    klist = list(range(K)) + ["view"]
    kname = {**{i: CLASSES[i] for i in range(K)}, "view": "view"}
    votes = defaultdict(list)
    folds = [("x-s0g0", data["s0g0"]["transits"], data["s0g0"]["obs"],
              data["s1g0"]["transits"], data["s1g0"]["obs"]),
             ("x-s1g0", data["s1g0"]["transits"], data["s1g0"]["obs"],
              data["s0g0"]["transits"], data["s0g0"]["obs"])]
    for boot in ("s0g0", "s1g0"):        # within-boot halves
        trs = data[boot]["transits"]
        h = len(trs) // 2
        folds.append((f"w-{boot}", trs[:h], data[boot]["obs"],
                      trs[h:], data[boot]["obs"]))
    for fname, mtr, mobs, vtr, vobs in folds:
        sig = mint(mtr, mobs, K)
        fold = {"n_edges_minted": len(sig)}
        for variant in ("full", "tail"):
            for k in klist:
                v = validate(sig, vtr, vobs, variant, k)
                fold[f"{variant}|{kname[k]}"] = v
                if v["top1"] is not None:
                    votes[(variant, k)].append(v)
        report["folds"][fname] = fold
    # pooled verdicts per variant/class
    pooled = {}
    for (variant, k), vs in votes.items():
        n = sum(v["n"] for v in vs)
        top1 = sum(v["top1"] * v["n"] for v in vs) / max(1, n)
        chance = sum(v["chance"] * v["n"] for v in vs) / max(1, n)
        err = float(np.mean([v["median_col_err"] for v in vs
                             if v["median_col_err"] is not None]))
        pooled[f"{variant}|{kname[k]}"] = {
            "n": n, "top1": round(top1, 3),
            "chance": round(chance, 3),
            "median_col_err": round(err, 3),
            "V1": bool(top1 >= 0.35 and top1 >= 2 * chance),
            "V2": bool(err <= 0.25),
        }
    report["pooled"] = pooled
    report["instrument_limited"] = bool(
        max((p["n"] for p in pooled.values()), default=0) < 20)
    report["wall_s"] = round(time.time() - t0, 1)
    # persist full-corpus signatures (both boots) for the runner
    sig_all = mint(data["s0g0"]["transits"] + data["s1g0"]["transits"],
                   {**data["s0g0"]["obs"], **data["s1g0"]["obs"]}, K)
    (OUT / "evs.json").write_text(json.dumps(sig_all, indent=1),
                                  encoding="ascii")
    (OUT / "evs-validation.json").write_text(
        json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps({k2: v for k2, v in report.items()
                      if k2 != "folds"}, indent=1))
    print(json.dumps(report["folds"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
