"""CONTRACT — EVS mint v2: multi-shot view signatures from the vmhop
collection run (+ capture), and validation v2 at deployment grain.

vmhop npz logs claims per tick (node idx at strides, −1 between) and
feat per tick — transits extract directly, no replay. Approach window
= [t_flip − 120, t_flip], tail 60% (the v1-selected variant).

PRE-REGISTERED (bars unchanged from evs.py): V1 top1 ≥ 0.35 AND
≥ 2x chance, cross-fold (mint on capture + vmhop boot s0, validate
vmhop boot s1; and swap). Report top1 stratified by mint-side
per-edge n (n≥2 "multi-shot" vs n=1) — the multi-shot stratum is the
deployment-grain read. V2 (view): median (1 − true-edge cos) ≤ 0.25.

Output: runs/phase1c/evs/evs.json REWRITTEN with the pooled-corpus
signatures (v1 backed up to evs-v1.json) + evs2-validation.json.

Run: .venv/Scripts/python.exe scripts/core/evs_mint2.py
"""

from __future__ import annotations

import json
import shutil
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
OUT = P1C / "evs"
MAX_GAP = 600


def npz_transits(f: Path, node_ids: list[str]) -> tuple:
    """(transits [(a,b,w0,w1)], feat, walk_mask) from a vmhop npz.
    walk_mask marks WALK/JUMP ticks (chunks 0-15): spin/cam/stop
    ticks blur the approach view into a place panorama — the v2-mint
    contamination that killed the first probe (measured: p75 spin
    fraction 0.43-0.75 in collect transit windows; symmetric in the
    offline validation, hence invisible to it)."""
    d = np.load(f)
    claim, feat = d["claim"], d["feat"]
    walk = (d["chunk"] >= 0) & (d["chunk"] <= 15)
    seq = [(t, node_ids[c]) for t, c in enumerate(claim) if c >= 0]
    runs = []
    for t, n in seq:
        if runs and runs[-1][0] == n and t - runs[-1][2] <= 60:
            runs[-1][2] = t
            runs[-1][3] += 1
        else:
            runs.append([n, t, t, 1])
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
    return out, feat, walk


def view_of(feat: np.ndarray, w0: int, w1: int,
            walk: np.ndarray | None = None) -> np.ndarray | None:
    seg = feat[w0:w1 + 1].astype(np.float32)
    if walk is not None:
        m = walk[w0:w1 + 1]
        seg = seg[m]
    if len(seg) < 20:
        return None
    tail = seg[int(len(seg) * 0.4):]
    v = tail.mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else None


def mint_views(items) -> dict:
    """items: [(edge, view)] -> {edge: {'view': mean, 'n': k}}"""
    ev = defaultdict(list)
    for e, v in items:
        ev[e].append(v)
    sig = {}
    for e, vs in ev.items():
        m = np.mean(vs, axis=0)
        m = m / (np.linalg.norm(m) + 1e-8)
        sig[e] = {"view": m.astype(np.float32), "n": len(vs)}
    return sig


def validate(sig, held_items) -> dict:
    views = {e: v["view"] for e, v in sig.items()}
    mu = np.mean(list(views.values()), axis=0)
    cv = {}
    for e, v in views.items():
        w = v - mu
        cv[e] = w / (np.linalg.norm(w) + 1e-8)
    by_src = defaultdict(list)
    for (a, b), v in cv.items():
        by_src[a].append((b, v))
    strata = {"all": [], "multi": [], "single": []}
    chances = {"all": [], "multi": [], "single": []}
    errs = []
    for (a, b), q0 in held_items:
        cands = by_src.get(a, [])
        if len(cands) < 2 or not any(c[0] == b for c in cands):
            continue
        q = q0 - mu
        q = q / (np.linalg.norm(q) + 1e-8)
        ranked = sorted(cands, key=lambda c: -float(q @ c[1]))
        hit = 1.0 if ranked[0][0] == b else 0.0
        errs.append(1.0 - next(float(q @ c[1]) for c in cands
                               if c[0] == b))
        n_mint = sig[(a, b)]["n"]
        strata["all"].append(hit)
        chances["all"].append(1.0 / len(cands))
        key = "multi" if n_mint >= 2 else "single"
        strata[key].append(hit)
        chances[key].append(1.0 / len(cands))
    out = {}
    for k in strata:
        if strata[k]:
            out[k] = {"n": len(strata[k]),
                      "top1": round(float(np.mean(strata[k])), 3),
                      "chance": round(float(np.mean(chances[k])), 3)}
    out["median_err"] = (round(float(np.median(errs)), 3)
                         if errs else None)
    return out


def main() -> int:
    import torch
    from harness import pick_4090
    from atlas2 import load_atlas2, localizer_nodes
    from place_head import PlaceHead
    from evs import transits_of, capture_reads, transit_obs
    from point_distill import CLASSES

    t0 = time.time()
    device = pick_4090()
    gates = json.loads((REPO / "runs" / "phase1b" /
                        "rebuild-gates.json").read_text())
    th = gates["thresholds"]
    atlas, _e, adj_sets = load_atlas2(
        (th["theta_loc"], th["theta_new"], th["tau"]))
    adj = {k: tuple(v) for k, v in adj_sets.items()}
    node_ids = sorted(atlas.nodes)
    ck = torch.load(REPO / "runs" / "phase1b" / "place-head-v2.pt",
                    map_location=device, weights_only=False)
    model = PlaceHead(in_dim=ck["in_dim"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    K = len(CLASSES)

    # capture items (both boots) via the v1 pipeline
    cap_items = []
    for boot in ("s0g0", "s1g0"):
        reads = capture_reads(boot, device)
        claims = localizer_nodes(boot, atlas, adj, model, device)
        capd = np.load(P1C / "capture" / f"cap-cap-{boot}.npz")
        feat = capd["feat"]
        walk_cap = (capd["chunk"] >= 0) & (capd["chunk"] <= 15)
        for (a, b, w0, w1) in transits_of(claims):
            v = view_of(feat, w0, w1, walk=walk_cap)
            if v is not None:
                cap_items.append(((a, b), v))
    # vmhop items per boot npz
    vm_items = {}
    for f in sorted((P1C / "vmhop-collect").glob("vm-*.npz")):
        boot = f.stem.split("-", 1)[1]
        trs, feat, walk = npz_transits(f, node_ids)
        items = []
        for (a, b, w0, w1) in trs:
            v = view_of(feat, w0, w1, walk=walk)
            if v is not None:
                items.append(((a, b), v))
        vm_items[boot] = items
        print(f"vmhop {boot}: {len(items)} transits", flush=True)
    print(f"capture: {len(cap_items)} transits", flush=True)

    boots = sorted(vm_items)
    report = {"module": "evs-mint2",
              "date": time.strftime("%Y-%m-%d"), "folds": {},
              "bars": {"V1_top1": 0.35, "V1_vs_chance": 2.0,
                       "V2_err": 0.25}}
    for hold in boots:
        mint_items = cap_items + [x for b in boots if b != hold
                                  for x in vm_items[b]]
        sig = mint_views(mint_items)
        report["folds"][f"hold-{hold}"] = validate(
            sig, vm_items[hold])
    # pooled verdict on the multi-shot stratum
    pool_n = pool_hit = pool_ch = 0.0
    for f in report["folds"].values():
        m = f.get("multi")
        if m:
            pool_n += m["n"]
            pool_hit += m["top1"] * m["n"]
            pool_ch += m["chance"] * m["n"]
    if pool_n:
        top1 = pool_hit / pool_n
        chance = pool_ch / pool_n
        report["pooled_multi"] = {
            "n": int(pool_n), "top1": round(top1, 3),
            "chance": round(chance, 3),
            "V1": bool(top1 >= 0.35 and top1 >= 2 * chance)}
    # final signatures: EVERYTHING pooled
    all_items = cap_items + [x for b in boots for x in vm_items[b]]
    sig_all = mint_views(all_items)
    if (OUT / "evs.json").exists() and \
            not (OUT / "evs-v1.json").exists():
        shutil.copy(OUT / "evs.json", OUT / "evs-v1.json")
    out_json = {}
    for (a, b), v in sig_all.items():
        out_json[f"{a}>{b}"] = {"tail|view": {
            "view": v["view"].tolist(), "n": v["n"]}}
    (OUT / "evs.json").write_text(json.dumps(out_json),
                                  encoding="ascii")
    report["n_edges"] = len(sig_all)
    report["n_multi_edges"] = sum(1 for v in sig_all.values()
                                  if v["n"] >= 2)
    report["wall_s"] = round(time.time() - t0, 1)
    (OUT / "evs2-validation.json").write_text(
        json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
