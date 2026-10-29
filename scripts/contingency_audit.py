import argparse
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from couch.agent.squirrel import GRID, K, kl, load, onehot, tokens
from couch.agent.surgery import auc
from landings import telemetry

BURN, KS, TAIL, TOP = 16, (3, 6, 10), 5, 30
KM = max(KS)
ID = {m.group(1): int(m.group(2), 16) & 0x1FF for m in (re.match(r"#define (ACT_\w+)\s+(0x[0-9A-Fa-f]+)\s*//", x) for x in open(ROOT / "extern/sm64-port/include/sm64.h")) if m}
NAMES = {v: k for k, v in ID.items()}
assert len(NAMES) == len(ID), "action ids are not unique"
ids = lambda *names: [ID["ACT_" + x] for x in names]
SUB = {"pick_throw": ids("PICKING_UP", "DIVE_PICKING_UP", "PICKING_UP_BOWSER", "THROWING", "HEAVY_THROW", "AIR_THROW", "RELEASING_BOWSER"),
       "ground_pound": ids("GROUND_POUND_LAND"), "dialog": ids("READING_AUTOMATIC_DIALOG", "READING_NPC_DIALOG", "READING_SIGN", "WAITING_FOR_DIALOG"),
       "door": ids("PULLING_DOOR", "PUSHING_DOOR", "UNLOCKING_KEY_DOOR", "UNLOCKING_STAR_DOOR", "ENTERING_STAR_DOOR")}
B_ATTACK, POUND_AIR = ids("MOVE_PUNCHING", "JUMP_KICK", "DIVE", "SLIDE_KICK"), ids("GROUND_POUND")
CLASSES = ("interaction", "punch_kick", "jump_only", "other")
BAR = ("PASS iff AUC(C, interaction vs jump_only | gated, k=6) >= 0.75 with >= 100 interaction windows, the shuffled control AUC(C_shuf, same split) is within 0.45-0.60, "
       "and AUC(C, camera-touched vs not | all k=6 candidates) is within 0.40-0.65 (runs/contingency_audit_20261029/prereg.md, written before any score)")


def member(path, name):
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(name + ".npy")
    if info.compress_type != zipfile.ZIP_STORED:
        raise SystemExit(f"{name}.npy is compressed; this reader maps only np.savez members")
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        head = fh.read(30)
        fh.seek(info.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little"))
        v = np.lib.format.read_magic(fh)
        shape, fortran, dtype = getattr(np.lib.format, f"read_array_header_{v[0]}_{v[1]}")(fh)
        return np.memmap(path, dtype, "r", fh.tell(), shape, "F" if fortran else "C")


def csum(m):
    return np.concatenate([np.zeros((1,) + m.shape[1:], np.int32), np.cumsum(m, 0, dtype=np.int32)])


def span(cs, i0, lo, hi):
    return (cs[i0 + hi + 1] - cs[i0 + lo]) > 0


@torch.no_grad()
def imagine(ag, h0, p0, arms, tgt, ks, M):
    S, B, L = arms.shape[:3]
    D = ag.rssm.deter
    z = ag.rssm.sample(p0[None].expand(M, -1, -1, -1), torch.rand(M, B, 32, 1, device=ag.dev))
    z = z[None].expand(S, -1, -1, -1).reshape(S * M * B, -1)
    h = h0[None, None].expand(S, M, -1, -1).reshape(S * M * B, D)
    A = onehot(arms)[:, None].expand(-1, M, -1, -1, -1).reshape(S * M * B, L, -1)
    out = {}
    for s in range(max(ks)):
        h = ag.rssm.step(h, z, A[:, s])
        p = ag.rssm.prior(h)
        z = ag.rssm.sample(p, torch.rand(M * B, 32, 1, device=ag.dev).repeat(S, 1, 1))
        if s + 1 in ks:
            pred = ag.dec(torch.cat([h, z], -1)).float().reshape(S, M, B, *GRID, K)
            e = torch.stack([((pred[j] - tgt[s + 1][None]) ** 2).sum(-1).mean(0) / K for j in range(S)]).flatten(2)
            P = p.reshape(S, M, B, 32, 32)
            out[s + 1] = (e, kl(P[0], P[1]).mean(0), kl(P[2], P[1]).mean(0) if S > 2 else None)
    return out


def body_ci(v, pos, neg, body, n, rng, B=2000):
    negs = [np.sort(v[neg & (body == j)]) for j in range(n)]
    U, npos = np.zeros((n, n)), np.zeros(n)
    for i in range(n):
        p = v[pos & (body == i)]
        npos[i] = len(p)
        for j, q in enumerate(negs):
            lo, hi = np.searchsorted(q, p, "left"), np.searchsorted(q, p, "right")
            U[i, j] = lo.sum() + 0.5 * (hi - lo).sum()
    nneg = np.array([len(q) for q in negs], float)
    W = rng.multinomial(n, np.full(n, 1.0 / n), B).astype(float)
    with np.errstate(all="ignore"):
        a = np.einsum("bi,ij,bj->b", W, U, W) / ((W @ npos) * (W @ nneg))
    return [round(float(x), 4) for x in np.nanpercentile(a, [5, 95])]


def matched(v, pos, neg, strata):
    num = den = 0.0
    for s in np.unique(strata[pos | neg]):
        p, q = pos & (strata == s), neg & (strata == s)
        if p.any() and q.any():
            w = float(p.sum()) * float(q.sum())
            num, den = num + auc(v[p], v[q]) * w, den + w
    return round(num / den, 4) if den else None


def main():
    ap = argparse.ArgumentParser(description="offline audit of a contingency sense on the frozen world model: imagined futures under the executed pads vs the same pads with A/B/Z released, "
                                             "scored against the observed future; the evaluator's telemetry labels interactions (evaluation only, never an input)")
    ap.add_argument("--learn", default=str(ROOT / "runs/lab/Q3-squirrel-practice5/20261028-160825/learn"))
    ap.add_argument("--out", default=str(ROOT / "runs/contingency_audit_20261029"))
    ap.add_argument("--n", type=int, default=0, help="windows drawn uniformly from all valid k=10 candidates; 0 = all of them")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:1")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    rng = np.random.default_rng(a.seed)
    t_start = time.time()
    rp = Path(a.learn) / "learner_replay.npz"
    with np.load(rp) as z:
        f, pad, tR = z["f"], z["a"], int(z["t"])
    X = member(rp, "x")
    c, n = f.shape
    act = telemetry(a.learn)["action"].astype(np.int64)
    off, base = tR - len(act), tR - c
    rows = np.arange(base, tR)
    if rows[0] - off - 1 < 0:
        raise SystemExit("replay rows reach before the telemetry")
    P, Fs, tel = pad[rows % c], f[rows % c], act[rows - off - 1]
    idn, grp = tel & 0x1FF, tel & 0x1C0
    sub = {k: np.isin(idn, v) for k, v in SUB.items()}
    inter = np.any(list(sub.values()), 0)
    attack = ((grp == 0x180) & ~sub["pick_throw"]) | np.isin(idn, B_ATTACK)
    cs = {"f": csum(Fs), "abz": csum(P[..., 1:4].any(-1)), "cam": csum(P[..., 4:8].any(-1)), "inter": csum(inter), "attack": csum(attack), "air": csum(grp == 0x080),
          "pound": csum(np.isin(idn, POUND_AIR))} | {k: csum(v) for k, v in sub.items()} | {b: csum(P[..., j]) for j, b in ((1, "A"), (2, "B"), (3, "Z"))}
    i0 = np.arange(BURN - 1, c - KM - TAIL)
    valid = ~span(cs["f"], i0, -(BURN - 2), KM + TAIL)
    win = {}
    for k in KS:
        w = {"cand": span(cs["abz"], i0, 1, k), "cam": span(cs["cam"], i0, -2, k), "inter": span(cs["inter"], i0, 1, k + TAIL), "attack": span(cs["attack"], i0, 1, k + TAIL),
             "air": span(cs["air"], i0, 1, k + TAIL), "pound": span(cs["pound"], i0, 1, k + TAIL), "onset": span(cs["inter"], i0, 1, k + TAIL) & ~inter[i0],
             "press": sum(span(cs[b], i0, 1, k).astype(np.int8) << j for j, b in enumerate("ABZ"))}
        w |= {s: span(cs[s], i0, 1, k + TAIL) for s in SUB}
        w["label"] = np.select([w["inter"], w["attack"], w["air"] & ~w["pound"]], [0, 1, 2], 3).astype(np.int8)
        win[k] = w
    pop = np.argwhere(valid & win[KM]["cand"])
    take = np.sort(rng.choice(len(pop), a.n, replace=False)) if 0 < a.n < len(pop) else np.arange(len(pop))
    wi, wb = pop[take, 0], pop[take, 1]
    N = len(wi)
    bh = c * n / 36000
    census = {}
    for k in KS:
        m = valid & win[k]["cand"]
        census[k] = {"valid_windows": int(valid.sum()), "candidates": int(m.sum()), "camera_touched_share": round(float(win[k]["cam"][m].mean()), 4),
                     "labels_all": {nm: int((win[k]["label"][m] == j).sum()) for j, nm in enumerate(CLASSES)},
                     "labels_gated": {nm: int((win[k]["label"][m & ~win[k]["cam"]] == j).sum()) for j, nm in enumerate(CLASSES)},
                     "interaction_windows_per_body_hour": {"all": round(float((m & win[k]["inter"]).sum()) / bh, 1), "gated": round(float((m & win[k]["inter"] & ~win[k]["cam"]).sum()) / bh, 1),
                                                           "ground_pound_gated": round(float((m & win[k]["ground_pound"] & ~win[k]["cam"]).sum()) / bh, 1)}}
    on = lambda m: (m[1:] & ~m[:-1]).sum()
    supply = {"body_hours": round(bh, 2), "onsets_per_body_hour": {s: round(float(on(v)) / bh, 2) for s, v in sub.items()} | {"interaction": round(float(on(inter)) / bh, 2),
              "punch_kick": round(float(on(attack)) / bh, 2)}, "windows": census}
    print(json.dumps({"phase": "labels", "rows": c, "bodies": n, "off": off, "population": len(pop), "sampled": N, "seconds": round(time.time() - t_start, 1)} | supply), flush=True)
    ag = load(a.learn + "/learner.pt", n, a.device, learn=False)
    ag.eval()
    torch.manual_seed(a.seed)
    res = {k: {m: np.zeros(N, np.float32) for m in ("C", "KL", "loc", "net", "surprise", "change", "C_shuf", "C_shuf_literal", "KL_shuf")} for k in KS}
    keep_d, t_io, t_gpu, t0 = {}, 0.0, 0.0, time.time()
    for s0 in range(0, N, a.batch):
        tb = time.time()
        bi, bb = wi[s0:s0 + a.batch], wb[s0:s0 + a.batch]
        B = len(bi)
        rr = i0[bi][:, None]
        x = np.asarray(X[(base + rr + np.arange(-BURN + 1, 1)) % c, bb[:, None]])
        xt = np.asarray(X[(base + rr + np.array(KS)) % c, bb[:, None]])
        pads = P[rr + np.arange(-BURN + 1, KM + 1), bb[:, None]]
        fb = Fs[rr + np.arange(-BURN + 1, 1), bb[:, None]]
        torch.cuda.synchronize()
        tg = time.time()
        t_io += tg - tb
        x, xt = torch.as_tensor(x, device=dev), torch.as_tensor(xt, device=dev)
        pads, fb = torch.as_tensor(pads, device=dev), torch.as_tensor(fb, device=dev)
        real = pads[:, BURN:]
        null = real.clone()
        null[..., 1:4] = 0
        pool = np.flatnonzero(pads[:, BURN:BURN + 3, 1:4].any(-1).any(-1).cpu().numpy())
        d = pool[rng.integers(len(pool), size=B)]
        same = d == np.arange(B)
        d[same] = pool[(np.searchsorted(pool, d[same]) + 1) % len(pool)]
        shuf = real.clone()
        shuf[..., 1:4] = real[torch.as_tensor(d, device=dev), :, 1:4]
        tgt = {k: tokens(xt[:, j]) for j, k in enumerate(KS)}
        with torch.no_grad(), ag.amp():
            h, _, post, _ = ag.observe_seq(x, onehot(pads[:, :BURN]), fb)
            o = imagine(ag, h[:, -1].float(), post[:, -1].float(), torch.stack([real, null, shuf]), tgt, KS, a.m)
        here = tokens(x[:, -1])
        for k, (e, kl_rn, kl_sn) in o.items():
            Dm = e[1] - e[0]
            pos = Dm.clamp(min=0)
            C = pos.sum(1)
            r = res[k]
            sl = slice(s0, s0 + B)
            r["C"][sl], r["KL"][sl], r["net"][sl] = C.cpu().numpy(), kl_rn.float().cpu().numpy(), Dm.sum(1).cpu().numpy()
            r["loc"][sl] = (pos.topk(TOP, 1).values.sum(1) / C.clamp(min=1e-12)).cpu().numpy()
            r["surprise"][sl], r["change"][sl] = e[0].sum(1).cpu().numpy(), (((tgt[k] - here) ** 2).sum((-3, -2, -1)) / K).cpu().numpy()
            r["C_shuf"][sl], r["C_shuf_literal"][sl] = (e[1] - e[2]).clamp(min=0).sum(1).cpu().numpy(), (e[2] - e[0]).clamp(min=0).sum(1).cpu().numpy()
            r["KL_shuf"][sl] = kl_sn.float().cpu().numpy()
            if k == 6 and not keep_d:
                lab = win[6]["label"][bi, bb]
                j = int(np.flatnonzero(lab == 0)[0]) if (lab == 0).any() else 0
                keep_d = {"j": s0 + j, "D": Dm[j].reshape(GRID).cpu().numpy(), "real": real[j, :6].cpu().numpy(), "null": null[j, :6].cpu().numpy(), "shuf": shuf[j, :6].cpu().numpy()}
        torch.cuda.synchronize()
        t_gpu += time.time() - tg
        if (s0 // a.batch) % 50 == 0:
            print(json.dumps({"phase": "sense", "done": s0 + B, "of": N, "seconds": round(time.time() - t0, 1)}), flush=True)
    wall = time.time() - t0
    speed = {"windows": N, "seconds": round(wall, 1), "windows_per_s": round(N / wall, 1), "io_s": round(t_io, 1), "gpu_s": round(t_gpu, 1),
             "offline_config": f"burn-in {BURN} + 3 arms x M={a.m} x {KM} steps, decodes at k={KS}, batch {a.batch}"}
    xb = torch.as_tensor(np.asarray(X[(base + i0[wi[:320]][:, None] + np.arange(-BURN + 1, 1)) % c, wb[:320, None]]), device=dev)
    pb = torch.as_tensor(P[i0[wi[:320]][:, None] + np.arange(-BURN + 1, KM + 1), wb[:320, None]], device=dev)
    fb = torch.as_tensor(Fs[i0[wi[:320]][:, None] + np.arange(-BURN + 1, 1), wb[:320, None]], device=dev)
    with torch.no_grad(), ag.amp():
        h, _, post, _ = ag.observe_seq(xb, onehot(pb[:, :BURN]), fb)
    h0, p0 = h[:, -1].float(), post[:, -1].float()
    tg6 = {6: tokens(xb[:, -1])}
    for B in (32, 320):
        nul = pb[:B, BURN:BURN + 6].clone()
        nul[..., 1:4] = 0
        arms = torch.stack([pb[:B, BURN:BURN + 6], nul])
        with torch.no_grad(), ag.amp():
            for rep in range(23):
                if rep == 3:
                    torch.cuda.synchronize()
                    tl = time.time()
                imagine(ag, h0[:B], p0[:B], arms, {6: tg6[6][:B]}, (6,), a.m)
            torch.cuda.synchronize()
        ms = (time.time() - tl) / 20 * 1000
        speed[f"live_like_batch{B}"] = {"ms_per_call": round(ms, 2), "windows_per_s": round(B / ms * 1000, 1), "config": f"2 arms (real, null) x M={a.m} x 6 steps, one decode, posterior given (no burn-in)"}
    speed["live_need"] = "32 bodies x 10 Hz = 320 windows/s if computed every tick"
    lab = {k: win[k]["label"][wi, wb] for k in KS}
    cam = {k: win[k]["cam"][wi, wb] for k in KS}
    cand = {k: win[k]["cand"][wi, wb] for k in KS}
    report = {"bar": BAR, "prereg": str(out / "prereg.md"), "data": {"learn": a.learn, "rows": c, "bodies": n, "t": tR, "telemetry_ticks": len(act), "off": off,
              "row_to_telemetry": "frame x[R] shows telemetry[R - off - 1]; pad a[R] is the pad executed before x[R]", "population_k10_candidates": len(pop), "sampled": N},
              "supply": supply, "throughput": speed, "k": {}}
    for k in KS:
        r = res[k]
        ok = cand[k]
        base_sets = {"gated": ok & ~cam[k], "camera_touched": ok & cam[k], "all": ok}
        kr = {"n": {nm: {cl: int((lab[k][m] == j).sum()) for j, cl in enumerate(CLASSES)} for nm, m in base_sets.items()}, "camera_vs_not": {}, "means": {}, "splits": {}}
        for met in ("C", "KL", "loc", "net", "surprise", "change", "C_shuf"):
            kr["camera_vs_not"][met] = auc(r[met][ok & cam[k]], r[met][ok & ~cam[k]])
        r["C_rel"] = r["C"] / np.maximum(r["surprise"] + r["net"], 1e-9)
        for nm, m in base_sets.items():
            kr["means"][nm] = {cl: {met: round(float(r[met][m & (lab[k] == j)].mean()), 5) if (m & (lab[k] == j)).any() else None for met in ("C", "KL", "loc", "net", "C_shuf", "C_rel")} for j, cl in enumerate(CLASSES)}
            jump, other = m & (lab[k] == 2), m & (lab[k] == 3)
            pairs = {"interaction_vs_jump_only": (m & (lab[k] == 0), jump), "punch_kick_vs_jump_only": (m & (lab[k] == 1), jump),
                     "interaction_onset_vs_jump_only": (m & (lab[k] == 0) & win[k]["onset"][wi, wb], jump)}
            pairs |= {f"interaction_{s}_vs_jump_only": (m & (lab[k] == 0) & win[k][s][wi, wb], jump) for s in SUB}
            pairs |= {"jump_only_vs_other": (jump, other), "punch_kick_vs_other": (m & (lab[k] == 1), other)}
            for pn, (pos, neg) in pairs.items():
                row = {"n_pos": int(pos.sum()), "n_neg": int(neg.sum()), "bodies_pos": int(len(np.unique(wb[pos])))}
                row |= {met: auc(r[met][pos], r[met][neg]) for met in ("C", "KL", "loc", "net", "surprise", "change", "C_shuf", "C_shuf_literal", "KL_shuf", "C_rel")}
                row["C_press_matched"] = matched(r["C"], pos, neg, win[k]["press"][wi, wb])
                if pn in ("interaction_vs_jump_only", "interaction_ground_pound_vs_jump_only") and nm == "gated" and k == 6 and pos.any() and neg.any():
                    row["C_ci90_body"] = body_ci(r["C"], pos, neg, wb, n, rng)
                    row["C_shuf_ci90_body"] = body_ci(r["C_shuf"], pos, neg, wb, n, rng)
                kr["splits"][f"{nm}:{pn}"] = row
        report["k"][str(k)] = kr
    g = report["k"]["6"]["splits"]["gated:interaction_vs_jump_only"]
    camv = report["k"]["6"]["camera_vs_not"]["C"]
    rules = {"interaction_auc>=0.75": bool(g["C"] is not None and g["C"] >= 0.75), "interaction_windows>=100": g["n_pos"] >= 100,
             "shuffled_in_0.45-0.60": bool(g["C_shuf"] is not None and 0.45 <= g["C_shuf"] <= 0.60), "camera_in_0.40-0.65": bool(camv is not None and 0.40 <= camv <= 0.65)}
    report["rules"], report["pass"] = rules, all(rules.values())
    if keep_d:
        j = keep_d["j"]
        r0 = int(base + i0[wi[j]])
        tt = r0 - off - 1
        report["trace"] = {"window": j, "body": int(wb[j]), "r0": r0, "slot": r0 % c, "telemetry_t0": tt, "label_k6": CLASSES[int(lab[6][j])],
                           "burn_rows": [r0 - BURN + 1, r0], "target_row": r0 + 6,
                           "pads_real_k6 [stick,A,B,Z,CL,CR,CU,CD]": keep_d["real"].tolist(), "pads_null_k6": keep_d["null"].tolist(), "pads_shuf_k6": keep_d["shuf"].tolist(),
                           "telemetry_states_rows_r0..r0+11": [NAMES.get(int(x) & 0x1FF, hex(int(x))) for x in act[tt:tt + 12, wb[j]]],
                           "C": float(res[6]["C"][j]), "KL": float(res[6]["KL"][j]), "loc": float(res[6]["loc"][j]), "C_shuf": float(res[6]["C_shuf"][j]),
                           "D_top_cells [row, col, D]": [[int(q // GRID[1]), int(q % GRID[1]), round(float(keep_d["D"].flat[q]), 4)] for q in np.argsort(-keep_d["D"].ravel())[:5]],
                           "D_sum_pos": round(float(np.clip(keep_d["D"], 0, None).sum()), 4), "D_sum_neg": round(float(np.clip(keep_d["D"], None, 0).sum()), 4)}
    report["seconds_total"] = round(time.time() - t_start, 1)
    np.savez(out / "windows.npz", body=wb, row=base + i0[wi], **{f"k{k}_{m}": v for k in KS for m, v in res[k].items()},
             **{f"k{k}_label": lab[k] for k in KS}, **{f"k{k}_cam": cam[k] for k in KS}, **{f"k{k}_cand": cand[k] for k in KS})
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"pass": report["pass"], "rules": rules, "gated_k6": g, "camera_vs_not_k6": camv, "throughput": speed}), flush=True)


if __name__ == "__main__":
    main()
