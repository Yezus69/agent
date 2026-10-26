import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent import land
from couch.agent.motor import Chunks, Dyn, Flow, Labels, Planner, decode, onehot, unjpeg
from couch.agent.play import TRACE
from couch.agent.policy import grow

H, K, LO, MID, BLOCK, DRAWS, BATCH, GAP = 20, 40, 10, 30, 400, 63, 256, 26
FACT = [25] + [2] * 8
LAB = Path("/home/yezus/agent/runs/lab")
PARENT = LAB / "Q2-C0f-trace/20261025-232251/parent.pt"
STORES = {"Q2-C0d-sol/20261025-230143/a": 31001, "Q2-C0d-sol/20261025-230143/b": 31002, "Q2-C0f-trace/20261025-232251/learn": 33001,
          "Q2-C1-trace/20261026-012759/learn": 35001, "Q2-C1-trace/20261026-012759/control": 35001,
          "Q2-C1-learn/20261026-015449/learn": 35001, "Q2-C1-learn/20261026-015449/control": 35001}
ARMS = (("learn", 0), ("learn", 1), ("twin", 0), ("shift", 0))
WIN = ("t", "body", "pre", "a", "e", "store", "run", "nxt", "part", "h0", "f0", "ex", "dr", "sw", "pred")
PAIR = ("w", "k", "y", "g", "patch")


def say(row):
    print(json.dumps(row), flush=True)


def sha(x):
    return hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()[:12]


def part(i):
    return 2 if i % 4 == 3 else 1 if i % 8 == 2 else 0


def load(run):
    S = Path(run) / "store"
    n = json.load(open(S / "meta.json"))["n"]
    R = min([(S / f).stat().st_size // (n * b) for f, b in (("tok.bin", 19200), ("pad.bin", 9), ("foot.bin", 10), ("meter.bin", 1), ("flag.bin", 1))] + [(Path(run) / "trace.bin").stat().st_size // (n * TRACE.itemsize)])
    pad = np.fromfile(S / "pad.bin", np.int8, R * n * 9).reshape(R, n, 9).astype(np.int64)
    foot = np.nan_to_num(np.fromfile(S / "foot.bin", np.float16, R * n * 5).reshape(R, n, 5).astype(np.float32))
    dark = np.fromfile(S / "meter.bin", np.uint8, R * n).reshape(R, n) == 255
    flag = np.fromfile(S / "flag.bin", np.uint8, R * n).reshape(R, n)
    src = np.fromfile(Path(run) / "trace.bin", TRACE, R * n).reshape(R, n)["src"]
    return n, R, pad, foot, dark, flag, src, np.memmap(S / "tok.bin", np.int8, "r", shape=(R, n, 15, 20, 64))


def stream(n, R, seed):
    c = Chunks(n, FACT, seed)
    first, c.rng, pads, starts, S = c.cur, np.random.default_rng(seed), [], [], max(2, BLOCK // c.lo + 1)
    while len(pads) * BLOCK < R:
        if len(pads) == 1:
            c.rng.integers(2 ** 31)
        st = c.rng.bit_generator.state
        d = np.round(np.exp(c.rng.uniform(math.log(c.lo), math.log(c.hi), (n, S)))).astype(int)
        c.rng.bit_generator.state = st
        pads.append(c.seq(n, BLOCK))
        m = np.zeros((n, BLOCK + 1), bool)
        m[np.arange(n)[:, None], np.minimum(np.cumsum(d, 1) - d, BLOCK)] = True
        starts.append(m[:, :BLOCK])
    assert (pads[0] == first).all()
    return np.concatenate(pads, 1).transpose(1, 0, 2)[:R], np.concatenate(starts, 1).T[:R]


def windows(pad, src, dark, seed, bodies):
    R, n = src.shape
    s, start = stream(n, R, seed)
    idle = np.zeros((R, n), bool)
    idle[1:] = src[:-1] == 3
    rnd = idle.copy()
    rnd[1:] &= (pad[1:] == s[:-1]).all(-1)
    cs, cr = (np.r_[np.zeros((1, n), int), np.cumsum(x, 0)] for x in (rnd & ~dark, rnd))
    t = np.arange(GAP, R - K)
    whole, clean = cs[t + H] - cs[t] == H, cr[t] - cr[t - GAP] == 0
    nxt = np.minimum.accumulate(np.where(start, np.arange(R)[:, None], R)[::-1], 0)[::-1]
    q = nxt[t - 1]
    pre = np.where(clean, 0, np.minimum(q - (t - 1)[:, None], H))
    ok = whole & (pre < H)
    ok[:, [i for i in range(n) if i not in bodies]] = False
    tt, ii = np.nonzero(ok)
    o = np.lexsort((t[tt], ii))
    tt, ii, b = tt[o], ii[o], [x for x in bodies if x < n]
    cl, a = clean[tt, ii], np.where(clean[tt, ii], (t[tt] - 1) % BLOCK, 0)
    return t[tt], ii, pre[tt, ii], a, np.where(cl, BLOCK, BLOCK - q[tt, ii] % BLOCK), {"stream_match": round(float(rnd[idle].mean()), 5) if idle.any() else 0.0, "whole_random_windows": int(whole[:, b].sum()),
                                                                                       "clean_history_windows": int((whole & clean)[:, b].sum()), "whole_segment_windows_dropped": int((whole & (pre >= H))[:, b].sum())}


def draws(gen, ex, pre, a, e, k, dev, rows=64):
    out, j = [], torch.arange(H, device=dev)
    for s in range(0, len(pre), rows):
        p, aa, ee = (torch.as_tensor(np.asarray(v[s:s + rows]), device=dev).long() for v in (pre, a, e))
        h = min(BLOCK, int(aa.max()) + H)
        x = torch.cat([gen.gseq(len(p), k, dev, h), gen.gseq(len(p), k, dev, H)], 2)
        i = aa[:, None] + (j[None] - p[:, None]).clamp_min(0)
        i = torch.where(i < ee[:, None], i, h + i - ee[:, None])
        d = x.gather(2, i[:, None, :, None].expand(-1, k, -1, x.shape[-1]))
        fix = torch.as_tensor(np.asarray(ex[s:s + rows]), device=dev).long()[:, None].expand(-1, k, -1, -1)
        out.append(torch.where((j[None] < p[:, None])[:, None, :, None], fix, d))
    return torch.cat(out)


@torch.no_grad()
def label(flow, U, ix, foot, pad, cut, dev, B=256):
    y = np.full((len(ix), K, 2), np.nan, np.float32)
    for a in range(0, len(ix), B):
        fr = torch.from_numpy(U[ix[a:a + B]]).to(dev)
        ft, pd, ct = (torch.from_numpy(np.ascontiguousarray(x[a:a + B])).to(dev) for x in (foot, pad, cut))
        L = Labels(len(fr), FACT, dev, ring=K + 8, k=K)
        for j in range(K + 1):
            L.step(flow, fr[:, j:j + 3], pd[:, j:j + 2], ft[:, j + 2], pd[:, j + 2], ct[:, j + 2])
        y[a:a + B] = L.y[0].cpu().numpy()
    return y


def patches(tok, w, g):
    u = np.clip(np.round((g[:, 0] - 8) / 16), 0, 19).astype(int)
    v = np.clip(np.round((g[:, 1] - 8) / 16), 0, 14).astype(int)
    p, r = np.pad(tok, ((0, 0), (1, 1), (1, 1), (0, 0))), np.arange(3)
    return p[w[:, None, None], (v[:, None] + r)[:, :, None], (u[:, None] + r)[:, None, :]]


@torch.no_grad()
def states(dyn, U, ix, foot, pad, ex, spec, gen, dev, B=128):
    h0, pred, dr = [], [], []
    for a in range(0, len(ix), B):
        tok3 = torch.from_numpy(U[ix[a:a + B, 0:3]]).to(dev)
        prev, foot3 = torch.from_numpy(pad[a:a + B, 0:2]).to(dev), torch.from_numpy(foot[a:a + B, 0:3]).to(dev)
        d = draws(gen, ex[a:a + B], *(v[a:a + B] for v in spec), DRAWS, dev)
        futs = torch.cat([torch.from_numpy(ex[a:a + B]).to(dev)[:, None], d], 1)
        pred.append(dyn.rollout(tok3, prev, foot3, futs).float().cpu())
        h0.append(dyn.last[1].float().cpu())
        dr.append(d.to(torch.int8).cpu())
    return torch.cat(h0).numpy(), torch.cat(pred).numpy(), torch.cat(dr).numpy()


def extract(name, seed, bodies, dyn, flow, dev, gens):
    n, R, pad, foot, dark, flag, src, tok = load(LAB / name)
    t, i, pre, a, e, c = windows(pad, src, dark, seed, bodies)
    c = {"store": name, "seed": seed, "body_h": round(R * len([b for b in bodies if b < n]) / 36000, 2)} | c | {"windows": int(len(t))}
    if not len(t):
        return None, c
    span = t[:, None] + np.arange(-2, K + 1)
    flat = span * n + i[:, None]
    need = np.unique(flat)
    U = np.asarray(tok[need // n, need % n])
    ix = np.searchsorted(need, flat)
    P, Ft = pad[span, i[:, None]], foot[span, i[:, None]]
    cut = dark[span, i[:, None]] | (flag[span, i[:, None]] > 0)
    y = label(flow, U, ix, Ft, P, cut, dev)
    ex = P[:, 2:2 + H]
    h0, pred, dr = states(dyn, U, ix, Ft, P, ex, (pre, a, e), gens[0], dev)
    sw = draws(gens[1], ex, pre, a, e, 1, dev)[:, 0].to(torch.int8).cpu().numpy()
    f0 = Ft[:, 2]
    stand = (f0[:, None, 2] >= 0.5) & (Ft[:, 3:, 2] >= 0.5) & (Ft[:, 3:, 3] >= 0.5) & ~(np.cumsum(cut[:, 3:], 1) > 0)
    g = f0[:, None, :2] + y
    seen = np.isfinite(y).all(-1) & (g[..., 0] >= 0) & (g[..., 0] < 320) & (g[..., 1] >= 0) & (g[..., 1] < 240)
    want = stand & (np.arange(1, K + 1) >= LO)
    w, kk = np.nonzero(want & seen)
    key = i * 10 ** 9 + t
    nx = np.searchsorted(key, key + H)
    nxt = np.where((nx < len(t)) & (i[np.minimum(nx, len(t) - 1)] == i), nx, -1)
    run = np.cumsum(np.r_[True, (i[1:] != i[:-1]) | (t[1:] - t[:-1] > H)])
    k1 = kk + 1
    ns = f0[w, 3] < 0.5
    c |= {"runs": int(run[-1]), "start_visible": int((f0[:, 2] >= 0.5).sum()), "standing_again": int(want.sum()), "dropped_not_visible": round(1 - len(w) / max(want.sum(), 1), 4),
          "pairs": int(len(w)), "pairs_1_3s": int(((k1 >= LO) & (k1 <= MID)).sum()), "windows_with_pairs": int(len(np.unique(w))), "runs_with_pairs": int(len(np.unique(run[w]))),
          "start_not_standing_windows": int((f0[:, 3] < 0.5).sum()), "start_not_standing_pairs_1_3s": int((ns & (k1 <= MID)).sum()),
          "deaths_flagged": int(((flag[span[:, 2:], i[:, None]] & 4) > 0).any(1).sum()), "pairs_by_part": [int((np.array([part(b) for b in i[w]]) == p).sum()) for p in range(3)]}
    d = {"t": t, "body": i, "pre": pre, "a": a, "e": e, "store": np.zeros(len(t), int), "run": run, "nxt": nxt, "part": np.array([part(b) for b in i]), "h0": h0, "f0": f0, "ex": ex.astype(np.int8), "dr": dr, "sw": sw, "pred": pred,
         "w": w, "k": k1, "y": y[w, kk], "g": g[w, kk], "patch": patches(U[ix[:, 2]], w, g[w, kk])}
    return d, c


def merge(parts):
    D, base = {}, 0
    for s, d in enumerate(parts):
        d = dict(d, store=np.full(len(d["t"]), s), run=d["run"] + s * 10 ** 6, nxt=np.where(d["nxt"] >= 0, d["nxt"] + base, -1), w=d["w"] + base)
        for k in WIN + PAIR:
            D.setdefault(k, []).append(d[k])
        base += len(d["t"])
    return {k: np.concatenate(v) for k, v in D.items()}


def models(dev):
    sd = torch.load(PARENT, map_location="cpu", weights_only=False)
    dyn, flow = Dyn(FACT).to(dev).eval(), Flow(FACT).to(dev).eval()
    dyn.load_state_dict(grow(dyn.state_dict(), sd["dyn"]), strict=False)
    flow.load_state_dict(sd["flow"])
    return dyn, flow


class Critic(nn.Module):
    def __init__(self, w=256, d=64, hid=192, see=16):
        super().__init__()
        self.phi = nn.Sequential(nn.Dropout(0.2), nn.Linear(3 * w + H * sum(FACT), hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, d))
        self.see = nn.Sequential(nn.Dropout(0.5), nn.Linear(9 * 64, see), nn.GELU())
        self.psi = nn.Sequential(nn.Linear(see + 2, 128), nn.GELU(), nn.Linear(128, d))

    def goal(self, patch, y):
        return self.psi(torch.cat([self.see(decode(patch).flatten(1)), y / 32], 1))

    def forward(self, z, patch, y):
        return (self.phi(z) * self.goal(patch, y)[:, None]).sum(-1)


@torch.no_grad()
def features(dyn, h0, futs):
    return torch.cat([land.pooled(dyn, h0, futs), onehot(futs, dyn.factors).flatten(-2)], -1)


def pick(D, mode, w):
    c = D["nxt"][w] if mode == "shift" else w
    return c, D["sw"][c] if mode == "twin" else D["ex"][c]


def gpu(x, dev):
    return torch.from_numpy(np.ascontiguousarray(x)).to(dev)


@torch.no_grad()
def logits(net, dyn, D, mode, pairs, dev, B=64):
    ws, inv = np.unique(D["w"][pairs], return_inverse=True)
    phi = []
    for a in range(0, len(ws), B):
        wb = ws[a:a + B]
        c, first = pick(D, mode, wb)
        futs = torch.cat([gpu(first, dev).long()[:, None], gpu(D["dr"][c], dev).long()], 1)
        phi.append(net.phi(features(dyn, gpu(D["h0"][wb], dev), futs)))
    phi = torch.cat(phi)
    psi = torch.cat([net.goal(gpu(D["patch"][pairs[a:a + 4096]], dev), gpu(D["y"][pairs[a:a + 4096]], dev)) for a in range(0, len(pairs), 4096)])
    return torch.einsum("pcd,pd->pc", phi[torch.as_tensor(inv, device=dev)], psi)


def within(lg):
    return (((lg[:, 1:] < lg[:, :1]).float().sum(1) + 0.5 * (lg[:, 1:] == lg[:, :1]).float().sum(1)) / (lg.shape[1] - 1)).cpu().numpy()


def usable(D, mode, sel):
    return sel & (D["nxt"][D["w"]] >= 0) if mode == "shift" else sel


def fit(D, dyn, mode, seed, steps, every, dev, watch=None):
    torch.manual_seed(seed)
    rng, gen, net = np.random.default_rng(seed), Chunks(1, FACT, 7000 + seed), Critic().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    pw = D["part"][D["w"]]
    tr, va = np.flatnonzero(usable(D, mode, pw == 0)), np.flatnonzero(usable(D, mode, pw == 1))
    best, state, hist, walk, t0 = -1.0, None, [], {}, time.time()
    if watch is not None:
        walk["before"] = rank(net, dyn, D, mode, watch, dev)
    for s in range(steps):
        b = rng.choice(tr, min(BATCH, len(tr)))
        if s == 0 and watch is not None:
            b[0] = watch
        w = D["w"][b]
        c, first = pick(D, mode, w)
        futs = torch.cat([gpu(first, dev).long()[:, None], draws(gen, D["ex"][c], D["pre"][c], D["a"][c], D["e"][c], DRAWS, dev)], 1)
        lg = net(features(dyn, gpu(D["h0"][w], dev), futs), gpu(D["patch"][b], dev), gpu(D["y"][b], dev))
        loss = F.cross_entropy(lg, torch.zeros(len(b), dtype=torch.long, device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s == 0 and watch is not None:
            walk["update"] = {"step": 1, "batch": len(b), "batch_loss": round(loss.item(), 4), "pair_ce_in_batch": round(-lg.log_softmax(1)[0, 0].item(), 4)}
            walk["after_one_step"] = rank(net, dyn, D, mode, watch, dev)
        if (s + 1) % every == 0 or s + 1 == steps:
            a = float(within(logits(net.eval(), dyn, D, mode, va, dev)).mean()) if len(va) else 0.0
            net.train()
            hist.append({"step": s + 1, "loss": round(float(loss.detach()), 4), "val_auc": round(a, 4)})
            if a > best:
                best, state = a, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    if watch is not None:
        walk["after_training"] = rank(net, dyn, D, mode, watch, dev)
    return net, {"arm": mode, "seed": seed, "train_pairs": len(tr), "val_pairs": len(va), "best_val_auc": round(best, 4), "best_step": max(hist, key=lambda r: r["val_auc"])["step"], "curve": hist, "seconds": round(time.time() - t0, 1)}, walk


def rank(net, dyn, D, mode, p, dev):
    was = net.training
    lg = logits(net.eval(), dyn, D, mode, np.array([p]), dev)[0]
    net.train(was)
    return {"exec_logit": round(float(lg[0]), 4), "rank_of_exec_among_64": int((lg[1:] > lg[0]).sum()) + 1, "auc": round(float(within(lg[None])[0]), 4), "ce": round(float(-lg.log_softmax(0)[0]), 4)}


def ci(v, cl, B=1000, seed=0):
    u, inv = np.unique(cl, return_inverse=True)
    s, c = np.bincount(inv, v, len(u)), np.bincount(inv, None, len(u))
    r = np.random.default_rng(seed).integers(0, len(u), (B, len(u)))
    m = s[r].sum(1) / c[r].sum(1)
    return [round(float(np.percentile(m, 5)), 4), round(float(np.percentile(m, 95)), 4)]


def stat(v, cl):
    return {"mean": round(float(np.mean(v)), 4), "ci90": ci(v, cl), "pairs": int(len(v)), "runs": int(len(np.unique(cl)))} if len(v) else {"mean": None, "pairs": 0}


@torch.no_grad()
def dcost(D, pairs, dev, B=4096):
    plan = Planner(1, None)
    return torch.cat([plan.dist(gpu(D["pred"][D["w"][pairs[a:a + B]]], dev), gpu(D["g"][pairs[a:a + B]], dev)) for a in range(0, len(pairs), B)])


def combine(cost, f, iters=400):
    a = torch.tensor([1.0, 0.0], device=cost.device, requires_grad=True)
    opt = torch.optim.Adam([a], 0.05)
    for _ in range(iters):
        loss = -(a[0] * (-cost / 100) + a[1] * f).log_softmax(1)[:, 0].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return a.detach()


def spearman(a, b):
    ra, rb = a.argsort(1).argsort(1).float(), b.argsort(1).argsort(1).float()
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return ((ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1)).clamp_min(1e-9)).cpu().numpy()


def walkthrough(D, names, p):
    w = D["w"][p]
    name, i, t, k = names[D["store"][w]], int(D["body"][w]), int(D["t"][w]), int(D["k"][p])
    n, R, pad, foot, dark, flag, src, tok = load(LAB / name)
    s = stream(n, R, STORES[name])
    return {"chunk": {"store": name, "body": i, "tick": t, "trace_src_ticks_t-1_to_t+18": src[t - 1:t + H - 1, i].tolist(), "stream_block_offset": int((t - 1) % BLOCK), "draws": f"no random pad in the {GAP} ticks before: fresh draws at block offset {int(D['a'][w])}" if D["e"][w] == BLOCK else f"first {int(D['pre'][w])} ticks shared (the generator segment under way at t), then fresh segments from its end",
                      "store_pads_equal_generator_stream": bool((pad[t:t + H, i] == s[0][t - 1:t + H - 1, i]).all()), "dark_or_flag_in_chunk": bool((dark[t:t + H, i] | (flag[t:t + H, i] > 0)).any()),
                      "pads_first_5_ticks": pad[t:t + 5, i].tolist(), "A_ticks": int(pad[t:t + H, i, 1].sum())},
            "label": {"k": k, "foot_t": np.round(foot[t, i], 3).tolist(), "foot_t+k": np.round(foot[t + k, i], 3).tolist(), "displacement_px": np.round(D["y"][p], 2).tolist(), "goal_px_in_frame_t": np.round(D["g"][p], 2).tolist(),
                      "all_k_of_this_window": D["k"][D["w"] == w].tolist()},
            "row": {"pair": int(p), "window": int(w), "store_tok_t_sha": sha(tok[t, i]), "goal_patch_sha": sha(D["patch"][p]), "goal_patch_equals_store_tok_t_at_goal": bool((patches(np.asarray(tok[t, i])[None], np.array([0]), D["g"][p][None])[0] == D["patch"][p]).all()), "stored_chunk_equals_store_pads": bool((D["ex"][w] == pad[t:t + H, i]).all()),
                    "h0_sha": sha(D["h0"][w].astype(np.float16)), "start_standing": bool(D["f0"][w, 3] >= 0.5)}}


def sheet(D, names, pairs, auc, path, per=6):
    o = np.argsort(auc, kind="stable")
    chosen, seen = [], set()
    for order, hi in ((o[::-1], True), (o, False)):
        for j in [j for j in order if (auc[j] >= 0.5) == hi]:
            if D["run"][D["w"][pairs[j]]] not in seen and sum((a >= 0.5) == hi for _, a in chosen) < per:
                chosen.append((pairs[j], auc[j]))
                seen.add(D["run"][D["w"][pairs[j]]])
    rows, cache = [], {}
    for p, a in chosen:
        w = D["w"][p]
        name, i, t, k = names[D["store"][w]], int(D["body"][w]), int(D["t"][w]), int(D["k"][p])
        if name not in cache:
            S = LAB / name / "store"
            n = json.load(open(S / "meta.json"))["n"]
            cache[name] = (np.fromfile(S / "thumb.bin", np.int64).reshape(-1, n, 2), np.memmap(S / "thumb.dat", np.uint8, "r"), np.memmap(S / "foot.bin", np.float16, "r").reshape(-1, n, 5))
        ix, blob, foot = cache[name]
        pics = []
        for tt, marks in ((t, ((foot[t, i, :2], (0, 255, 0)), (D["g"][p], (255, 0, 0)))), (t + k, ((foot[t + k, i, :2], (0, 255, 0)),))):
            im = unjpeg(blob, ix[tt, i])
            im = cv2.resize(np.zeros((72, 96, 3), np.uint8) if im is None else np.ascontiguousarray(im), (288, 216), interpolation=cv2.INTER_NEAREST)
            for xy, col in marks:
                cv2.circle(im, (int(np.nan_to_num(xy[0]) * 0.9), int(np.nan_to_num(xy[1]) * 0.9)), 6, col, 2)
            pics.append(im)
        bar = np.zeros((20, 576, 3), np.uint8)
        cv2.putText(bar, f"{name[:-16]}{name[-6:]} b{i} t{t} k{k} auc {a:.2f} {'standing' if D['f0'][w, 3] >= 0.5 else 'not standing'} at t", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        rows.append(np.concatenate([bar, np.concatenate(pics, 1)], 0))
    if rows:
        cv2.imwrite(str(path), np.ascontiguousarray(np.concatenate(rows, 0)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return [{"pair": int(p), "store": names[D["store"][D["w"][p]]], "body": int(D["body"][D["w"][p]]), "t": int(D["t"][D["w"][p]]), "k": int(D["k"][p]), "auc": round(float(a), 3)} for p, a in chosen]


def perwin(v, w, run):
    u, inv = np.unique(w, return_inverse=True)
    return stat(np.bincount(inv, v) / np.bincount(inv), run[u]) if len(v) else stat([], [])


def blind(D, pairs):
    w = D["w"][pairs]
    return within(-torch.from_numpy((np.concatenate([D["ex"][w][:, None], D["dr"][w]], 1)[..., 1:] > 0).sum((2, 3)).astype(np.float32)))


def gates(D, nets, dyn, dev):
    k, pw, f0, cl = D["k"], D["part"][D["w"]], D["f0"][D["w"]], D["run"][D["w"]]
    test, far, val = (np.flatnonzero((pw == p) & m) for p, m in ((2, (k >= LO) & (k <= MID)), (2, k > MID), (1, k >= LO)))
    sc = lambda arm, pairs, mode="learn", DD=D: logits(nets[arm], dyn, DD, mode, pairs, dev)
    f = sc(("learn", 0), test)
    L0, L1, T = within(f), within(sc(("learn", 1), test)), within(sc(("twin", 0), test))
    c, wt = cl[test], D["w"][test]
    perm = np.random.default_rng(5).permutation(test)
    Dg = dict(D, patch=D["patch"].copy(), y=D["y"].copy())
    Dg["patch"][test], Dg["y"][test] = D["patch"][perm], D["y"][perm]
    out = {"a": {"learn": stat(L0, c), "learn_seed1": stat(L1, c), "twin": stat(T, c), "learn_minus_twin": stat(L0 - T, c), "learn_goals_shuffled": stat(within(sc(("learn", 0), test, DD=Dg)), c),
                 "chunk_only_minus_button_ticks": stat(blind(D, test), c), "learn_per_window": perwin(L0, wt, D["run"]), "learn_minus_twin_per_window": perwin(L0 - T, wt, D["run"])}}
    hz = {f"{a}-{b}": (k[test] >= a) & (k[test] <= b) for a, b in ((10, 19), (20, 30))}
    out["a"]["by_horizon"] = {h: {"learn": stat(L0[m], c[m])["mean"], "twin": stat(T[m], c[m])["mean"], "pairs": int(m.sum())} for h, m in hz.items()}
    if len(far):
        out["a"]["by_horizon"]["31-40"] = {"learn": stat(within(sc(("learn", 0), far)), cl[far])["mean"], "twin": stat(within(sc(("twin", 0), far)), cl[far])["mean"], "pairs": int(len(far))}
    out["a"]["pass"] = bool(len(test) and out["a"]["learn"]["mean"] >= 0.65 and out["a"]["learn_minus_twin"]["mean"] >= 0.10)
    coef = combine(dcost(D, val, dev), sc(("learn", 0), val)) if len(val) else torch.tensor([1.0, 0.0], device=dev)
    cost = dcost(D, test, dev)
    both = coef[0] * (-cost / 100) + coef[1] * f
    dy, comb = within(-cost), within(both)
    ns = f0[test, 3] < 0.5
    out["b"] = {"logistic_dyn_critic": [round(float(x), 4) for x in coef], "w_px_per_logit": round(float(100 * coef[1] / coef[0]), 3) if float(coef[0]) > 0 else None,
                "not_standing_pairs": int(ns.sum()), "frozen_dyn": stat(dy[ns], c[ns]), "combined": stat(comb[ns], c[ns]), "combined_minus_dyn": stat(comb[ns] - dy[ns], c[ns]),
                "critic": stat(L0[ns], c[ns]), "twin": stat(T[ns], c[ns]), "all_starts": {"frozen_dyn": stat(dy, c), "combined": stat(comb, c)}}
    out["b"]["pass"] = bool(ns.any() and float(coef[0]) > 0 and float(coef[1]) > 0 and out["b"]["combined_minus_dyn"]["mean"] >= 0.05)
    flat = (f0[test, 3] >= 0.5) & (k[test] <= H)
    out["c"] = {"flat_pairs": int(flat.sum()), "critic": stat(spearman(f[flat], -cost[flat]), c[flat]) if flat.any() else stat([], []), "combined": stat(spearman(both[flat], -cost[flat]), c[flat]) if flat.any() else stat([], [])}
    out["c"]["pass"] = bool(flat.any() and out["c"]["critic"]["mean"] >= 0.3)
    sh = test[D["nxt"][D["w"][test]] >= 0]
    S, E, Ts = within(sc(("shift", 0), sh, "shift")), within(sc(("learn", 0), sh, "shift")), within(sc(("twin", 0), sh))
    margin, gap = out["a"]["learn_minus_twin"]["mean"] or 0.0, abs(float(L0.mean() - L1.mean())) if len(test) else 1.0
    out["d"] = {"pairs": int(len(sh)), "shift_arm": stat(S, cl[sh]), "learn_on_shifted": stat(E, cl[sh]), "twin_same_pairs": stat(Ts, cl[sh]),
                "shift_minus_twin": round(float(S.mean() - Ts.mean()), 4) if len(sh) else None, "learn_on_shifted_minus_twin": round(float(E.mean() - Ts.mean()), 4) if len(sh) else None,
                "shift_minus_twin_paired": stat(S - Ts, cl[sh]), "learn_on_shifted_minus_twin_paired": stat(E - Ts, cl[sh]), "learn_seed0_minus_seed1": stat(L0 - L1, c),
                "seed_gap": round(gap, 4), "half_margin": round(margin / 2, 4)}
    out["d"]["pass"] = bool(len(sh) and abs(out["d"]["shift_minus_twin"]) <= 0.02 and abs(out["d"]["learn_on_shifted_minus_twin"]) <= 0.02 and margin > 0 and gap <= margin / 2)
    Dm = dict(D, ex=D["ex"].copy(), dr=D["dr"].copy())
    Dm["ex"][..., 1], Dm["dr"][..., 1] = 0, 0
    fm = sc(("learn", 0), test, DD=Dm)
    A = D["ex"][D["w"][test], :, 1].sum(1) > 0
    out["diagnostics"] = {"exec_with_A_share": round(float(A.mean()), 4) if len(test) else None,
                          "learn_exec_with_A": stat(L0[A], c[A]), "learn_exec_with_A_zeroed": stat(within(fm)[A], c[A]), "mean_abs_exec_logit_change_A_zeroed": round(float((f[A, 0] - fm[A, 0]).abs().mean()), 4) if A.any() else None,
                          "not_standing_share": round(float(ns.mean()), 4) if len(test) else None, "learn_standing_start": stat(L0[~ns], c[~ns]), "frozen_dyn_standing_start": stat(dy[~ns], c[~ns])}
    return out, test, L0


def report(R):
    T, G = R["total"], R["gates"]
    m = lambda s: "n/a" if not s or s.get("mean") is None else f"{s['mean']:.3f} [{s['ci90'][0]:.3f}, {s['ci90'][1]:.3f}] ({s['pairs']} pairs, {s['runs']} clusters)"
    lines = ["# Foothold critic pre-check", "", f"Verdict: {'PASS' if R['pass'] else 'KILL'} (a {G['a']['pass']}, b {G['b']['pass']}, c {G['c']['pass']}, d {G['d']['pass']}); {R['minutes']} min. (d)'s paired CI90s: shift - twin {G['d']['shift_minus_twin_paired'].get('ci90')}, learn on shifted - twin {G['d']['learn_on_shifted_minus_twin_paired'].get('ci90')}; a (d) failure whose paired CI90 reaches inside +-0.02 is noise of this size (card).", "",
             "## Positive counts (own senses; held-out = bodies i % 4 == 3)", "", "| store | body-h | rows (whole random chunks) | chunk clusters | pairs | pairs 1-3 s | windows with pairs | clusters with pairs | not-standing pairs 1-3 s | dropped not visible | train/val/test pairs |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in R["positives"] + [dict(T, store="total")]:
        lines.append(f"| {c['store']} | {c.get('body_h', 0)} | {c.get('windows', 0)} | {c.get('runs', 0)} | {c.get('pairs', 0)} | {c.get('pairs_1_3s', 0)} | {c.get('windows_with_pairs', 0)} | {c.get('runs_with_pairs', 0)} | {c.get('start_not_standing_pairs_1_3s', 0)} | {c.get('dropped_not_visible', '')} | {c.get('pairs_by_part', '')} |")
    lines += ["", "## Gates (held-out bodies, 1-3 s unless stated; CI90 by chunk cluster)", "",
              f"- (a) executed-chunk AUC against 63 draws: learn {m(G['a']['learn'])}; twin {m(G['a']['twin'])}; learn - twin {m(G['a']['learn_minus_twin'])}. Bar >= 0.65 and >= 0.10 above the twin. Beside it: learn with goals shuffled {m(G['a']['learn_goals_shuffled'])}; untrained chunk-only score (minus button ticks) {m(G['a']['chunk_only_minus_button_ticks'])}; per window (counts are windows): learn {m(G['a']['learn_per_window'])}, learn - twin {m(G['a']['learn_minus_twin_per_window'])}.",
              f"- (b) starts not standing: frozen Dyn cost {m(G['b']['frozen_dyn'])}; combined {m(G['b']['combined'])}; combined - Dyn {m(G['b']['combined_minus_dyn'])}; logistic (Dyn, critic) {G['b']['logistic_dyn_critic']}, w = {G['b']['w_px_per_logit']} px per logit. Bar >= 0.05 with both coefficients > 0.",
              f"- (c) flat goals (start standing, k <= 20): Spearman critic vs -Dyn cost {m(G['c']['critic'])}. Bar >= 0.3.",
              f"- (d) shift arm {m(G['d']['shift_arm'])}; learn on shifted pairs {m(G['d']['learn_on_shifted'])}; twin on the same pairs {m(G['d']['twin_same_pairs'])}; paired: shift - twin {m(G['d']['shift_minus_twin_paired'])}, learn on shifted - twin {m(G['d']['learn_on_shifted_minus_twin_paired'])}; seed gap {G['d']['seed_gap']} vs half margin {G['d']['half_margin']}. Bar: both within 0.02 of the twin, seed gap <= half the margin.",
              "", "## Diagnostics", "", "```", json.dumps({"by_horizon": G["a"]["by_horizon"], **G["diagnostics"]}, indent=1), "```", "", "## Fits", ""]
    lines += [f"- {f['arm']} seed {f['seed']}: {f['train_pairs']} train / {f['val_pairs']} val pairs, best val AUC {f['best_val_auc']} at step {f['best_step']}, {f['seconds']} s" for f in R["fits"]]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Offline pre-check of the foothold critic (lab/proposals/2026-10-26-foothold-critic.md section 4): own senses only, no telemetry, no game")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stores", default=",".join(STORES))
    ap.add_argument("--bodies", default="0-15")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    lo, hi = map(int, a.bodies.split("-"))
    bodies, out, dev, t0 = list(range(lo, hi + 1)), Path(a.out), torch.device(a.device), time.time()
    out.mkdir(parents=True, exist_ok=True)
    dyn, flow = models(dev)
    say({"parent": str(PARENT), "sha256": hashlib.sha256(PARENT.read_bytes()).hexdigest(), "reads": "store tok, foot, pad, meter, flag, thumb and trace.bin src; no telemetry", "bodies": bodies})
    gens, parts, counts, names = (Chunks(1, FACT, 9001), Chunks(1, FACT, 9002)), [], [], []
    for name in a.stores.split(","):
        d, c = extract(name, STORES[name], bodies, dyn, flow, dev, gens)
        say({"positives": c, "minutes": round((time.time() - t0) / 60, 2)})
        counts.append(c)
        if d is not None:
            parts.append(d)
            names.append(name)
    D = merge(parts)
    total = {k: round(sum(c.get(k, 0) for c in counts), 2) for k in ("body_h", "windows", "runs", "standing_again", "pairs", "pairs_1_3s", "windows_with_pairs", "runs_with_pairs", "start_not_standing_pairs_1_3s")}
    total |= {"dropped_not_visible": round(1 - total["pairs"] / max(total["standing_again"], 1), 4), "pairs_by_part": [int((D["part"][D["w"]] == p).sum()) for p in range(3)]}
    say({"positives_total": total})
    watch = int(np.flatnonzero((D["part"][D["w"]] == 0) & (D["k"] >= LO) & (D["k"] <= MID))[0])
    walk = walkthrough(D, names, watch)
    cost = dcost(D, np.array([watch]), dev)[0]
    walk["frozen_dyn_rank_of_exec_among_64"] = int((cost[1:] < cost[0]).sum()) + 1
    say({"trace_example": walk})
    nets, fits = {}, []
    for mode, seed in ARMS:
        net, info, wk = fit(D, dyn, mode, seed, a.steps, a.every, dev, watch if (mode, seed) == ("learn", 0) else None)
        nets[(mode, seed)] = net
        fits.append(info)
        walk |= wk
        say({"fit": info} | ({"trace_example_update": wk} if wk else {}))
    G, test, L0 = gates(D, nets, dyn, dev)
    R = {"positives": counts, "total": total, "fits": fits, "gates": G, "pass": all(G[g]["pass"] for g in "abcd"), "trace_example": walk, "sheet": sheet(D, names, test, L0, out / "sheet.jpg"), "minutes": round((time.time() - t0) / 60, 1)}
    (out / "foothold.json").write_text(json.dumps(R, indent=1))
    (out / "foothold.md").write_text(report(R))
    torch.save({f"{m}_{s}": n.state_dict() for (m, s), n in nets.items()}, out / "critics.pt")
    say({"gates": {g: G[g]["pass"] for g in "abcd"}, "pass": R["pass"], "a": G["a"]["learn"], "twin": G["a"]["twin"], "minutes": R["minutes"]})


if __name__ == "__main__":
    main()
