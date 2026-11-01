import argparse
import glob
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.aim import CUT, L, SPEC, Ring, World, cross_batch, dark_tokens, merge_batches, pad9, world_batch, world_from, world_loss

POST = (260.0, 1920.0)


def members(path):
    import struct
    import zipfile
    from numpy.lib import format as npf
    out = {}
    with zipfile.ZipFile(path) as zf, open(path, "rb") as fh:
        for info in zf.infolist():
            fh.seek(info.header_offset)
            sig, _, _, comp, _, _, _, _, _, nlen, elen = struct.unpack("<4sHHHHHIIIHH", fh.read(30))
            if sig != b"PK\x03\x04" or comp != 0:
                raise ValueError(f"{info.filename}: not a stored zip member")
            fh.seek(info.header_offset + 30 + nlen + elen)
            ver = npf.read_magic(fh)
            shape, fortran, dtype = (npf.read_array_header_1_0 if ver == (1, 0) else npf.read_array_header_2_0)(fh)
            out[info.filename.removesuffix(".npy")] = (fh.tell(), dtype, shape, fortran)
    return out


def mm(path, name, info):
    off, dtype, shape, fortran = info[name]
    if not shape:
        return np.fromfile(path, dtype, 1, offset=off)[0]
    return np.memmap(path, dtype, "r", off, shape, "F" if fortran else "C")


def from_old(run, log=print):
    p = str(Path(run) / "learner_replay.npz")
    info = members(p)
    x = mm(p, "x", info)
    c, n = x.shape[:2]
    arrays = {k: (torch.from_numpy(np.asarray(x)) if k == "x" else torch.zeros((c, n, *s), dtype=d)) for k, (s, d) in SPEC.items()}
    arrays["meta"] = torch.zeros(4, dtype=torch.int64)
    ring = Ring(c * n, n, arrays)
    t = int(mm(p, "t", info))
    t0 = time.time()
    for k in ("a", "f", "dead", "r", "G", "h"):
        getattr(ring, k)[:] = mm(p, k, info)
    ring.t, ring.tg[:], ring.mode[:] = t, -1, 0
    rows = np.arange(max(0, t - c), t)
    k = rows % c
    seg = np.zeros(n, np.int64)
    prev = None
    for j, s in enumerate(k):
        ring.lit[s] = ~dark_tokens(ring.x[s])
        if prev is None:
            cut = np.ones(n, bool)
        else:
            jump = np.abs(ring.x[s].astype(np.int16) - ring.x[prev].astype(np.int16)).mean((1, 2, 3)) > CUT
            cut = ring.f[s] | ~ring.lit[s] | ~ring.lit[prev] | jump
        seg = seg + cut
        ring.seg[s] = seg
        prev = s
    meta = json.load(open(Path(run) / "meta.json"))
    off = t - int(meta["ticks"])
    log(json.dumps({"replay": p, "rows": int(len(rows)), "bodies": n, "t": t, "off": off, "segments_per_body": round(float(seg.mean()), 1), "dark_share": round(float(1 - ring.lit[k].mean()), 4), "load_s": round(time.time() - t0, 1)}))
    return ring, off


def telemetry(run):
    zs, nxt = [], None
    for f in sorted(glob.glob(str(Path(run) / "telem" / "t*.npz"))):
        k = int(Path(f).stem[1:])
        if nxt is not None and k != nxt:
            break
        with np.load(f) as z:
            zs.append({c: z[c] for c in ("level", "pos", "action")})
        nxt = k + len(zs[-1]["level"])
    k0 = int(Path(sorted(glob.glob(str(Path(run) / "telem" / "t*.npz")))[0]).stem[1:])
    return k0, {c: np.concatenate([z[c] for z in zs]) for c in zs[0]}


class Prefetch:
    def __init__(self, fn, depth=3, workers=2):
        self.q = queue.Queue(depth)
        self.stop = False
        for _ in range(workers):
            threading.Thread(target=self.work, args=(fn,), daemon=True).start()

    def work(self, fn):
        while not self.stop:
            b = fn()
            if b is not None:
                self.q.put(b)

    def get(self):
        return self.q.get()


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def auc(pos, neg):
    s = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(s)) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def encode_rows(m, ring, rows, bodies, dev, bs=2048):
    out_z, out_h = [], []
    for s in range(0, len(rows), bs):
        r, b = rows[s:s + bs], bodies[s:s + bs]
        k0, k2, k1 = ring.state_rows(r, b)
        X, A = torch.from_numpy(ring.x), torch.from_numpy(ring.a)
        from couch.agent.aim import gather
        with torch.autocast("cuda", torch.bfloat16):
            z, h = m.encode(gather(X, k0, b, dev), gather(X, k2, b, dev), gather(A, k0, b, dev), gather(A, k1, b, dev))
        out_z.append(z.float())
        out_h.append(h)
    return torch.cat(out_z), torch.cat(out_h)


@torch.no_grad()
def evaluate(m, rings, held, dev, seed=1, tel=None):
    rng = np.random.default_rng(seed)
    res = {}
    rows_dt = []
    for ring, off in rings:
        for dt in (1, 3, 12, 30, 60, 120, 240, 480):
            r = rng.integers(ring.lo() + 2, ring.t - dt - 1, 6000)
            b = np.asarray(held)[rng.integers(len(held), size=6000)]
            ok = ring.same(r - 2, r + dt, b)
            r, b = r[ok][:1500], b[ok][:1500]
            if len(r) < 50:
                continue
            za, _ = encode_rows(m, ring, r, b, dev)
            zb, _ = encode_rows(m, ring, r + dt, b, dev)
            d = m.dist(za, zb).cpu().numpy()
            rows_dt += [(dt, v) for v in d]
            res.setdefault(f"d_dt{dt}", []).append(round(float(np.median(d)), 1))
    arr = np.array(rows_dt)
    res["spearman_d_dt"] = round(spearman(arr[:, 1], arr[:, 0]), 3)
    lib_pads = []
    for ring, off in rings:
        lib_b = np.arange(ring.n)[~np.isin(np.arange(ring.n), held)]
        r, b = ring.anchors(rng, 4096, lib_b if len(lib_b) else np.arange(ring.n))
        lib_pads.append(ring.chunk(r, b))
    cand = np.concatenate(lib_pads)
    cand = cand[rng.choice(len(cand), 63, replace=False)]
    C = pad9(torch.as_tensor(cand, device=dev))
    pct_all, pct_post = [], []

    def pct_of(ring, r, b):
        z, h = encode_rows(m, ring, r, b, dev)
        zk, _ = encode_rows(m, ring, r + L, b, dev)
        own = m.dist(m.step(z, h, pad9(torch.as_tensor(ring.chunk(r, b), device=dev))), zk)
        q = torch.stack([m.dist(m.step(z, h, C[c:c + 1].expand(len(z), -1, -1)), zk) for c in range(len(C))], 1)
        return ((q > own[:, None]).float().mean(1) + 0.5 * (q == own[:, None]).float().mean(1)).cpu().numpy()

    for (ring, off), (k0, T) in zip(rings, tel or [(None, None)] * len(rings)):
        r, b = ring.anchors(rng, 3000, held)
        pct_all.append(pct_of(ring, r, b))
        if T is not None:
            r, b = ring.anchors(rng, 60000, held)
            tick = r - off - 1 - k0
            ok = (tick >= 0) & (tick < len(T["level"]))
            lv = np.where(ok, T["level"][np.clip(tick, 0, len(T["level"]) - 1), b], -1)
            pos = T["pos"][np.clip(tick, 0, len(T["level"]) - 1), b]
            near = np.flatnonzero(ok & (lv == 9) & (np.hypot(pos[:, 0] - POST[0], pos[:, 2] - POST[1]) < 1000))[:800]
            if len(near):
                pct_post.append(pct_of(ring, r[near], b[near]))
    pa = np.concatenate(pct_all)
    res["chunk_pct_mean"] = round(float(pa.mean()), 3)
    res["chunk_pct_top8"] = round(float((pa >= 56 / 63).mean()), 3)
    if pct_post:
        pp = np.concatenate(pct_post)
        res["chunk_pct_post_mean"] = round(float(pp.mean()), 3) if len(pp) else None
        res["chunk_pct_post_n"] = int(len(pp))
    if tel:
        xs, ys = [], []
        for (ring, off), (k0, T) in zip(rings, tel):
            r = rng.integers(ring.lo() + 2, ring.t, 30000)
            b = rng.integers(ring.n, size=30000)
            tick = r - off - 1 - k0
            ok = (tick >= 0) & (tick < len(T["level"])) & ring.same(r - 2, r, b)
            r, b, tick = r[ok], b[ok], tick[ok]
            lv = T["level"][tick, b]
            keep = lv == 9
            xs.append((ring, r[keep], b[keep]))
            ys.append(T["pos"][tick[keep], b[keep]])
        ring, r, b = xs[-1]
        P = ys[-1]
        n = min(6000, len(r) // 2)
        i, j = rng.choice(len(r), n), rng.choice(len(r), n)
        cross = b[i] != b[j]
        res["place"] = place_pairs(m, ring, r, b, P, i[cross], j[cross], dev)
        hi = np.flatnonzero(np.isin(b, held))
        i, j = hi[rng.choice(len(hi), n)], rng.choice(len(r), n)
        cross = b[i] != b[j]
        res["place_held"] = place_pairs(m, ring, r, b, P, i[cross], j[cross], dev)
        res["steer"] = steer(m, rings[-1][0], rings[-1][1], tel[-1], held, rng, dev)
        res["arrive"] = arrive(m, rings[-1][0], rings[-1][1], tel[-1], held, rng, dev)
    return res


@torch.no_grad()
def arrive(m, ring, off, tel, held, rng, dev, n_cand=8000, n_tgt=40):
    k0, T = tel
    nT = len(T["level"])

    def rows(bodies, n):
        r = rng.integers(ring.lo() + 2, ring.t, n * 6)
        b = np.asarray(bodies)[rng.integers(len(bodies), size=n * 6)]
        tk = r - off - 1 - k0
        ok = (tk >= 0) & (tk < nT) & ring.lit[r % ring.c, b] & ring.same(r - 2, r, b)
        return r[ok], b[ok], np.clip(tk[ok], 0, nT - 1)

    cr, cb, ct = rows(held, n_cand)
    cr, cb, ct = cr[:n_cand], cb[:n_cand], ct[:n_cand]
    train = [i for i in range(ring.n) if i not in held]
    tr, tb, tt = rows(train, 4000)
    lv = T["level"][tt, tb]
    dpost = np.hypot(T["pos"][tt, tb, 0] - POST[0], T["pos"][tt, tb, 2] - POST[1])
    sets = {"post": np.flatnonzero((lv == 9) & (dpost < 1000))[:n_tgt], "course": np.flatnonzero(lv == 9)[:n_tgt]}
    zc, _ = encode_rows(m, ring, cr, cb, dev)
    pc, lc = T["pos"][ct, cb], T["level"][ct, cb]
    out = {}
    for name, ix in sets.items():
        if len(ix) < 5:
            continue
        zt, _ = encode_rows(m, ring, tr[ix], tb[ix], dev)
        d = torch.stack([m.dist(zc, zt[j][None].expand_as(zc)).float() for j in range(len(zt))], 1).cpu().numpy()
        cs = (zc @ zt.T).float().cpu().numpy()
        pt = T["pos"][tt[ix], tb[ix]]
        for q in (0.003, 0.05):
            for how, score in (("gap", d), ("cos", -cs)):
                kq = max(1, int(round(q * len(zc))))
                pick = np.argsort(score, 0)[:kq]
                same = lc[pick] == 9
                dist = np.linalg.norm(pc[pick] - pt[None], axis=-1)
                dd = dist[same]
                out[f"{name}_{how}_q{q}"] = {"med": round(float(np.median(dd)), 1) if len(dd) else None, "p300": round(float((dd < 300).mean()), 3) if len(dd) else None,
                                             "wrong_scene": round(float(1 - same.mean()), 3)}
    return out


@torch.no_grad()
def place_pairs(m, ring, r, b, P, i, j, dev):
    d3 = np.linalg.norm(P[i] - P[j], axis=1)
    zi, _ = encode_rows(m, ring, r[i], b[i], dev)
    zj, _ = encode_rows(m, ring, r[j], b[j], dev)
    sym = torch.minimum(m.dist(zi, zj), m.dist(zj, zi)).cpu().numpy()
    near, far = d3 < 300, d3 > 1500
    out = {"n": int(len(i)), "near": int(near.sum()), "far": int(far.sum()), "spearman": round(spearman(sym, d3), 3),
           "auc_near_far": round(auc(-sym[near], -sym[far]), 3) if near.sum() > 10 and far.sum() > 10 else None,
           "d_near_median": round(float(np.median(sym[near])), 1) if near.any() else None, "d_far_median": round(float(np.median(sym[far])), 1) if far.any() else None}
    if zi.shape[-1] == getattr(m, "cfg", {}).get("e", -1):
        cs = (zi * zj).sum(-1).cpu().numpy()
        out["auc_cos"] = round(auc(cs[near], cs[far]), 3) if near.sum() > 10 and far.sum() > 10 else None
        nr = m.near(zi, zj).cpu().numpy()
        out["auc_near_head"] = round(auc(nr[near], nr[far]), 3) if near.sum() > 10 and far.sum() > 10 else None
        fine_p, fine_n = d3 < 100, (d3 > 300) & (d3 < 600)
        if fine_p.sum() > 10 and fine_n.sum() > 10:
            out["fine_auc_cos"] = round(auc(cs[fine_p], cs[fine_n]), 3)
            out["fine_auc_gap"] = round(auc(-sym[fine_p], -sym[fine_n]), 3)
            out["fine_n"] = [int(fine_p.sum()), int(fine_n.sum())]
    return out


@torch.no_grad()
def steer(m, ring, off, tel, held, rng, dev, n=3000):
    k0, T = tel
    r, b = ring.anchors(rng, n * 4, held)
    t0, t1 = r - off - 1 - k0, r + L - off - 1 - k0
    ok = (t0 >= 0) & (t1 < len(T["level"])) & (T["level"][np.clip(t0, 0, len(T["level"]) - 1), b] == 9)
    r, b, t0, t1 = r[ok][:n], b[ok][:n], t0[ok][:n], t1[ok][:n]
    gr = rng.integers(ring.lo() + 2, ring.t, n * 20)
    gb = rng.integers(ring.n, size=n * 20)
    gt = gr - off - 1 - k0
    gok = (gt >= 0) & (gt < len(T["level"])) & ring.lit[gr % ring.c, gb] & ring.same(gr - 2, gr, gb)
    gok &= T["level"][np.clip(gt, 0, len(T["level"]) - 1), gb] == 9
    gr, gb, gt = gr[gok], gb[gok], gt[gok]
    if not len(r) or not len(gr):
        return None
    p0, p1, gp = T["pos"][t0, b], T["pos"][t1, b], T["pos"][gt, gb]
    pick = np.array([int(rng.choice(c)) if len(c := np.flatnonzero((np.linalg.norm(gp - p0[k], axis=1) > 300) & (np.linalg.norm(gp - p0[k], axis=1) < 3000) & (gb != b[k]))) else -1
                     for k in range(len(r))])
    use = pick >= 0
    r, b, p0, p1, pick = r[use], b[use], p0[use], p1[use], pick[use]
    z, h = encode_rows(m, ring, r, b, dev)
    zg, _ = encode_rows(m, ring, gr[pick], gb[pick], dev)
    with torch.autocast("cuda", torch.bfloat16):
        zp = m.step(z, h, pad9(torch.as_tensor(ring.chunk(r, b), device=dev)))
        dn, dp_ = m.dist(z, zg).float().cpu().numpy(), m.dist(zp, zg).float().cpu().numpy()
    cn, cp = (z * zg).sum(-1).float().cpu().numpy(), (zp * zg).sum(-1).float().cpu().numpy()
    tn, ta = np.linalg.norm(p0 - gp[pick], axis=1), np.linalg.norm(p1 - gp[pick], axis=1)
    mv = np.linalg.norm(p1 - p0, axis=1) > 60
    return {"n": int(len(r)), "change_corr_gap": round(spearman((dp_ - dn)[mv], (ta - tn)[mv]), 3), "change_corr_cos": round(spearman(-(cp - cn)[mv], (ta - tn)[mv]), 3),
            "dist_corr_gap": round(spearman(dn, tn), 3), "dist_corr_cos": round(spearman(-cn, tn), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated run dirs with learner_replay.npz (old squirrel format)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--held", default="24,25,26,27,28,29,30,31")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", default="")
    ap.add_argument("--nce", default="life", choices=("life", "batch", "off"), help="contrastive negatives: same life only (life), the whole batch, or none")
    ap.add_argument("--group", type=int, default=8, help="anchors drawn per life segment, so a batch holds same-life negatives")
    ap.add_argument("--edge-top", type=int, default=0, help="token rows at the top of the screen the world model ignores (where games keep counters)")
    ap.add_argument("--edge-bottom", type=int, default=0)
    ap.add_argument("--closures", default="", help="npz of cross-life matches mined from own play (scripts/aim_closure.py)")
    ap.add_argument("--x-share", type=float, default=0.0, help="share of each batch whose goal comes from a matched moment's own future")
    ap.add_argument("--x-min", type=float, default=0.9, help="lowest match score used")
    ap.add_argument("--x-shuffle", type=int, default=0, help="control: pair each match's first side with another match's second side")
    a = ap.parse_args()
    assert not (a.x_share and a.nce == "life"), "cross-life goals are trained without the same-life contrast"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(16)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "fit.jsonl", "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    dev = torch.device(a.device)
    rings = [from_old(r, log) for r in a.runs.split(",")]
    tel = [telemetry(str(Path(r))) for r in a.runs.split(",")]
    held = [int(h) for h in a.held.split(",")]
    train_b = np.array([i for i in range(rings[0][0].n) if i not in held])
    torch.manual_seed(a.seed)
    m = World(edge_top=a.edge_top, edge_bottom=a.edge_bottom).to(dev)
    if a.eval_only:
        m, _ = world_from(a.eval_only, dev)
        log(json.dumps({"eval": evaluate(m, rings, held, dev, tel=tel)}))
        return
    opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-4)
    rngs = [np.random.default_rng([a.seed, k]) for k in range(4)]
    Xs = [(torch.from_numpy(rg.x), torch.from_numpy(rg.a)) for rg, _ in rings]
    ctr = [0]
    bx = int(round(a.bs * a.x_share))
    tab = None
    if bx:
        with np.load(a.closures) as z:
            keep = z["score"] >= a.x_min
            tab = {k: z[k][keep].astype(np.int64) for k in ("run_i", "row_i", "body_i", "run_j", "row_j", "body_j")}
        if a.x_shuffle:
            perm = np.random.default_rng(a.seed + 7).permutation(len(tab["run_j"]))
            tab |= {k: tab[k][perm] for k in ("run_j", "row_j", "body_j")}
        log(json.dumps({"closures": int(keep.sum()), "of": int(len(keep)), "x_min": a.x_min, "x_share": a.x_share, "x_shuffle": a.x_shuffle}))

    def make():
        k = ctr[0] = (ctr[0] + 1) % 4
        j = int(rngs[k].integers(len(rings)))
        rg = rings[j][0]
        s = world_batch(rg, Xs[j][0], Xs[j][1], rngs[k], a.bs - bx, dev, train_b, group=a.group)
        if s is None or not bx:
            return None if s is None else s[:8] + (None,)
        c = cross_batch([r for r, _ in rings], Xs, tab, rngs[k], bx, dev, train_b)
        if c is None:
            return None
        x0, x2, a0, a1, ch, gdt, cross = merge_batches(s, c)
        return x0, x2, a0, a1, ch, gdt, None, None, cross

    pf = Prefetch(make, depth=4, workers=4)
    t0 = time.time()
    for s in range(a.steps):
        x0, x2, a0, a1, ch, gdt, grp, rows, cross = pf.get()
        with torch.autocast("cuda", torch.bfloat16):
            loss, st = world_loss(m, x0, x2, a0, a1, ch, gdt, grp, rows, nce_mode=a.nce, cross=cross)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
        opt.step()
        if s % 250 == 0 or s == a.steps - 1:
            log(json.dumps({"step": s, "sec": round(time.time() - t0), "loss": round(float(loss), 4), "g": round(float(g), 3)} | {k: round(v, 3) for k, v in st.items()}))
        if (s + 1) % a.eval_every == 0 or s == a.steps - 1:
            torch.save({"cfg": m.cfg, "net": m.state_dict(), "step": s + 1}, out / "world.pt")
            m.eval()
            log(json.dumps({"step": s + 1, "eval": evaluate(m, rings, held, dev, tel=tel)}))
            m.train()
    pf.stop = True


if __name__ == "__main__":
    main()
