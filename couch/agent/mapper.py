import glob
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as tf

from couch.agent.film import jpegs, segments

FL = 120 / np.tan(np.radians(22.5))
CX, CY = 160.0, 120.0
K = np.array([[FL, 0, CX], [0, FL, CY], [0, 0, 1.0]])
W, H, S = 512, 384, 320 / 512
EVERY, SPAN = 5, 4
MAST3R = Path(os.environ.get("MAST3R", Path(__file__).resolve().parents[2] / "extern/mast3r"))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def course(path, every=EVERY, guard=5):
    z = np.load(path)
    off, jp, ft = z["film_off"], z["film_jpg"], z["film_tick"]
    with ThreadPoolExecutor(12) as ex:
        bright = np.array(list(ex.map(lambda i: cv2.imdecode(jp[off[i]:off[i + 1]], cv2.IMREAD_REDUCED_COLOR_4).mean(), range(len(ft)))))
    seg = segments(bright)
    di = np.searchsorted(ft, z["tick"])
    ok = di < len(ft)
    sid, vote = seg[di[ok]], (z["scene"][ok] == "course").astype(float)
    good = {int(u) for u in np.unique(sid) if u % 2 == 0 and vote[sid == u].mean() > 0.5}
    out = []
    for u in sorted(good):
        idx = np.flatnonzero(seg == u)[guard:-guard]
        out += [(str(path), int(ft[i])) for i in idx[::every]]
    return out


def frames(keys):
    out = np.zeros((len(keys), 240, 320, 3), np.uint8)
    for p in dict.fromkeys(k[0] for k in keys):
        js = [j for j, k in enumerate(keys) if k[0] == p]
        z = np.load(p)
        out[js] = jpegs(z, np.searchsorted(z["film_tick"], [keys[j][1] for j in js]))
    return out


def mask(rgb):
    m = np.zeros(rgb.shape[:2], bool)
    m[:36] = m[:64, 108:170] = m[200:, 258:] = True
    h, s, v = [a.astype(np.int16) for a in cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))]
    blob = (((h <= 4) | (h >= 176)) & (s > 200) & (v > 140)) | ((h >= 112) & (h <= 122) & (s > 200) & (v > 150))
    blob[:20] = blob[220:] = blob[:, :60] = blob[:, 260:] = False
    n, lab, st, _ = cv2.connectedComponentsWithStats(blob.astype(np.uint8), 8)
    keep = np.isin(lab, np.flatnonzero(st[1:, cv2.CC_STAT_AREA] >= 6) + 1)
    return m | (cv2.dilate(keep.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0)


@torch.no_grad()
def glance(ims, masks, dev="cuda"):
    from transformers import AutoModel
    from couch.perception.encoder import prep
    net = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", dtype=torch.bfloat16).to(dev).eval()
    out = []
    for b in range(0, len(ims), 64):
        t = net(pixel_values=prep(torch.from_numpy(ims[b:b + 64]), dev).to(torch.bfloat16)).last_hidden_state[:, 5:].float()
        keep = (tf.avg_pool2d(torch.from_numpy(masks[b:b + 64]).to(dev).float()[:, None], 16).flatten(1) < 0.5).float()[..., None]
        out.append((t * keep).sum(1) / keep.sum(1).clamp_min(1))
    del net
    g = torch.cat(out)
    return tf.normalize(g - g.mean(0), dim=1).cpu().numpy()


def nn(q, d, chunk=1024):
    return torch.cat([(q[c:c + chunk] @ d.T).argmax(1) for c in range(0, len(q), chunk)] or [torch.zeros(0, dtype=torch.long, device=q.device)])


def recip(d1, d2, v1, v2, start=None, tol=5, step=8):
    d1, d2 = d1 * v1[:, None], d2 * v2[:, None]
    if start is None:
        xy1 = (torch.arange(step // 2, H, step, device=d1.device)[:, None] * W + torch.arange(step // 2, W, step, device=d1.device)).reshape(-1)
        xy1 = xy1[v1[xy1]]
        xy2, act = torch.full_like(xy1, -1), torch.ones(len(xy1), dtype=torch.bool, device=d1.device)
        for _ in range(10):
            i = act.nonzero()[:, 0]
            if not len(i):
                break
            n2 = nn(d1[xy1[i]], d2)
            act[i] = n2 != xy2[i]
            xy2[i] = n2
            i = act.nonzero()[:, 0]
            n1 = nn(d2[xy2[i]], d1)
            act[i] = n1 != xy1[i]
            xy1[i] = n1
        ok = ~act
    else:
        xy1 = start
        xy2 = nn(d1[xy1], d2)
        back = nn(d2[xy2], d1)
        ok = ((back % W - xy1 % W) ** 2 + (back // W - xy1 // W) ** 2) < tol * tol
    ok &= v1[xy1] & v2[xy2]
    k = torch.unique(xy1[ok] * (H * W) + xy2[ok]).cpu().numpy()
    return k // (H * W), k % (H * W)


def valid(masks, dev="cuda"):
    u = np.round(to320(np.arange(H * W))).astype(int)
    return ~torch.from_numpy(masks[:, u[:, 1], u[:, 0]]).to(dev)


def to320(i):
    return np.c_[(i % W + 0.5) * S - 0.5, (i // W + 0.5) * S - 0.5]


class Matcher:
    def __init__(s, dev="cuda", half=True):
        sys.path[:0] = [str(MAST3R), str(MAST3R / "dust3r"), str(MAST3R / "dust3r/croco")]
        from mast3r.model import AsymmetricMASt3R
        snap = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--naver--MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric/snapshots/*"))[0]
        s.net, s.dev, s.half = AsymmetricMASt3R.from_pretrained(snap).to(dev).eval(), dev, half
        s.shape = torch.tensor([[H, W]], device=dev)

    @torch.no_grad()
    def encode(s, ims, bs=16):
        out = []
        for b in range(0, len(ims), bs):
            x = torch.from_numpy(np.stack([cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC) for im in ims[b:b + bs]])).to(s.dev)
            with torch.autocast("cuda", torch.float16, enabled=s.half):
                f, pos, _ = s.net._encode_image(x.permute(0, 3, 1, 2).float() / 127.5 - 1, s.shape.expand(len(x), 2))
            out.append(f.half() if s.half else f)
        s.pos = pos[:1]
        return torch.cat(out)

    def head(s, h, enc, dec):
        x = h.head_local_features(torch.cat([enc, dec], -1)).transpose(1, 2).reshape(len(enc), -1, H // 16, W // 16)
        return tf.normalize(tf.pixel_shuffle(x, 16)[:, :24].float(), dim=1).permute(0, 2, 3, 1).reshape(len(enc), H * W, 24)

    @torch.no_grad()
    def descs(s, fa, fb):
        pos = s.pos.expand(len(fa), -1, -1)
        with torch.autocast("cuda", torch.float16, enabled=s.half):
            da, db = s.net._decoder(fa, pos, fb, pos)
            return s.head(s.net.downstream_head1, da[0], da[-1]), s.head(s.net.downstream_head2, db[0], db[-1])

    @torch.no_grad()
    def match(s, F, V, pairs, bs=16):
        out = []
        for b in range(0, len(pairs), bs):
            p = np.asarray(pairs[b:b + bs])
            D1, D2 = s.descs(F[p[:, 0]], F[p[:, 1]])
            out += [recip(D1[j], D2[j], V[a], V[c]) for j, (a, c) in enumerate(p)]
            del D1, D2
        return out


def pairs(pid, run, rank, g, new, span=SPAN, cross=2, loop=1, gap=20):
    out = {}
    for a in np.flatnonzero(new):
        for b in np.flatnonzero((run == run[a]) & (rank > rank[a]) & (rank <= rank[a] + span)):
            out[(a, b)] = 0
    sim = g[new] @ g.T
    for r, a in enumerate(np.flatnonzero(new)):
        for o, k, kind in ((np.flatnonzero(pid != pid[a]), cross, 1), (np.flatnonzero((pid == pid[a]) & ((run != run[a]) | (np.abs(rank - rank[a]) > gap))), loop, 2)):
            for b in o[np.argsort(-sim[r, o])[:k]]:
                out.setdefault((min(a, b), max(a, b)), kind)
    P = np.array(sorted(out), np.int64).reshape(-1, 2)
    return P, np.array([out[tuple(p)] for p in P], int)


def verify(kind, mt, thr=1.5, least=100, ratio=0.5, planar=0.9):
    keep, tdir = [], np.full((len(mt), 3), np.nan)
    for p, (k, (i1, i2)) in enumerate(zip(kind, mt)):
        m = np.zeros(len(i1), bool)
        if len(i1) >= 30:
            pa, pb = to320(i1), to320(i2)
            E, msk = cv2.findEssentialMat(pa, pb, K, cv2.RANSAC, 0.999, thr)
            if E is not None and E.shape == (3, 3):
                m = msk.ravel() > 0
                if k:
                    hm = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0)[1]
                    m &= m.sum() >= least and m.mean() >= ratio and (hm is None or hm.sum() < planar * m.sum())
                else:
                    _, R, t, _ = cv2.recoverPose(E, pa, pb, K, mask=msk.copy())
                    tdir[p] = -(R.T @ t).ravel()
        keep.append(m)
    return keep, tdir


def pix(uv):
    x, y = np.round((uv + 0.5) / S - 0.5).astype(np.int64).T
    return np.clip(y, 0, H - 1) * W + np.clip(x, 0, W - 1)


def keypoints(P, mt, keep, old=None, q=2):
    pl = np.concatenate([np.full(int(k.sum()), p, np.int64) for p, k in enumerate(keep)])
    ia = np.concatenate([a[k] for (a, _), k in zip(mt, keep)]).astype(np.int64)
    ib = np.concatenate([b[k] for (_, b), k in zip(mt, keep)]).astype(np.int64)
    of, oi, ouv, opt = (old["obs"][:, 0].astype(np.int64), pix(old["obs"][:, 2:].astype(np.float64)), old["obs"][:, 2:].astype(np.float64),
                        old["obs"][:, 1].astype(np.int64)) if old else (np.zeros(0, np.int64),) * 2 + (np.zeros((0, 2)), np.zeros(0, np.int64))
    cell = lambda f, i: f * (1 << 24) + (i // W // q) * 4096 + (i % W) // q
    u, inv = np.unique(np.r_[cell(P[pl, 0], ia), cell(P[pl, 1], ib), cell(of, oi)], return_inverse=True)
    uv = np.r_[to320(ia), to320(ib), ouv]
    kuv = np.stack([np.bincount(inv, uv[:, 0], len(u)), np.bincount(inv, uv[:, 1], len(u))], 1) / np.bincount(inv, minlength=len(u))[:, None]
    n = len(ia)
    kpt = np.full(len(u), -1, np.int64)
    kuv[inv[2 * n:]], kpt[inv[2 * n:]] = ouv, opt
    la, lb = inv[:n], inv[n:2 * n]
    _, first = np.unique(la * len(u) + lb, return_index=True)
    first = first[np.argsort(pl[first], kind="stable")]
    return pl[first], la[first], lb[first], u >> 24, kuv, kpt


def skew(v):
    z = torch.zeros_like(v[:, 0])
    return torch.stack([torch.stack([z, -v[:, 2], v[:, 1]], 1), torch.stack([v[:, 2], z, -v[:, 0]], 1), torch.stack([-v[:, 1], v[:, 0], z], 1)], 1)


def expso3(w):
    th = w.norm(dim=1)[:, None, None]
    Kx = skew(w)
    a = torch.where(th > 1e-9, torch.sin(th) / th.clamp_min(1e-12), torch.ones_like(th))
    b = torch.where(th > 1e-9, (1 - torch.cos(th)) / th.clamp_min(1e-12) ** 2, torch.full_like(th, 0.5))
    return torch.eye(3, device=w.device, dtype=w.dtype)[None] + a * Kx + b * Kx @ Kx


def lm(Rc, tc, X, ci, pi, uv, free, iters=15, c=1.0, tol=1e-4, chunk=1 << 21, dev="cuda"):
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev, dtype=torch.float64)
    L = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev, dtype=torch.int64)
    Rc, tc, X, uv, ci, pi, free = T(Rc), T(tc), T(X), T(uv), L(ci), L(pi), torch.as_tensor(free, device=dev)
    P, N = len(X), len(ci)
    fmap = torch.cumsum(free.long(), 0) - 1
    nf = int(free.sum())
    c2 = c * c
    fo = torch.nonzero(free[ci]).squeeze(1)
    cf, pf = fmap[ci[fo]], pi[fo]
    order = torch.argsort(pf)
    _, cnt = torch.unique_consecutive(pf[order], return_counts=True)
    st = torch.cumsum(cnt, 0) - cnt
    grp = torch.repeat_interleave(torch.arange(len(cnt), device=dev), cnt)
    Lg = cnt[grp]
    o1 = torch.repeat_interleave(torch.arange(len(fo), device=dev), Lg)
    off = torch.cumsum(Lg, 0) - Lg
    o2 = st[grp[o1]] + (torch.arange(len(o1), device=dev) - off[o1])
    o1, o2 = order[o1], order[o2]
    key = cf[o1] * nf + cf[o2]
    E3, E6 = torch.eye(3, device=dev, dtype=torch.float64), torch.eye(6, device=dev, dtype=torch.float64)
    ctr = torch.tensor([CX, CY], device=dev, dtype=torch.float64)

    def resid(Rc, tc, X):
        Xc = (Rc[ci] @ X[pi][:, :, None])[:, :, 0] + tc[ci]
        return Xc, FL * Xc[:, :2] / Xc[:, 2:] + ctr - uv

    def cost(Xc, r):
        return float(torch.sum(c2 * torch.log1p((torch.where(Xc[:, 2:] > 0, r, torch.full_like(r, 1e3)) ** 2).sum(1) / c2)))

    Xc, r = resid(Rc, tc, X)
    f0 = cur = cost(Xc, r)
    lam, it, rel = 1e-4, 0, 1.0
    for it in range(iters):
        iz = 1 / Xc[:, 2]
        w = 1 / (1 + (r ** 2).sum(1) / c2) * (Xc[:, 2] > 0)
        Jx = torch.zeros((N, 2, 3), device=dev, dtype=torch.float64)
        Jx[:, 0, 0] = Jx[:, 1, 1] = FL * iz
        Jx[:, 0, 2] = -FL * Xc[:, 0] * iz ** 2
        Jx[:, 1, 2] = -FL * Xc[:, 1] * iz ** 2
        Jp = Jx @ Rc[ci]
        wJp = Jp * w[:, None, None]
        Hpp = torch.zeros((P, 3, 3), device=dev, dtype=torch.float64).index_add_(0, pi, wJp.transpose(1, 2) @ Jp)
        gp = torch.zeros((P, 3), device=dev, dtype=torch.float64).index_add_(0, pi, (wJp.transpose(1, 2) @ r[:, :, None])[:, :, 0])
        Jc = torch.cat([Jx[fo] @ -skew(Xc[fo]), Jx[fo]], 2)
        wJc = Jc * w[fo, None, None]
        Hcc = torch.zeros((nf, 6, 6), device=dev, dtype=torch.float64).index_add_(0, cf, wJc.transpose(1, 2) @ Jc)
        gc = torch.zeros((nf, 6), device=dev, dtype=torch.float64).index_add_(0, cf, (wJc.transpose(1, 2) @ r[fo][:, :, None])[:, :, 0])
        Hcp = wJc.transpose(1, 2) @ Jp[fo]
        del Jx, Jp, wJp, Jc, wJc
        ok = False
        for _ in range(8):
            dp_ = torch.diagonal(Hpp, dim1=1, dim2=2)
            Dinv = torch.linalg.inv(Hpp + (lam * dp_ + 1e-9 * dp_.sum(1, keepdim=True) + 1e-12)[:, :, None] * E3[None])
            Wv = Hcp @ Dinv[pf]
            S4 = torch.zeros((nf * nf, 6, 6), device=dev, dtype=torch.float64)
            for a0 in range(0, len(o1), chunk):
                s1 = slice(a0, a0 + chunk)
                S4.index_add_(0, key[s1], -(Wv[o1[s1]] @ Hcp[o2[s1]].transpose(1, 2)))
            Sm = S4.view(nf, nf, 6, 6).permute(0, 2, 1, 3).reshape(6 * nf, 6 * nf)
            del S4
            dc_ = torch.diagonal(Hcc, dim1=1, dim2=2)
            S6 = Sm.view(nf, 6, nf, 6)
            ar = torch.arange(nf, device=dev)
            S6[ar, :, ar, :] = S6[ar, :, ar, :] + Hcc + (lam * dc_ + 1e-9 * dc_.sum(1, keepdim=True) + 1e-12)[:, :, None] * E6[None]
            b = -gc + torch.zeros((nf, 6), device=dev, dtype=torch.float64).index_add_(0, cf, (Wv @ gp[pf][:, :, None])[:, :, 0])
            Lc, info = torch.linalg.cholesky_ex(Sm)
            del Sm
            if int(info) != 0:
                lam *= 8
                continue
            dc = torch.cholesky_solve(b.reshape(-1, 1), Lc)[:, 0].reshape(nf, 6)
            del Lc
            back = torch.zeros((P, 3), device=dev, dtype=torch.float64).index_add_(0, pf, (Hcp.transpose(1, 2) @ dc[cf][:, :, None])[:, :, 0])
            dR = expso3(dc[:, :3])
            R2, t2 = Rc.clone(), tc.clone()
            R2[free] = dR @ Rc[free]
            t2[free] = (dR @ tc[free][:, :, None])[:, :, 0] + dc[:, 3:]
            X2 = X + (Dinv @ (-gp - back)[:, :, None])[:, :, 0]
            Xc2, r2 = resid(R2, t2, X2)
            new = cost(Xc2, r2)
            if new < cur:
                rel = (cur - new) / cur
                Rc, tc, X, Xc, r, cur = R2, t2, X2, Xc2, r2, new
                lam = max(lam / 5, 1e-6)
                ok = True
                break
            lam *= 8
        if not ok or rel < tol:
            break
    return Rc.cpu().numpy(), tc.cpu().numpy(), X.cpu().numpy(), f0, cur, it + 1


def centre(R, t):
    return -np.einsum("nji,nj->ni", R, t)


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, Sg, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    sc = np.trace(np.diag(Sg) @ D) / max((a ** 2).sum(1).mean(), 1e-12)
    return sc, R, md - sc * R @ ms


def rot_angle(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", Ra, Rb) - 1) / 2, -1, 1)))


def bsum(idx, vals, n):
    v = vals.reshape(len(vals), -1)
    return np.stack([np.bincount(idx, v[:, k], minlength=n) for k in range(v.shape[1])], 1).reshape((n,) + vals.shape[1:])


class SfM:
    def __init__(s, run, rank, pairs, pl, ka, kb, kpf, kuv, kpt, tdir, dev="cuda"):
        s.nf, s.run, s.rank, s.pairs, s.tdir, s.dev = len(run), run, rank, pairs, tdir, dev
        s.lo = np.searchsorted(pl, np.arange(len(pairs) + 1))
        s.LA, s.LB, s.kpf, s.uv, s.pt = ka, kb, kpf, kuv, kpt
        s.xn = (kuv - [CX, CY]) / FL
        s.R, s.t = np.tile(np.eye(3), (s.nf, 1, 1)), np.zeros((s.nf, 3))
        s.model, s.lock, s.fails = np.full(s.nf, -1), np.zeros(s.nf, bool), np.zeros(s.nf, int)
        s.X, s.npt, s.npt0, s.anchor = np.zeros((1 << 16, 3)), 0, 0, {}
        s.adj = [[] for _ in range(s.nf)]
        for p, (a, b) in enumerate(pairs):
            s.adj[a].append((p, b, 0))
            s.adj[b].append((p, a, 1))

    def links(s, p, side):
        a, b = s.LA[s.lo[p]:s.lo[p + 1]], s.LB[s.lo[p]:s.lo[p + 1]]
        return (a, b) if side == 0 else (b, a)

    def add_points(s, Xn):
        while s.npt + len(Xn) > len(s.X):
            s.X = np.concatenate([s.X, np.zeros_like(s.X)])
        ids = np.arange(s.npt, s.npt + len(Xn))
        s.X[ids] = Xn
        s.npt += len(Xn)
        return ids

    def proj(s, f, Xw):
        Xc = Xw @ s.R[f].T + s.t[f]
        return FL * Xc[:, :2] / Xc[:, 2:] + [CX, CY], Xc[:, 2]

    def temporal(s, i, j):
        return s.run[i] == s.run[j] and abs(s.rank[i] - s.rank[j]) <= SPAN

    def kprange(s, i):
        return slice(int(np.searchsorted(s.kpf, i)), int(np.searchsorted(s.kpf, i + 1)))

    def unreg(s, i):
        s.model[i] = -1
        s.pt[s.kprange(i)] = -1

    def c2d3d(s, i, m, seq_only=False):
        K2, P3, SR = [], [], []
        for p, j, side in s.adj[i]:
            if s.model[j] != m or (seq_only and not s.temporal(i, j)):
                continue
            ki, kj = s.links(p, side)
            g = s.pt[kj] >= 0
            K2.append(ki[g])
            P3.append(s.pt[kj[g]])
            SR.append(np.full(int(g.sum()), j))
        if not K2:
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), np.zeros(0, int)
        key = np.concatenate(K2) * (1 << 30) + np.concatenate(P3)
        u = np.unique(key)
        return u >> 30, u & ((1 << 30) - 1), key, np.concatenate(SR)

    def count(s, i, m, seq_only=False):
        return sum(int((s.pt[s.links(p, side)[1]] >= 0).sum()) for p, j, side in s.adj[i] if s.model[j] == m and (not seq_only or s.temporal(i, j)))

    def pnp(s, k2, p3, thr=2.0, cap=20000, rng=np.random.default_rng(0)):
        if len(k2) < 30:
            return None
        if len(k2) > cap:
            sel = rng.choice(len(k2), cap, replace=False)
            k2, p3 = k2[sel], p3[sel]
        ok, rv, tv, inl = cv2.solvePnPRansac(s.X[p3], s.uv[k2], K, None, flags=cv2.SOLVEPNP_SQPNP, iterationsCount=3000, reprojectionError=thr, confidence=0.9999)
        if not ok or inl is None or len(inl) < 30:
            return None
        inl = inl[:, 0]
        rv, tv = cv2.solvePnPRefineLM(s.X[p3[inl]], s.uv[k2[inl]], K, None, rv, tv)
        R = cv2.Rodrigues(rv)[0]
        Xc = s.X[p3] @ R.T + tv[:, 0]
        e = np.linalg.norm(FL * Xc[:, :2] / Xc[:, 2:] + [CX, CY] - s.uv[k2], axis=1)
        good = (e < thr) & (Xc[:, 2] > 0)
        return R, tv[:, 0], k2[good], p3[good], e[good], int(good.sum()), float(good.mean())

    def assign(s, k, q, e):
        o = np.argsort(e)
        k, q = k[o], q[o]
        _, first = np.unique(k, return_index=True)
        k, q = k[first], q[first]
        free = s.pt[k] < 0
        s.pt[k[free]] = q[free]

    def register(s, i, m, seq_only=True, strict=(100, 0.4), loose=(60, 0.25), min_src=2, single=150, tol=2.5):
        k2, p3, key, sr = s.c2d3d(i, m, seq_only)
        r = s.pnp(k2, p3)
        if r is None:
            return False, None
        _, cnt = np.unique(sr[np.isin(key, r[2] * (1 << 30) + r[3])], return_counts=True)
        nsrc = int((cnt >= 30).sum())
        near = s.nbrs(i, m, SPAN)
        c = centre(r[0][None], r[1][None])[0]
        close = len(near) >= 1 and (s.model == m).sum() >= 4 and (np.linalg.norm(centre(s.R[near], s.t[near]) - c, axis=1) / (s.steps(m) * np.abs(s.rank[near] - s.rank[i])) < tol).any()
        least, ratio = loose if close else strict
        if (s.model == m).sum() >= 4:
            st, votes = s.steps(m), []
            for p, j, side in s.adj[i]:
                if s.model[j] == m and s.temporal(i, j) and not np.isnan(s.tdir[p, 0]):
                    cj = centre(s.R[j][None], s.t[j][None])[0]
                    v, d = (cj - c, r[0].T @ s.tdir[p]) if side == 0 else (c - cj, s.R[j].T @ s.tdir[p])
                    if np.linalg.norm(v) > 0.5 * st:
                        votes.append(v @ d / np.linalg.norm(v) > 0.7)
            if len(votes) and np.mean(votes) < 0.5:
                return False, ("direction", len(votes), int(np.sum(votes)))
        if r[5] < least or r[6] < ratio or (nsrc < min(min_src, int((s.model == m).sum())) and not (close and r[5] >= single)):
            return False, (r[5], round(r[6], 2), nsrc, bool(close))
        s.R[i], s.t[i], s.model[i] = r[0], r[1], m
        s.assign(r[2], r[3], r[4])
        return True, (r[5], r[6], len(k2), nsrc, int((r[3] < s.npt0).sum()))

    def triangulate(s, i, maxerr=1.5, minang=1.5, exterr=2.0):
        m = s.model[i]
        ci = centre(s.R[i][None], s.t[i][None])[0]
        nbr = [(p, j, side) for p, j, side in s.adj[i] if s.model[j] == m and j != i and s.temporal(i, j)]
        nbr.sort(key=lambda x: -np.linalg.norm(centre(s.R[x[1]][None], s.t[x[1]][None])[0] - ci))
        for p, j, side in nbr:
            ki, kj = s.links(p, side)
            for (ka, kb, f) in ((ki, kj, i), (kj, ki, j)):
                a, b = s.pt[ka], s.pt[kb]
                g = (b >= 0) & (a < 0)
                if g.any():
                    uv, z = s.proj(f, s.X[b[g]])
                    e = np.linalg.norm(uv - s.uv[ka[g]], axis=1)
                    h = (e < exterr) & (z > 0)
                    s.assign(ka[g][h], b[g][h], e[h])
            g = (s.pt[ki] < 0) & (s.pt[kj] < 0)
            if g.sum() < 5:
                continue
            _, first = np.unique(ki[g], return_index=True)
            kI, kJ = ki[g][first], kj[g][first]
            _, first = np.unique(kJ, return_index=True)
            kI, kJ = kI[first], kJ[first]
            Xh = cv2.triangulatePoints(np.c_[s.R[i], s.t[i]], np.c_[s.R[j], s.t[j]], s.xn[kI].T, s.xn[kJ].T)
            Xw = (Xh[:3] / Xh[3]).T
            ui, zi = s.proj(i, Xw)
            uj, zj = s.proj(j, Xw)
            ei, ej = np.linalg.norm(ui - s.uv[kI], axis=1), np.linalg.norm(uj - s.uv[kJ], axis=1)
            ra, rb = Xw - ci, Xw - centre(s.R[j][None], s.t[j][None])[0]
            ang = np.degrees(np.arccos(np.clip((ra * rb).sum(1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1) + 1e-12), -1, 1)))
            h = (ei < maxerr) & (ej < maxerr) & (zi > 0) & (zj > 0) & (ang > minang) & np.isfinite(Xw).all(1)
            if h.any():
                ids = s.add_points(Xw[h])
                s.pt[kI[h]] = ids
                s.pt[kJ[h]] = ids

    def obs(s, m, frames=None):
        k = np.flatnonzero(s.pt >= 0)
        return k[s.model[s.kpf[k]] == m] if frames is None else k[np.isin(s.kpf[k], frames)]

    def mine(s, m):
        return np.unique(s.pt[s.obs(m, np.flatnonzero((s.model == m) & ~s.lock))]) if s.lock.any() else None

    def retri(s, m, pids=None, maxerr=3.0, minang=1.0):
        pids = s.mine(m) if pids is None else pids
        k = s.obs(m)
        q = s.pt[k]
        if pids is not None:
            sel = np.isin(q, pids)
            k, q = k[sel], q[sel]
        if not len(k):
            return
        f = s.kpf[k]
        u, inv = np.unique(q, return_inverse=True)
        P = np.concatenate([s.R[f], s.t[f][:, :, None]], 2)
        r1 = s.xn[k, 0:1] * P[:, 2] - P[:, 0]
        r2 = s.xn[k, 1:2] * P[:, 2] - P[:, 1]
        A = bsum(inv, r1[:, :, None] * r1[:, None, :] + r2[:, :, None] * r2[:, None, :], len(u))
        Xh = np.linalg.eigh(A)[1][:, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            Xw = Xh[:, :3] / Xh[:, 3:]
        Xc = np.einsum("nij,nj->ni", s.R[f], Xw[inv]) + s.t[f]
        with np.errstate(divide="ignore", invalid="ignore"):
            e = np.linalg.norm(FL * Xc[:, :2] / Xc[:, 2:] + [CX, CY] - s.uv[k], axis=1)
        e[~np.isfinite(e) | (Xc[:, 2] <= 0)] = np.inf
        good = e < maxerr
        cg = np.bincount(inv[good], minlength=len(u))
        ray = Xw[inv] - centre(s.R[f], s.t[f])
        ray /= np.linalg.norm(ray, axis=1, keepdims=True) + 1e-12
        ref = np.zeros((len(u), 3))
        first = np.unique(inv, return_index=True)[1]
        ref[inv[first]] = ray[first]
        mincos = np.ones(len(u))
        np.minimum.at(mincos, inv[good], (ray * ref[inv]).sum(1)[good])
        keep = (cg >= 2) & (np.degrees(np.arccos(np.clip(mincos, -1, 1))) > minang) & np.isfinite(Xw).all(1)
        s.X[u[keep]] = Xw[keep]
        s.pt[k[~good | ~keep[inv]]] = -1

    def ba(s, m, free_frames=None, budget=1000000, iters=15, rng=np.random.default_rng(1)):
        if free_frames is None and s.lock.any():
            free_frames = np.flatnonzero((s.model == m) & ~s.lock)
        k = s.obs(m)
        q = s.pt[k]
        if free_frames is not None:
            sel = np.isin(q, np.unique(q[np.isin(s.kpf[k], free_frames)]))
            k, q = k[sel], q[sel]
        u, inv, cnt = np.unique(q, return_inverse=True, return_counts=True)
        if len(k) > budget:
            o = np.argsort(rng.random(len(u)) / np.minimum(cnt, 6))
            keep = np.zeros(len(u), bool)
            keep[o[np.cumsum(cnt[o]) <= budget]] = True
            k, q = k[keep[inv]], q[keep[inv]]
            u, inv = np.unique(q, return_inverse=True)
        f = s.kpf[k]
        fu, fi = np.unique(f, return_inverse=True)
        free = ~s.lock[fu] & (np.ones(len(fu), bool) if free_frames is None else np.isin(fu, free_frames))
        if free_frames is None:
            free[fu == s.anchor[m]] = False
        if len(k) == 0 or not free.any():
            return
        s.R[fu], s.t[fu], s.X[u], c0, c1, it = lm(s.R[fu], s.t[fu], s.X[u], fi, inv, s.uv[k], free, iters=iters, dev=s.dev)
        return dict(obs=len(k), pts=len(u), cams=len(fu), free=int(free.sum()), c0=round(c0 / len(k), 3), c1=round(c1 / len(k), 3), it=it)

    def init(s, cand, m, max_try=60):
        cs = set(cand.tolist())
        opts = sorted([(s.lo[p + 1] - s.lo[p], p) for p, (a, b) in enumerate(s.pairs) if a in cs and b in cs and s.fails[a] < 3 and s.fails[b] < 3 and s.temporal(a, b)], reverse=True)
        best = None
        for n, p in opts[:max_try]:
            ka, kb = s.links(p, 0)
            if len(ka) < 300:
                continue
            pa, pb = s.uv[ka], s.uv[kb]
            E, msk = cv2.findEssentialMat(pa, pb, K, cv2.RANSAC, 0.999, 1.0)
            if E is None or E.shape != (3, 3):
                continue
            _, hmsk = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0)
            if hmsk is not None and hmsk.sum() > 0.85 * msk.sum():
                continue
            _, R, t, msk2 = cv2.recoverPose(E, pa, pb, K, mask=msk.copy())
            g = msk2.ravel() > 0
            if g.sum() < 300:
                continue
            Xh = cv2.triangulatePoints(np.c_[np.eye(3), np.zeros(3)], np.c_[R, t], s.xn[ka[g]].T, s.xn[kb[g]].T)
            Xw = (Xh[:3] / Xh[3]).T
            cb = (-R.T @ t).ravel()
            ang = np.degrees(np.arccos(np.clip((Xw * (Xw - cb)).sum(1) / (np.linalg.norm(Xw, axis=1) * np.linalg.norm(Xw - cb, axis=1) + 1e-12), -1, 1)))
            nv = int(((ang > 2) & (Xw[:, 2] > 0)).sum())
            if nv >= 300 and np.median(ang) > 2.0 and (best is None or nv > best[0]):
                best = (nv, p, R, t.ravel())
        if best is None:
            return None
        _, p, R, t = best
        a, b = s.pairs[p]
        s.R[a], s.t[a], s.R[b], s.t[b] = np.eye(3), np.zeros(3), R, t
        s.model[a] = s.model[b] = m
        s.anchor[m] = a
        s.triangulate(b, maxerr=2.0, minang=1.0)
        s.ba(m, iters=20)
        s.retri(m)
        return a, b

    def grow(s, cand, m, seq_only=True, cover=None):
        order, nxt = [], max(8, int((s.model == m).sum() * 1.25) + 1)
        cand = set(cand.tolist())
        while True:
            left = [i for i in cand if s.model[i] < 0 and s.fails[i] < 2 and any(s.model[j] == m and (not seq_only or s.temporal(i, j)) for _, j, _ in s.adj[i])]
            if not left:
                break
            cnts = [s.count(i, m, seq_only) for i in left]
            if max(cnts) < 60:
                break
            i = left[int(np.argmax(cnts))]
            ok, info = s.register(i, m, seq_only)
            if not ok:
                s.fails[i] += 1
                continue
            order.append(i)
            if cover is None or info[4] < cover:
                s.triangulate(i)
            nm = int((s.model == m).sum())
            if nm >= nxt:
                s.ba(m)
                s.retri(m)
                nxt = int(nm * 1.25) + 1
            elif len(order) % 5 == 0:
                s.ba(m, free_frames=np.array(order[-8:]), budget=150000, iters=8)
                s.retri(m, np.unique(s.pt[s.obs(m, np.array(order[-8:]))]))
        return order

    def reconstruct(s, frames, m):
        sizes = {}
        for r in np.unique(s.run[frames]):
            g = frames[s.run[frames] == r]
            while True:
                cand = g[s.model[g] < 0]
                if len(cand) < 5:
                    break
                ab = s.init(cand, m)
                if ab is None:
                    break
                s.grow(cand, m)
                nm = int((s.model == m).sum())
                if nm < 5:
                    for f in np.flatnonzero(s.model == m):
                        s.unreg(f)
                    s.fails[list(ab)] += 3
                    continue
                s.ba(m, iters=25)
                s.retri(m)
                sizes[m] = nm
                log(f"model {m}: {nm} frames of run {r}")
                m += 1
        return sizes

    def steps(s, m):
        f = np.flatnonzero(s.model == m)
        c = centre(s.R[f], s.t[f])
        d = np.linalg.norm(np.diff(c, axis=0), axis=1)[(np.diff(s.run[f]) == 0) & (np.diff(s.rank[f]) == 1)]
        return float(np.median(d)) if len(d) else 1.0

    def merge(s, A, B, apply=True, tau_steps=0.5, min_inl=80, min_ratio=0.3, rng=np.random.default_rng(2)):
        fb = np.flatnonzero(s.model == B)
        regs = []
        for i in fb:
            k2, p3, _, _ = s.c2d3d(i, A)
            r = s.pnp(k2, p3)
            if r is not None and r[5] >= min_inl and r[6] >= min_ratio:
                regs.append((i, r[0], r[1]))
        if len(regs) < 4:
            return False, len(regs), 0
        fi = np.array([r[0] for r in regs])
        RA = np.stack([r[1] for r in regs])
        cA = centre(RA, np.stack([r[2] for r in regs]))
        cB = centre(s.R[fi], s.t[fi])
        tau = tau_steps * s.steps(A)
        best = None
        for _ in range(1000):
            smp = rng.choice(len(fi), 3, replace=False)
            sc, Rs, ts = umeyama(cB[smp], cA[smp])
            if not np.isfinite(sc) or sc <= 0:
                continue
            inl = (np.linalg.norm(sc * cB @ Rs.T + ts - cA, axis=1) < tau) & (rot_angle(RA, s.R[fi] @ Rs.T) < 5)
            if best is None or inl.sum() > best.sum():
                best = inl
        for _ in range(3):
            if best is None or best.sum() < 3:
                break
            sc, Rs, ts = umeyama(cB[best], cA[best])
            best = (np.linalg.norm(sc * cB @ Rs.T + ts - cA, axis=1) < tau) & (rot_angle(RA, s.R[fi] @ Rs.T) < 5)
        if best is None or best.sum() < 4 or not apply:
            return False, len(regs), 0 if best is None else int(best.sum())
        pB = np.unique(s.pt[s.obs(B)])
        cBall = centre(s.R[fb], s.t[fb])
        s.R[fb] = s.R[fb] @ Rs.T
        s.t[fb] = -np.einsum("nij,nj->ni", s.R[fb], sc * cBall @ Rs.T + ts)
        s.X[pB] = sc * s.X[pB] @ Rs.T + ts
        s.model[fb] = A
        return True, len(regs), int(best.sum())

    def associate(s, m, frames=None, maxerr=3.0):
        par = np.arange(s.npt)
        E1, E2, SC = [], [], []
        fs = None if frames is None else set(np.asarray(frames).tolist())
        for p, (a, b) in enumerate(s.pairs):
            if s.model[a] != m or s.model[b] != m or (fs is not None and a not in fs and b not in fs):
                continue
            ka, kb = s.links(p, 0)
            for (ki, kj, i) in ((ka, kb, a), (kb, ka, b)):
                g = (s.pt[kj] >= 0) & (s.pt[ki] < 0)
                if g.any():
                    uv, z = s.proj(i, s.X[s.pt[kj[g]]])
                    e = np.linalg.norm(uv - s.uv[ki[g]], axis=1)
                    h = (e < maxerr) & (z > 0)
                    s.assign(ki[g][h], s.pt[kj[g]][h], e[h])
            pa, pb = s.pt[ka], s.pt[kb]
            g = (pa >= 0) & (pb >= 0) & (pa != pb)
            if g.any():
                ua, za = s.proj(a, s.X[pb[g]])
                ub, zb = s.proj(b, s.X[pa[g]])
                ea, eb = np.linalg.norm(ua - s.uv[ka[g]], axis=1), np.linalg.norm(ub - s.uv[kb[g]], axis=1)
                h = (ea < maxerr) & (eb < maxerr) & (za > 0) & (zb > 0)
                E1.append(pa[g][h])
                E2.append(pb[g][h])
                SC.append((ea + eb)[h])
        if E1:
            e1, e2, sc = np.concatenate(E1), np.concatenate(E2), np.concatenate(SC)
            u, v, w = np.r_[e1, e2], np.r_[e2, e1], np.r_[sc, sc]
            o = np.lexsort((w, u))
            u, v = u[o], v[o]
            f = np.unique(u, return_index=True)[1]
            best = np.full(s.npt, -1)
            best[u[f]] = v[f]
            g = (best[e1] == e2) & (best[e2] == e1) & (e1 != e2)
            par[np.maximum(e1[g], e2[g])] = np.minimum(e1[g], e2[g])
            k = np.flatnonzero(s.pt >= 0)
            s.pt[k] = par[s.pt[k]]

    def nbrs(s, i, m, w):
        return [j for j in np.flatnonzero((s.model == m) & (s.run == s.run[i])) if 0 < abs(s.rank[j] - s.rank[i]) <= w]

    def prune(s, m, tol=3.0):
        ms = s.steps(m)
        c = centre(s.R, s.t)
        far = lambda a, b: np.linalg.norm(c[a] - c[b]) > tol * ms * abs(s.rank[a] - s.rank[b])
        out = []
        for i in np.flatnonzero((s.model == m) & ~s.lock):
            nb = s.nbrs(i, m, 2)
            prev, nxt = [j for j in nb if s.rank[j] < s.rank[i]], [j for j in nb if s.rank[j] > s.rank[i]]
            if prev and nxt:
                p, n = max(prev, key=lambda j: s.rank[j]), min(nxt, key=lambda j: s.rank[j])
                if far(i, p) and far(i, n) and not far(p, n):
                    out.append(int(i))
        for i in out:
            s.unreg(i)
        return out

    def fill(s, m, min_inl=60, min_ratio=0.15, tol=2.5, w=3):
        ms = s.steps(m)
        added = []
        while True:
            prog = False
            for i in np.flatnonzero(s.model != m):
                nb = s.nbrs(i, m, w)
                if not nb:
                    continue
                s.unreg(i)
                k2, p3, _, _ = s.c2d3d(i, m)
                r = s.pnp(k2, p3)
                if r is None or r[5] < min_inl or r[6] < min_ratio:
                    continue
                c = centre(r[0][None], r[1][None])[0]
                if not (np.linalg.norm(centre(s.R[nb], s.t[nb]) - c, axis=1) / (ms * np.abs(s.rank[nb] - s.rank[i])) < tol).any():
                    continue
                s.R[i], s.t[i], s.model[i] = r[0], r[1], m
                s.assign(r[2], r[3], r[4])
                s.triangulate(i)
                added.append(int(i))
                prog = True
            if not prog:
                return added

    def merge_all(s, base, sizes):
        pending = sorted([m for m in sizes if m != base], key=lambda m: -sizes[m])
        nxt, merged, changed = int((s.model == base).sum() * 1.25) + 1, [], True
        while changed and pending:
            changed = False
            for B in list(pending):
                fb = np.flatnonzero(s.model == B)
                ok, nreg, ninl = s.merge(base, B)
                log(f"merge {B} ({len(fb)} frames) into {base}: {nreg} frames registered by PnP, {ninl} agree on one Sim(3) -> {ok}")
                if not ok:
                    continue
                pending.remove(B)
                merged.append(B)
                changed = True
                s.associate(base, fb)
                s.retri(base, np.unique(s.pt[s.obs(base, fb)]))
                nm = int((s.model == base).sum())
                if nm >= nxt:
                    s.ba(base, iters=20)
                    s.retri(base)
                    nxt = int(nm * 1.25) + 1
                else:
                    s.ba(base, free_frames=fb, budget=300000, iters=10)
                    s.retri(base, np.unique(s.pt[s.obs(base, fb)]))
        return merged

    def polish(s, base, rounds=3):
        for r in range(rounds):
            pr, fl = s.prune(base), s.fill(base)
            s.associate(base)
            s.retri(base)
            info = s.ba(base, iters=25)
            s.retri(base)
            log(f"round {r}: pruned {len(pr)}, filled {len(fl)}, registered {int((s.model == base).sum())}/{s.nf}, BA {info}")
            if not pr and not fl:
                break

    def export(s, keys, m):
        f = np.flatnonzero(s.model == m)
        fmap = np.full(s.nf, -1)
        fmap[f] = np.arange(len(f))
        k = s.obs(m)
        u, inv, cnt = np.unique(s.pt[k], return_inverse=True, return_counts=True)
        g = cnt[inv] >= 2
        k = k[g]
        u2, pinv = np.unique(s.pt[k], return_inverse=True)
        C = centre(s.R[f], s.t[f])
        up = -s.R[f][:, 1].mean(0)
        d = np.linalg.norm(np.diff(C, axis=0), axis=1)[(np.diff(s.run[f]) == 0) & (np.diff(s.rank[f]) == 1)]
        return dict(K=K.copy(), keys=[(keys[i][0], int(keys[i][1])) for i in f], R=s.R[f].copy(), C=C, X=s.X[u2].astype(np.float32),
                    obs=np.c_[fmap[s.kpf[k]], pinv, s.uv[k]].astype(np.float32), up=up / np.linalg.norm(up), step=float(np.median(d)))


def seqs(keys):
    pid = np.unique([k[0] for k in keys], return_inverse=True)[1]
    tick = np.array([k[1] for k in keys])
    run = np.cumsum(np.r_[True, (np.diff(pid) != 0) | (np.diff(tick) != EVERY)]) - 1
    rank = np.arange(len(keys)) - np.searchsorted(run, run)
    return pid, run, rank


def extend(old, keys, dev="cuda", cover=200, cache=None):
    t0, info = time.time(), {}
    okeys = [] if old is None else [(str(p), int(t)) for p, t in old["keys"]]
    have = set(okeys)
    keys = okeys + sorted({(str(p), int(t)) for p, t in keys} - have)
    n0, n = len(okeys), len(keys)
    order = sorted(range(n), key=lambda i: keys[i])
    pid, run, rank = seqs([keys[i] for i in order])
    pid[order], run[order], rank[order] = pid.copy(), run.copy(), rank.copy()
    ims = frames(keys)
    masks = np.stack([mask(im) for im in ims])
    g = glance(ims, masks, dev)
    P, kind = pairs(pid, run, rank, g, np.arange(n) >= n0)
    info |= dict(frames_old=n0, frames_new=n - n0, pairs={k: int((kind == k).sum()) for k in range(3)}, t_decode_glance=round(time.time() - t0, 1))
    log(info)
    t1 = time.time()
    if cache and os.path.exists(cache):
        mt = torch.load(cache, weights_only=False)
    else:
        need = np.unique(P)
        slot = np.full(n, -1)
        slot[need] = np.arange(len(need))
        M = Matcher(dev)
        F = M.encode(ims[need])
        torch.cuda.synchronize()
        t2 = time.time()
        mt = M.match(F, valid(masks[need], dev), slot[P])
        torch.cuda.synchronize()
        info |= dict(t_encode=round(t2 - t1, 1), t_match=round(time.time() - t2, 1), s_per_pair=round((time.time() - t2) / max(len(P), 1), 4))
        del M, F
        torch.cuda.empty_cache()
        if cache:
            torch.save([(a.astype(np.int32), b.astype(np.int32)) for a, b in mt], cache)
    t3 = time.time()
    keep, tdir = verify(kind, mt)
    info["verified"] = {k: int(sum(keep[p].any() for p in np.flatnonzero(kind == k))) for k in range(3)}
    pl, ka, kb, kpf, kuv, kpt = keypoints(P, [(a.astype(np.int64), b.astype(np.int64)) for a, b in mt], keep, old)
    del mt
    s = SfM(run, rank, P, pl, ka, kb, kpf, kuv, kpt, tdir, dev)
    info |= dict(t_verify_keypoints=round(time.time() - t3, 1), keypoints=len(kpf), links=len(pl))
    log(info)
    t4 = time.time()
    base = None
    if old is not None:
        base = 0
        s.R[:n0] = old["R"]
        s.t[:n0] = -np.einsum("nij,nj->ni", old["R"], old["C"])
        s.model[:n0], s.lock[:n0], s.anchor[0] = 0, True, 0
        s.add_points(old["X"].astype(np.float64))
        s.npt0 = s.npt
        info["attached"] = len(s.grow(np.arange(n0, n), 0, seq_only=False, cover=cover))
        log("attached to the old map:", info["attached"], "of", n - n0)
    sizes = s.reconstruct(np.flatnonzero(s.model < 0), 1)
    info["submodels"] = len(sizes)
    info["t_reconstruct"] = round(time.time() - t4, 1)
    t5 = time.time()
    if base is None:
        top = sorted(sizes, key=sizes.get)[-3:]
        agree = {A: sum(s.merge(A, B, apply=False)[2] for B in sizes if B != A) for A in top}
        base = max(agree, key=agree.get)
        info["base_agreement"] = {int(k): int(v) for k, v in agree.items()}
    info["merged"] = len(s.merge_all(base, sizes))
    s.polish(base)
    info["t_merge_polish"] = round(time.time() - t5, 1)
    out = s.export(keys, base)
    info |= dict(registered_new=int(((s.model == base) & ~s.lock).sum()), points=len(out["X"]), obs=len(out["obs"]), t_total=round(time.time() - t0, 1),
                 s_per_frame_sfm=round((time.time() - t4) / max(n - n0, 1), 3))
    log(info)
    return out, info


def save(m, path):
    torch.save(m, path)


def load(path):
    return torch.load(path, weights_only=False)
