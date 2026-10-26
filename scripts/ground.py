import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.motor import Flow, Res, decode, soft
from couch.agent.words import Words, canon

LAB = Path("/home/yezus/agent/runs/lab")
SOL = ("Q3-C0a-base/20261026-123710/a", "Q3-C0a-base/20261026-123710/b")
TERRA = ("Q3-body-trace/20261026-161505/learn", "Q3-body-trace/20261026-161505/twin", "Q3-body-learn/20261026-164209/learn", "Q3-body-learn/20261026-164209/twin",
         "Q3-body-learn2/20261026-165255/learn", "Q3-body-learn2/20261026-165255/twin")
PARENT = LAB / "Q3-body-parent/20261026-161423/parent/parent.pt"
TOKENS = Path("/home/yezus/agent/runs/n5/start.pt")
REPLAY = LAB / "Q3-C0-terra/20261026-135747/terra/pairs.jsonl"
W, H, JIT, FOLDS, FRACS, SAME, GAP, KINDS, HIT = 320, 240, (-2, -1, 0, 1, 2), ((0, 4), (1, 5), (2, 6), (3, 7)), (0.1, 0.25, 0.5, 1.0), 0.97, 300, 8, 32.0
STOP = set("a an the to of and on at in by up onto into toward towards from for with its it is".split())


def answers(arm):
    sol, out = arm in SOL, []
    for r in map(json.loads, open(LAB / arm / ("two" if sol else "body") / "answers.jsonl")):
        a = r["answer"]
        if sol:
            x, y, ph, ok = a.get("x"), a.get("y"), a.get("target", ""), a.get("kind") == "point"
        else:
            x, y, ph, ok = a.get("hint_x", -1), a.get("hint_y", -1), (a.get("plan") or [{}])[0].get("do", ""), bool(a.get("plan"))
        if ok and isinstance(x, int) and isinstance(y, int) and 0 <= x < W and 0 <= y < H and str(ph).strip():
            out.append({"arm": arm, "thinker": "sol" if sol else "terra", "body": int(r["body"]), "t": int(r["asked"]), "x": float(x), "y": float(y), "phrase": canon(ph), "did": r.get("did")})
    return out


class Store:
    def __init__(self, arm):
        s = LAB / arm / "store"
        self.n = json.load(open(s / "meta.json"))["n"]
        self.R = min((s / "tick.bin").stat().st_size // (8 * self.n), (s / "tok.bin").stat().st_size // (19200 * self.n), (s / "pad.bin").stat().st_size // (9 * self.n),
                     (s / "flag.bin").stat().st_size // self.n)
        self.tick = np.memmap(s / "tick.bin", np.int64, "r", shape=(self.R, self.n))
        self.tok = np.memmap(s / "tok.bin", np.int8, "r", shape=(self.R, self.n, 15, 20, 64))
        self.pad = np.memmap(s / "pad.bin", np.int8, "r", shape=(self.R, self.n, 9))
        self.flag = np.memmap(s / "flag.bin", np.uint8, "r", shape=(self.R, self.n))


class Film:
    def __init__(self, arm):
        self.files, self.cache = collections.defaultdict(list), {}
        for f in sorted((LAB / arm / "episodes").glob("e*_*.npz")):
            ft = np.load(f)["film_tick"]
            if len(ft):
                self.files[int(f.name[1:3])].append((int(ft[0]), int(ft[-1]), f))

    def has(self, b, t):
        return any(a <= t <= e for a, e, _ in self.files.get(b, []))

    def frame(self, b, t):
        for a, e, f in self.files.get(b, []):
            if a <= t <= e:
                if f not in self.cache:
                    z = np.load(f)
                    self.cache = {f: {k: z[k] for k in ("film_tick", "film_jpg", "film_off")}}
                z = self.cache[f]
                i = int(np.searchsorted(z["film_tick"], t))
                if i < len(z["film_tick"]) and z["film_tick"][i] == t:
                    return cv2.imdecode(z["film_jpg"][z["film_off"][i]:z["film_off"][i + 1]], cv2.IMREAD_COLOR)[..., ::-1].copy()
        return None


class Ground(nn.Module):
    def __init__(self, k=64, w=128, e=256, drop=0.5):
        super().__init__()
        self.drop, self.inp = nn.Dropout(drop), nn.Conv2d(k + 2, w, 1)
        self.body = nn.Sequential(Res(w, 1), Res(w, 2))
        self.key = nn.Conv2d(w, w, 1)
        self.q = nn.Sequential(nn.Linear(e, w), nn.GELU(), nn.Linear(w, w))
        self.register_buffer("pos", torch.stack(torch.meshgrid(torch.linspace(-1, 1, 15), torch.linspace(-1, 1, 20), indexing="ij"))[None])

    def forward(self, x, p):
        h = self.body(self.inp(torch.cat([self.drop(x), self.pos.expand(len(x), -1, -1, -1)], 1)))
        return (self.key(h) * self.q(p)[..., None, None]).sum(1).flatten(1) / self.key.out_channels ** 0.5


class Feat:
    def __init__(self, X, mu=None, sd=None, fit=True):
        self.X, self.mu, self.sd = X, mu, sd
        if fit and X.dtype != torch.int8:
            v = X[::max(1, len(X) // 256), X.shape[1] // 2].float().flatten(0, -2)
            self.mu, self.sd = v.mean(0), v.std(0).clamp_min(1e-3)

    def on(self, X):
        return Feat(X, self.mu, self.sd, fit=False)

    def mid(self):
        return self.X.shape[1] // 2

    def __call__(self, b, j=None):
        x = self.X[b, self.mid() if j is None else j]
        x = decode(x) if self.mu is None else (x.float() - self.mu) / self.sd
        return x.permute(0, 3, 1, 2)


def fit(X, P, Y, seed, shuffle=False, epochs=15, bs=64, lr=1e-3, wd=0.05, steps=None, walk=None):
    dev = Y.device
    torch.manual_seed(seed)
    if shuffle:
        P = P[torch.randperm(len(P), generator=torch.Generator().manual_seed(seed + 7)).to(dev)]
    feat = Feat(X)
    net = Ground(k=X.shape[-1], e=P.shape[1]).to(dev)
    steps = steps or max(300, epochs * (len(Y) // bs))
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    g = torch.Generator(device=dev).manual_seed(seed)
    for s in range(steps):
        b = torch.randint(0, len(Y), (bs,), device=dev, generator=g)
        j = torch.randint(0, X.shape[1], (bs,), device=dev, generator=g)
        if walk is not None and s == 0:
            b[0], j[0] = walk["i"], feat.mid()
            walk["before"] = probe(net, feat, P, Y, walk["i"])
        net.train()
        loss = -(soft(Y[b]) * net(feat(b, j), P[b]).log_softmax(1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if walk is not None and s == 0:
            walk["batch_loss"], walk["after1"] = round(float(loss), 4), probe(net, feat, P, Y, walk["i"])
    if walk is not None:
        walk["final"], walk["steps"] = probe(net, feat, P, Y, walk["i"]), steps
    return net.eval(), feat


@torch.no_grad()
def probe(net, feat, P, Y, i):
    net.eval()
    b = torch.tensor([i], device=Y.device)
    lp = net(feat(b), P[b]).log_softmax(1)
    c = int(((Y[i, 1] - 8) / 16).round().clamp(0, 14) * 20 + ((Y[i, 0] - 8) / 16).round().clamp(0, 19))
    xy = point(lp.exp())[0]
    return {"loss": round(float(-(soft(Y[b]) * lp).sum()), 4), "p_label_cell": round(float(lp[0, c].exp()), 4), "label_cell": c, "argmax_cell": int(lp.argmax()),
            "point": [round(float(v), 1) for v in xy], "err_px": round(float((xy - Y[i]).norm()), 1)}


@torch.no_grad()
def predict(net, feat, P, idx, pidx=None):
    net.eval()
    pidx = idx if pidx is None else pidx
    return point(torch.cat([net(feat(idx[s:s + 256]), P[pidx[s:s + 256]]).softmax(1) for s in range(0, len(idx), 256)]))


def point(p):
    pp, k = p.view(-1, 15, 20), p.argmax(1)
    i, j, n = k // 20, k % 20, torch.arange(len(p), device=p.device)
    num, den = torch.zeros(len(p), 2, device=p.device), torch.zeros(len(p), device=p.device)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ii, jj = i + di, j + dj
            w = pp[n, ii.clamp(0, 14), jj.clamp(0, 19)] * ((ii >= 0) & (ii < 15) & (jj >= 0) & (jj < 20))
            num += w[:, None] * torch.stack([jj * 16 + 8, ii * 16 + 8], 1).float()
            den += w
    return num / den[:, None]


def stats(d):
    d = np.asarray(d, np.float64).ravel()
    if not len(d):
        return {"n": 0}
    return {"n": int(len(d)), "median_px": round(float(np.median(d)), 1), "median_frac": round(float(np.median(d)) / W, 4), "hit5": round(float((d <= 0.05 * W).mean()), 4),
            "hit10": round(float((d <= 0.10 * W).mean()), 4)}


def boot(a, b, cl, reps=4000, seed=0):
    rng, u = np.random.default_rng(seed), np.unique(cl)
    rows = [np.flatnonzero(cl == c) for c in u]
    out = []
    for _ in range(reps):
        m = np.concatenate([rows[k] for k in rng.integers(0, len(u), len(u))])
        out.append(a[m].mean() - b[m].mean())
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]


def kmeans(V, k, seed=0, iters=50):
    C = V[torch.randperm(len(V), generator=torch.Generator().manual_seed(seed))[:k]].clone()
    for _ in range(iters):
        a = (V @ C.T).argmax(1)
        C = torch.stack([F.normalize(V[a == c].mean(0), dim=0) if (a == c).any() else C[c] for c in range(k)])
    return (V @ C.T).argmax(1)


def name(phrases):
    c = collections.Counter(w for p in phrases for w in set(p.replace(",", " ").split()) if w not in STOP)
    return " ".join(w for w, _ in c.most_common(3))


def pairs(ex, V):
    by = collections.defaultdict(list)
    for i, e in enumerate(ex):
        by[(e["arm"], e["body"])].append(i)
    out = []
    for l in by.values():
        l.sort(key=lambda i: ex[i]["t"])
        out += [(a, b) for a, b in zip(l, l[1:]) if ex[b]["t"] - ex[a]["t"] <= GAP and float(V[a] @ V[b]) >= SAME]
    return out


@torch.no_grad()
def carry(flow, stores, ex, P, dev):
    seg, cut = [], np.zeros(len(P), bool)
    for k, (a, b) in enumerate(P):
        st, bd, t0, t1 = stores[ex[a]["arm"]], ex[a]["body"], ex[a]["t"], ex[b]["t"]
        seg.append((torch.as_tensor(np.ascontiguousarray(st.tok[t0:t1 + 1, bd]), device=dev), torch.as_tensor(np.ascontiguousarray(st.pad[t0 - 1:t1 + 1, bd]).astype(np.int64), device=dev), t1 - t0))
        cut[k] = bool((np.asarray(st.flag[t0 + 1:t1 + 1, bd]) & 2).any())
    px = torch.tensor([[ex[a]["x"], ex[a]["y"]] for a, _ in P], device=dev)[:, None]
    vis = torch.ones(len(P), device=dev)
    for s in range(1, max(g[2] for g in seg) + 1):
        act = [k for k, g in enumerate(seg) if g[2] >= s]
        k = torch.as_tensor(act, device=dev)
        moved, v = flow.carry(px[k], torch.stack([seg[j][0][s - 1] for j in act]), torch.stack([seg[j][0][s] for j in act]), torch.stack([seg[j][1][s - 1:s + 1] for j in act]))
        px[k], vis[k] = moved, torch.minimum(vis[k], v[:, 0])
    return px[:, 0].cpu().numpy(), vis.cpu().numpy(), cut


def backoff(log, limit=50.0, wait=60, tries=30):
    for _ in range(tries):
        logs = sorted(LAB.glob("Q3-body-learn*/*/learn.log"), key=lambda p: p.stat().st_mtime)
        if not logs or time.time() - logs[-1].stat().st_mtime > 300:
            return
        try:
            p99 = float(json.loads(logs[-1].read_text().strip().splitlines()[-1]).get("ftp_p99", 0))
        except (ValueError, IndexError):
            return
        if p99 <= limit:
            return
        log({"backoff": str(logs[-1]), "ftp_p99": p99})
        time.sleep(wait)


def tilecheck(ex, films, k=12):
    out = []
    for e in ex:
        f = films[e["arm"]]
        p = LAB / e["arm"] / "two" / "tiles" / f"{e['did']}.jpg"
        if len(out) >= k or e["thinker"] != "sol" or not (f.has(e["body"], e["t"] - 3) and f.has(e["body"], e["t"] + 3)) or not p.exists():
            continue
        tile = cv2.imread(str(p))[..., ::-1][:, :W].astype(np.float32)
        m = np.ones((H, W), np.uint8)
        cv2.circle(m, (int(e["x"]), int(e["y"])), 12, 0, -1)
        d = [float(((f.frame(e["body"], e["t"] + o).astype(np.float32) - tile) ** 2)[m > 0].mean()) for o in range(-3, 4)]
        out.append({"body": e["body"], "t": e["t"], "did": e["did"], "best_offset": int(np.argmin(d)) - 3, "mse_offsets_-3..3": [round(x, 1) for x in d]})
    return out


@torch.no_grad()
def encode(frames, dev):
    from couch.agent.replay import Tokens
    from couch.perception.encoder import Eyes
    eyes, tk = Eyes(dev), Tokens().to(dev)
    tk.load_state_dict({k[7:]: v for k, v in torch.load(TOKENS, map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
    pt, q = [], []
    for f in frames:
        p, _ = eyes(f[None])
        pt.append(p[0].view(15, 20, 768))
        q.append(tk.encode(p)[0])
    del eyes
    return torch.stack(pt), torch.stack(q)


def sheet(path, rows):
    tiles = []
    for r in rows:
        im = cv2.resize(np.ascontiguousarray(r["img"][..., ::-1]), (2 * W, 2 * H), interpolation=cv2.INTER_NEAREST)
        for (x, y), col, rad in r["marks"]:
            cv2.circle(im, (int(round(2 * x)), int(round(2 * y))), rad, col, 3)
        for k, (s, col) in enumerate(r["text"]):
            for c, th in (((0, 0, 0), 4), (col, 2)):
                cv2.putText(im, s[:58], (8, 24 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, th)
        tiles.append(im)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--trace", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    out, dev = Path(a.out), torch.device(a.device)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    logf = open(out / "ground.log", "a")

    def log(d):
        s = json.dumps(d)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    backoff(log)
    arms = SOL + TERRA
    stores, films = {x: Store(x) for x in arms}, {x: Film(x) for x in arms}
    raw = [e for x in arms for e in answers(x)]
    ex = [e for e in raw if 2 <= e["t"] < stores[e["arm"]].R - 2 and int(stores[e["arm"]].tick[e["t"], e["body"]]) == e["t"]]
    log({"stage": "data", "answers_with_points": len(raw), "used": len(ex), "dropped_outside_store": len(raw) - len(ex),
         "per_arm": {x: sum(e["arm"] == x for e in ex) for x in arms}, "sol": sum(e["thinker"] == "sol" for e in ex), "terra": sum(e["thinker"] == "terra" for e in ex)})
    words = Words(dev)
    uniq = sorted({e["phrase"] for e in ex})
    table = torch.cat([words.embed(uniq[s:s + 128]) for s in range(0, len(uniq), 128)])
    del words
    torch.cuda.empty_cache()
    pid = {p: i for i, p in enumerate(uniq)}
    V = table[[pid[e["phrase"]] for e in ex]].to(dev)
    X = torch.as_tensor(np.stack([np.stack([stores[e["arm"]].tok[e["t"] + o, e["body"]] for o in JIT]) for e in ex]), device=dev)
    Y = torch.tensor([[e["x"], e["y"]] for e in ex], device=dev)
    body, thinker = np.array([e["body"] for e in ex]), np.array([e["thinker"] for e in ex])
    clus = np.array([f"{e['arm']}:{e['body']}" for e in ex])
    kind = kmeans(V.cpu(), KINDS).numpy()
    kinds = {c: f"k{c} " + name([ex[i]["phrase"] for i in np.flatnonzero(kind == c)]) for c in range(KINDS)}
    log({"stage": "phrases", "unique": len(uniq), "dim": int(table.shape[1]), "kinds": {kinds[c]: int((kind == c).sum()) for c in range(KINDS)}})
    seeds = list(range(1 if a.trace else a.seeds))
    folds = FOLDS[:1] if a.trace else FOLDS
    fracs = (1.0,) if a.trace else FRACS
    steps = 200 if a.trace else None

    if a.trace:
        tr = np.flatnonzero(~np.isin(body, FOLDS[0]))
        i = next(int(k) for k in tr if ex[k]["thinker"] == "sol" and films[ex[k]["arm"]].has(ex[k]["body"], ex[k]["t"] + 3) and films[ex[k]["arm"]].has(ex[k]["body"], ex[k]["t"] - 3)
                 and (LAB / ex[k]["arm"] / "two" / "tiles" / f"{ex[k]['did']}.jpg").exists())
        e, st = ex[i], stores[ex[i]["arm"]]
        frs = [films[e["arm"]].frame(e["body"], e["t"] + o) for o in (-1, 0, 1)]
        p768, q = encode(frs, dev)
        eq = [[round(float((q[k].cpu().numpy() == st.tok[e["t"] + o, e["body"]]).mean()), 4) for o in (-1, 0, 1)] for k in range(3)]
        mad = [[round(float(np.abs(q[k].cpu().numpy().astype(np.float32) - st.tok[e["t"] + o, e["body"]]).mean()), 3) for o in (-1, 0, 1)] for k in range(3)]
        log({"walk": "1 frame", "arm": e["arm"], "body": e["body"], "tick": e["t"], "did": e["did"], "thinker": e["thinker"], "label_px": [e["x"], e["y"]], "phrase": e["phrase"],
             "film_frame_hw": list(frs[1].shape), "film_frame_mean_rgb": [round(float(v), 1) for v in frs[1].reshape(-1, 3).mean(0)]})
        log({"walk": "2 tokens", "reencoded_dinov3_patches": list(p768.shape[1:]), "pca64_int8": list(q.shape[1:]),
             "rows=film t-1,t,t+1; cols=store t-1,t,t+1: share equal int8": eq, "mean abs int8 diff": mad,
             "store_tok_sha1": hashlib.sha1(np.ascontiguousarray(st.tok[e["t"], e["body"]]).tobytes()).hexdigest()[:12], "X_row_sha1": hashlib.sha1(X[i, 2].cpu().numpy().tobytes()).hexdigest()[:12],
             "store_tick_row": int(st.tick[e["t"], e["body"]])})
        log({"walk": "2b ask frame (tile left half) vs film frames t-3..t+3", "tiles": tilecheck([x for x in ex if x["arm"] == e["arm"]], films)})
        log({"walk": "3 phrase", "canon": e["phrase"], "embedding_dim": int(V.shape[1]), "norm": round(float(V[i].norm()), 4), "first4": [round(float(v), 4) for v in V[i, :4]]})
        walk = {"i": int(np.flatnonzero(tr == i)[0])}
        trt = torch.as_tensor(tr, device=dev)
        fit(X[trt], V[trt], Y[trt], 0, steps=steps, walk=walk)
        log({"walk": "4-7 head, loss, update, changed prediction", "thinker_point": [e["x"], e["y"]], "before_training": walk["before"], "first_batch_loss": walk["batch_loss"],
             "after_one_update": walk["after1"], f"after_{walk['steps']}_updates": walk["final"]})

    res = {"head": {}, "shuffled": {}}
    full = {m: np.full((len(seeds), len(ex)), np.nan) for m in ("head", "shuffled", "swap")}
    fullxy = {m: np.full((len(seeds), len(ex), 2), np.nan, np.float32) for m in ("head", "shuffled")}
    prior = np.full(len(ex), np.nan)
    models = {}
    for f, held in enumerate(folds):
        backoff(log)
        te, tr0 = np.flatnonzero(np.isin(body, held)), np.flatnonzero(~np.isin(body, held))
        tet = torch.as_tensor(te, device=dev)
        pxy = point(soft(Y[torch.as_tensor(tr0, device=dev)]).mean(0, keepdim=True))[0]
        prior[te] = (pxy[None] - Y[tet]).norm(dim=1).cpu().numpy()
        for fr in fracs:
            tr = np.sort(np.random.default_rng(100 + f).permutation(tr0)[:max(16, int(round(fr * len(tr0))))])
            trt = torch.as_tensor(tr, device=dev)
            for s in seeds:
                for m in ("head", "shuffled"):
                    net, feat = fit(X[trt], V[trt], Y[trt], s, shuffle=m == "shuffled", steps=steps)
                    xy = predict(net, feat.on(X), V, tet)
                    d = (xy - Y[tet]).norm(dim=1).cpu().numpy()
                    res[m].setdefault(fr, {}).setdefault(s, {})[f] = d
                    if fr == 1.0:
                        full[m][s, te], fullxy[m][s, te] = d, xy.cpu().numpy()
                        if m == "head":
                            models[(f, s)] = (net, feat)
                            perm = tet[torch.randperm(len(tet), generator=torch.Generator().manual_seed(s)).to(dev)]
                            full["swap"][s, te] = (predict(net, feat.on(X), V, tet, perm) - Y[tet]).norm(dim=1).cpu().numpy()
                log({"stage": "fold", "fold": f, "held_bodies": list(held), "frac": fr, "train": len(tr), "test": len(te), "seed": s,
                     "hit10": {m: round(float((res[m][fr][s][f] <= HIT).mean()), 4) for m in ("head", "shuffled")}})

    tested = ~np.isnan(full["head"][0])
    hit = {m: (full[m][:, tested] <= HIT).mean(0) for m in full}
    summary = {"split": "held-out body index, folds " + str(folds) + " over all arms", "examples": int(tested.sum()), "clusters": int(len(np.unique(clus[tested]))), "seeds": len(seeds),
               "head": stats(full["head"][:, tested]), "shuffled": stats(full["shuffled"][:, tested]), "prior": stats(prior[tested]), "head_test_phrases_swapped": stats(full["swap"][:, tested]),
               "per_seed_hit10": {m: [round(float((full[m][s, tested] <= HIT).mean()), 4) for s in seeds] for m in ("head", "shuffled")},
               "ci95_hit10_head_minus_shuffled": boot(hit["head"], hit["shuffled"], clus[tested]),
               "ci95_hit10_head_minus_prior": boot(hit["head"], (prior[tested] <= HIT).astype(float), clus[tested])}
    summary["by_thinker"] = {th: {m: stats(full[m][:, tested & (thinker == th)]) for m in ("head", "shuffled")} | {"prior": stats(prior[tested & (thinker == th)])} for th in ("sol", "terra")}
    summary["by_kind"] = {kinds[c]: {m: stats(full[m][:, tested & (kind == c)]) for m in ("head", "shuffled")} | {"prior": stats(prior[tested & (kind == c)])} for c in range(KINDS)}
    summary["curve"] = {str(fr): {m: stats(np.concatenate([res[m][fr][s][f] for s in seeds for f in range(len(folds))])) for m in ("head", "shuffled")}
                        | {"train_labels_per_fold": int(round(np.mean([max(16, int(round(fr * np.sum(~np.isin(body, h))))) for h in folds])))} for fr in fracs}
    log({"stage": "summary", **summary})

    cross = {}
    for src, dst in ((("sol", "terra"), ("terra", "sol")) if not a.trace else ()):
        backoff(log)
        tr, te = torch.as_tensor(np.flatnonzero(thinker == src), device=dev), torch.as_tensor(np.flatnonzero(thinker == dst), device=dev)
        row = {"train": int(len(tr)), "test": int(len(te))}
        for m in ("head", "shuffled"):
            ds = []
            for s in seeds:
                net, feat = fit(X[tr], V[tr], Y[tr], s, shuffle=m == "shuffled")
                ds.append((predict(net, feat.on(X), V, te) - Y[te]).norm(dim=1).cpu().numpy())
            row[m] = stats(np.concatenate(ds))
        row["prior"] = stats((point(soft(Y[tr]).mean(0, keepdim=True))[0][None] - Y[te]).norm(dim=1).cpu().numpy())
        cross[f"{src}->{dst}"] = row
        log({"stage": "cross", f"{src}->{dst}": row})

    backoff(log)
    P = pairs(ex, V)
    flow = Flow(json.load(open(LAB / SOL[0] / "store" / "meta.json"))["factors"]).to(dev).eval()
    flow.load_state_dict(torch.load(PARENT, map_location="cpu", weights_only=False)["flow"])
    later, hd, stale, fl, fxy, ok = {"pairs": len(P), "same_cos": SAME, "gap_ticks_max": GAP}, None, None, None, None, None
    if P:
        A, B = np.array([p[0] for p in P]), np.array([p[1] for p in P])
        ok = np.isin(body[B], np.concatenate([np.array(h) for h in folds]))
        gap = np.array([ex[b]["t"] - ex[a]["t"] for a, b in P])
        fxy, fvis, fcut = carry(flow, stores, ex, P, dev)
        hd, hd_b = np.full((len(seeds), len(P)), np.nan), np.full((len(seeds), len(P)), np.nan)
        for s in seeds:
            for f, held in enumerate(folds):
                m = np.isin(body[B], held)
                if m.any():
                    net, feat = models[(f, s)]
                    idx, pa = torch.as_tensor(B[m], device=dev), torch.as_tensor(A[m], device=dev)
                    hd[s, m] = (predict(net, feat.on(X), V, idx, pa) - Y[idx]).norm(dim=1).cpu().numpy()
                    hd_b[s, m] = (predict(net, feat.on(X), V, idx) - Y[idx]).norm(dim=1).cpu().numpy()
        yb = Y[torch.as_tensor(B, device=dev)].cpu().numpy()
        stale = np.linalg.norm(Y[torch.as_tensor(A, device=dev)].cpu().numpy() - yb, axis=1)
        fl = np.linalg.norm(fxy - yb, axis=1)
        on = (fxy[:, 0] >= 0) & (fxy[:, 0] < W) & (fxy[:, 1] >= 0) & (fxy[:, 1] < H)
        h10 = (hd[:, ok] <= HIT).mean(0)
        best = max((("stale", stale), ("flow", fl)), key=lambda kv: (kv[1][ok] <= HIT).mean())
        pc = np.array([f"{ex[b]['arm']}:{ex[b]['body']}" for b in B])[ok]
        exact = np.array([ex[x]["phrase"] == ex[y]["phrase"] for x, y in P])
        later |= {"tested": int(ok.sum()), "clusters": int(len(np.unique(pc))), "gap_s_p10_p50_p90": [round(float(v) / 10, 1) for v in np.percentile(gap[ok], (10, 50, 90))],
                  "pairs_2_to_10_s": int(((gap >= 20) & (gap <= 100)).sum()), "exact_phrase": int(exact.sum()), "thinker": dict(collections.Counter(thinker[B[ok]].tolist())),
                  "head_earlier_phrase": stats(hd[:, ok]), "head_later_phrase": stats(hd_b[:, ok]), "stale": stats(stale[ok]), "flow": stats(fl[ok]),
                  "flow_vis_below_0.5": round(float((fvis[ok] < 0.5).mean()), 4), "flow_off_frame": round(float((~on[ok]).mean()), 4), "cut_between": round(float(fcut[ok].mean()), 4),
                  "better_carry": best[0], "ci95_hit10_head_minus_better_carry": boot(h10, (best[1][ok] <= HIT).astype(float), pc),
                  "no_cut": {"n": int((ok & ~fcut).sum()), "head": stats(hd[:, ok & ~fcut]), "stale": stats(stale[ok & ~fcut]), "flow": stats(fl[ok & ~fcut])},
                  "exact_only": {"n": int((ok & exact).sum()), "head": stats(hd[:, ok & exact]), "stale": stats(stale[ok & exact]), "flow": stats(fl[ok & exact])}}
    log({"stage": "later", **later})

    ceiling = {}
    if REPLAY.exists():
        d = [np.hypot(r["sol"]["x"] - r["other"]["x"], r["sol"]["y"] - r["other"]["y"]) for r in map(json.loads, open(REPLAY)) if r["sol"].get("kind") == "point" and r["other"].get("kind") == "point"]
        ceiling = {"source": str(REPLAY.relative_to(LAB)), "terra_vs_sol_same_frames": stats(d)}
        log({"stage": "ceiling", **ceiling})

    backoff(log)
    filmed = np.flatnonzero(tested & np.array([films[e["arm"]].has(e["body"], e["t"]) for e in ex]))
    wide = {}
    if len(filmed) and not a.trace:
        order = np.array(sorted(filmed, key=lambda i: (ex[i]["arm"], ex[i]["body"], ex[i]["t"])))
        p768, q64 = encode([films[ex[i]["arm"]].frame(ex[i]["body"], ex[i]["t"]) for i in order], dev)
        idx = torch.as_tensor(order, device=dev)
        X64, F64, X768, Vf, Yf, ob = X[idx][:, 2:3], q64[:, None], p768[:, None], V[idx], Y[idx], body[order]
        wide = {"n": int(len(order)), "film_pca64_mean_abs_int8_diff_to_store": round(float((q64.float() - X64[:, 0].float()).abs().mean()), 3)}
        for nm, XX, shuf in (("store_tok64_nojit", X64, False), ("film_pca64", F64, False), ("film_dino768", X768, False), ("film_dino768_shuffled", X768, True)):
            ds = []
            for s in seeds:
                for f, held in enumerate(folds):
                    te, tr = torch.as_tensor(np.flatnonzero(np.isin(ob, held)), device=dev), torch.as_tensor(np.flatnonzero(~np.isin(ob, held)), device=dev)
                    net, feat = fit(XX[tr], Vf[tr], Yf[tr], s, shuffle=shuf)
                    ds.append((predict(net, feat.on(XX), Vf, te) - Yf[te]).norm(dim=1).cpu().numpy())
            wide[nm] = stats(np.concatenate(ds))
        log({"stage": "dino768_filmed_bodies", **wide})
        del p768, X768, q64, F64
        torch.cuda.empty_cache()

    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(filmed, min(24, len(filmed)), replace=False), key=lambda i: (ex[i]["arm"], ex[i]["body"], ex[i]["t"])) if len(filmed) else []
    rows = []
    for i in pick:
        e = ex[i]
        rows.append({"img": films[e["arm"]].frame(e["body"], e["t"]), "marks": [((e["x"], e["y"]), (0, 0, 255), 12), (tuple(fullxy["head"][0, i]), (255, 255, 0), 9), (tuple(fullxy["shuffled"][0, i]), (0, 200, 255), 6)],
                     "text": [(f"{e['thinker']} {e['arm'].split('/')[0][3:]} {e['arm'].split('/')[-1]} b{e['body']} t{e['t']}", (255, 255, 255)), (e["phrase"], (0, 255, 255)),
                              (f"head {full['head'][0, i]:.0f}px  shuffled {full['shuffled'][0, i]:.0f}px", (255, 255, 0))]})
    if rows:
        sheet(out / "sheet.jpg", rows)
    if P:
        fp = [k for k, (x, y) in enumerate(P) if ok[k] and films[ex[x]["arm"]].has(ex[x]["body"], ex[x]["t"]) and films[ex[y]["arm"]].has(ex[y]["body"], ex[y]["t"])]
        rows = []
        for k in (rng.choice(fp, min(6, len(fp)), replace=False) if fp else []):
            (x, y), f = P[k], next(j for j, h in enumerate(folds) if body[P[k][1]] in h)
            ea, eb = ex[x], ex[y]
            net, feat = models[(f, 0)]
            hxy = predict(net, feat.on(X), V, torch.tensor([y], device=dev), torch.tensor([x], device=dev))[0].cpu().numpy()
            rows.append({"img": films[ea["arm"]].frame(ea["body"], ea["t"]), "marks": [((ea["x"], ea["y"]), (0, 0, 255), 12)],
                         "text": [(f"EARLIER {ea['thinker']} b{ea['body']} t{ea['t']}", (255, 255, 255)), (ea["phrase"], (0, 255, 255))]})
            rows.append({"img": films[eb["arm"]].frame(eb["body"], eb["t"]), "marks": [((eb["x"], eb["y"]), (0, 0, 255), 12), ((ea["x"], ea["y"]), (255, 0, 255), 9), (tuple(fxy[k]), (0, 140, 255), 9), (tuple(hxy), (255, 255, 0), 9)],
                         "text": [(f"LATER +{(eb['t'] - ea['t']) / 10:.1f}s {eb['phrase']}", (255, 255, 255)), (f"head {hd[0, k]:.0f}  stale {stale[k]:.0f}  flow {fl[k]:.0f} px", (255, 255, 0))]})
        if rows:
            sheet(out / "pairs_sheet.jpg", rows)
    verdict = {}
    if not a.trace:
        verdict = {"a_head_hit10_ge_0.6": summary["head"]["hit10"] >= 0.6, "b_head_minus_shuffled_hit10_ge_0.2": summary["head"]["hit10"] - summary["shuffled"]["hit10"] >= 0.2,
                   "c_later_head_minus_better_carry_hit10_ge_0.2": bool(P) and later["head_earlier_phrase"]["hit10"] - later[later["better_carry"]]["hit10"] >= 0.2}
        verdict["pass"] = all(verdict.values())
    json.dump({"summary": summary, "cross": cross, "later": later, "ceiling": ceiling, "dino768": wide, "kinds": {str(k): v for k, v in kinds.items()}, "verdict": verdict, "trace": bool(a.trace)},
              open(out / "ground.json", "w"), indent=1)
    log({"stage": "done", "verdict": verdict})


if __name__ == "__main__":
    main()
