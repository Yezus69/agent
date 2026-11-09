import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import tok, where

ACTS = {"pound": (0x008008A9, 0x0080023C), "first_person": (0x0C000227,), "jump": (0x03000880,), "idle": (0x0C400201, 0x0C400205), "walking": (0x04000440,)}


def memmap(path, key):
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(key + ".npy")
        with open(path, "rb") as f:
            f.seek(info.header_offset)
            h = f.read(30)
            f.seek(info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little"))
            version = np.lib.format.read_magic(f)
            shape, fortran, dtype = getattr(np.lib.format, f"read_array_header_{version[0]}_{version[1]}")(f)
            data = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=data, shape=shape, order="F" if fortran else "C")


class Replay:
    def __init__(self, run):
        run = Path(run)
        p = run / "learner_replay.npz"
        z = np.load(p)
        self.x, self.t = memmap(p, "x"), int(z["t"])
        self.c, self.n = self.x.shape[:2]
        rows = np.arange(max(0, self.t - self.c), self.t)
        fs = sorted(run.glob("telem/t*.npz"))
        zs = [np.load(f) for f in fs]
        tel = {c: np.concatenate([q[c] for q in zs]) for c in ("level", "pos", "action")}
        i = rows - int(fs[0].stem[1:])
        ok = (i >= 0) & (i < len(tel["level"]))
        self.rows = rows[ok]
        self.lit, self.lid = z["lit"][self.rows % self.c], z["lid"][self.rows % self.c]
        self.level, self.pos, self.action = (tel[c][i[ok]] for c in ("level", "pos", "action"))

    def frames(self, i, b):
        return torch.as_tensor(np.stack([self.x[self.rows[q] % self.c, w] for q, w in zip(i, b)]))


@torch.no_grad()
def embed(f, rep, i, b, dev, bs=2048):
    return torch.cat([f(rep.frames(i[q:q + bs], b[q:q + bs]).to(dev)).float().cpu() for q in range(0, len(i), bs)])


def sample(rep, bodies, every, rng, course=True):
    i, b = np.nonzero(rep.lit[:, bodies] & ((rep.level[:, bodies] == 9) | (not course)))
    keep = rng.random(len(i)) < 1.0 / every
    return i[keep], np.asarray(bodies)[b[keep]]


def auc(pos, neg):
    r = np.argsort(np.argsort(np.r_[pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / max(len(pos) * len(neg), 1))


def spearman(a, b):
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def knn(Q, M, k=16, largest=True):
    f = (lambda q: (q @ M.T).topk(k, -1).values.mean(-1)) if largest else (lambda q: torch.cdist(q, M).topk(k, -1, largest=False).values.mean(-1))
    return torch.cat([f(Q[q:q + 4096]) for q in range(0, len(Q), 4096)]).numpy()


def read(f, rep, mem_bodies, test_bodies, dev, rng, smooth=0.99):
    mi, mb = sample(rep, mem_bodies, 20, rng)
    M, mp = embed(f, rep, mi, mb, dev), torch.as_tensor(rep.pos[mi, mb])
    ti, tb = sample(rep, test_bodies, 8, rng)
    Q, qp = embed(f, rep, ti, tb, dev), torch.as_tensor(rep.pos[ti, tb])
    rar, true = 1.0 - knn(Q, M), knn(qp, mp, largest=False)
    z, tz = (rar - rar.mean()) / rar.std(), (np.log1p(true) - np.log1p(true).mean()) / np.log1p(true).std()
    act = rep.action[ti, tb]
    xz = rep.pos[..., [0, 2]].astype(np.float64)
    speed = np.linalg.norm(xz[np.minimum(ti + 1, len(xz) - 1), tb] - xz[ti, tb], axis=-1)
    cats = {name: np.isin(act, ids) for name, ids in ACTS.items()} | {"fast": speed > 50, "standing": speed < 1}
    X = np.stack([tz] + [m.astype(np.float64) for m in cats.values()] + [np.ones(len(tz))], 1)
    beta = np.linalg.lstsq(X, z, rcond=None)[0]
    a, c = rng.integers(0, len(Q), 400000), rng.integers(0, len(Q), 400000)
    other = (tb[a] != tb[c]) | (rep.lid[ti[a], tb[a]] != rep.lid[ti[c], tb[c]])
    d = np.linalg.norm(qp[a].numpy() - qp[c].numpy(), axis=1)
    s = (Q[a] * Q[c]).sum(1).numpy()
    peaks = []
    for b in test_bodies:
        on = rep.lit[:, b] & (rep.level[:, b] == 9)
        cut = np.flatnonzero(np.r_[True, (rep.lid[1:, b] != rep.lid[:-1, b]) | (on[1:] != on[:-1]), True])
        for s0, e0 in zip(cut[:-1], cut[1:]):
            if on[s0] and e0 - s0 >= 300:
                i = np.arange(s0, e0, 5)
                r = 1.0 - knn(embed(f, rep, i, np.full(len(i), b), dev), M)
                t = np.log1p(knn(torch.as_tensor(rep.pos[i, b]), mp, largest=False))
                er, et, pr, pt = r[0], t[0], -1e9, -1e9
                k = smooth ** 5
                for u in range(len(i)):
                    er, et = k * er + (1 - k) * r[u], k * et + (1 - k) * t[u]
                    pr, pt = max(pr, er), max(pt, et)
                peaks.append((pr, pt))
    peaks = np.asarray(peaks)
    return {"queries": len(Q), "memory": len(M), "near_far_auc": round(auc(s[other & (d < 300)][:20000], s[other & (d > 1500)][:20000]), 4),
            "spearman_rarity_vs_true": round(spearman(rar, true), 3), "place_r2": round(float(np.corrcoef(tz, z)[0, 1] ** 2), 3), "per_sd_of_true_place": round(float(beta[0]), 2),
            "beside_place": {name: round(float(v), 2) for name, v in zip(cats, beta[1:-1])}, "lives": len(peaks),
            "life_peak_spearman": round(spearman(peaks[:, 0], peaks[:, 1]), 3) if len(peaks) > 5 else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("fit", help="run whose replay sets the token statistics; its last 8 bodies are read held out")
    ap.add_argument("--test", default="", help="another run, read with half its bodies as the memory")
    ap.add_argument("--dev", default="cuda:2")
    a = ap.parse_args()
    dev, rng = torch.device(a.dev), np.random.default_rng(0)
    rep = Replay(a.fit)
    i, b = sample(rep, list(range(rep.n - 8)), 60, rng, course=False)
    v = tok(rep.frames(i, b)).reshape(-1, rep.x.shape[-1])
    stats = {"mu": v.mean(0), "sd": v.std(0).clamp(min=1e-3)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, a.out)
    mu, sd = stats["mu"].to(dev), stats["sd"].to(dev)
    senses = {"where": lambda x: where(x, mu, sd), "where_no_stats": lambda x: where(x, torch.zeros_like(mu), torch.ones_like(sd))}
    rows = {"frames_for_stats": len(i), "stats": a.out}
    for name, f in senses.items():
        rows[name] = {"held_out_bodies": read(f, rep, list(range(rep.n - 8)), list(range(rep.n - 8, rep.n)), dev, np.random.default_rng(1))}
        if a.test:
            other = Replay(a.test)
            rows[name]["other_run"] = read(f, other, list(range(other.n // 2)), list(range(other.n // 2, other.n)), dev, np.random.default_rng(1))
        print(json.dumps({name: rows[name]}), flush=True)
    json.dump(rows, open(str(a.out) + ".json", "w"), indent=1)
