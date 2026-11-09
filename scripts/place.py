import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import Net, Place, fit_state, place_loss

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
        self.rows = np.arange(max(0, self.t - self.c), self.t)
        k = self.rows % self.c
        self.lit, self.lid = z["lit"][k], z["lid"][k]
        fs = sorted(run.glob("telem/t*.npz"))
        k0 = int(fs[0].stem[1:])
        zs = [np.load(f) for f in fs]
        tel = {c: np.concatenate([q[c] for q in zs]) for c in ("level", "pos", "action")}
        i = self.rows - k0
        ok = (i >= 0) & (i < len(tel["level"]))
        self.rows, self.lit, self.lid = self.rows[ok], self.lit[ok], self.lid[ok]
        self.level, self.pos, self.action = (tel[c][i[ok]] for c in ("level", "pos", "action"))
        self.segs = []
        for b in range(self.n):
            good = self.lit[:, b]
            cut = np.flatnonzero(np.r_[True, (self.lid[1:, b] != self.lid[:-1, b]) | ~good[1:] | ~good[:-1], True])
            self.segs += [(b, int(s), int(e)) for s, e in zip(cut[:-1], cut[1:]) if e - s >= 300 and good[s]]

    def frames(self, i, b):
        return torch.as_tensor(np.stack([self.x[self.rows[q] % self.c, w] for q, w in zip(i, b)]))

    def batch(self, rng, lives, per, bodies, far=30):
        segs = [s for s in self.segs if s[0] in bodies]
        w = np.array([e - s for _, s, e in segs], np.float64)
        pick = rng.choice(len(segs), size=lives, p=w / w.sum())
        i, j, b, life = [], [], [], []
        for q, k in enumerate(pick):
            body, s, e = segs[k]
            a = rng.integers(s, e - far, per)
            i += list(a)
            j += list(a + rng.integers(1, far + 1, per))
            b += [body] * per
            life += [q] * per
        return self.frames(i, b), self.frames(j, b), torch.as_tensor(life), torch.as_tensor(np.asarray(i))


@torch.no_grad()
def embed(f, rep, i, b, dev, bs=2048):
    return torch.cat([f(rep.frames(i[q:q + bs], b[q:q + bs]).to(dev)).float().cpu() for q in range(0, len(i), bs)])


def sample(rep, bodies, every, rng):
    i, b = np.nonzero(rep.lit[:, bodies] & (rep.level[:, bodies] == 9))
    keep = rng.random(len(i)) < 1.0 / every
    return i[keep], np.asarray(bodies)[b[keep]]


def auc(pos, neg):
    r = np.argsort(np.argsort(np.r_[pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / max(len(pos) * len(neg), 1))


def spearman(a, b):
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def read(f, rep, mem_bodies, test_bodies, dev, rng, k=16):
    mi, mb = sample(rep, mem_bodies, 20, rng)
    ti, tb = sample(rep, test_bodies, 8, rng)
    M, Q = embed(f, rep, mi, mb, dev), embed(f, rep, ti, tb, dev)
    mp, qp = torch.as_tensor(rep.pos[mi, mb]), torch.as_tensor(rep.pos[ti, tb])
    rar = torch.cat([1.0 - (Q[q:q + 4096] @ M.T).topk(k, -1).values.mean(-1) for q in range(0, len(Q), 4096)]).numpy()
    true = torch.cat([torch.cdist(qp[q:q + 4096], mp).topk(k, -1, largest=False).values.mean(-1) for q in range(0, len(Q), 4096)]).numpy()
    z = (rar - rar.mean()) / rar.std()
    act = rep.action[ti, tb]
    xz = rep.pos[..., [0, 2]].astype(np.float64)
    speed = np.linalg.norm(xz[np.minimum(ti + 1, len(xz) - 1), tb] - xz[ti, tb], axis=-1)
    q90, q99 = np.quantile(true, [0.9, 0.99])
    cats = {"new_ground_top10": true > q90, "new_ground_top1": true > q99, "familiar_ground": true < np.median(true), "standing": speed < 1, "fast": speed > 50}
    cats |= {name: np.isin(act, ids) for name, ids in ACTS.items()}
    a, c = rng.integers(0, len(Q), 400000), rng.integers(0, len(Q), 400000)
    other = (tb[a] != tb[c]) | (rep.lid[ti[a], tb[a]] != rep.lid[ti[c], tb[c]])
    d = np.linalg.norm(qp[a].numpy() - qp[c].numpy(), axis=1)
    s = (Q[a] * Q[c]).sum(1).numpy()
    return {"queries": len(Q), "memory": len(M), "near_far_auc": round(auc(s[other & (d < 300)][:20000], s[other & (d > 1500)][:20000]), 4), "spearman_rarity_vs_true": round(spearman(rar, true), 3),
            "rarity_z": {name: [round(float(z[m].mean()), 2), round(float(m.mean()), 3)] for name, m in cats.items()}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("train")
    ap.add_argument("--test", default="")
    ap.add_argument("--net", default="", help="a one network whose frame embedding is read beside the place sense")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lives", type=int, default=32)
    ap.add_argument("--per", type=int, default=16)
    ap.add_argument("--far", type=int, default=30)
    ap.add_argument("--gap", type=int, default=150)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--dev", default="cuda:2")
    a = ap.parse_args()
    dev, rng = torch.device(a.dev), np.random.default_rng(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = Replay(a.train)
    tr, te = list(range(0, rep.n - 8)), list(range(rep.n - 8, rep.n))
    other = Replay(a.test) if a.test else None
    f = Place().to(dev)
    opt = torch.optim.AdamW(f.parameters(), lr=3e-4, weight_decay=1e-4)
    log = []

    def reads(g, name):
        if isinstance(g, torch.nn.Module):
            g.eval()
        row = {"sense": name, "held_out_bodies": read(g, rep, tr, te, dev, np.random.default_rng(1))}
        if other is not None:
            half = other.n // 2
            row["other_run"] = read(g, other, list(range(half)), list(range(half, other.n)), dev, np.random.default_rng(1))
        return row

    print(json.dumps(reads(f, "untrained") | {"segments": len(rep.segs)}), flush=True)
    if a.net:
        s = torch.load(a.net, map_location=dev, weights_only=False)
        net = Net(s["cfg"]["size"], ctx=s["cfg"]["ctx"]).to(dev)
        fit_state(net, s["net"])
        net.eval()
        print(json.dumps(reads(lambda x: torch.nn.functional.normalize(net.gemb(x).float(), dim=-1), "frame embedding of the one network")), flush=True)
    for step in range(1, a.steps + 1):
        f.train()
        xa, xp, life, tick = rep.batch(rng, a.lives, a.per, tr, a.far)
        with torch.autocast("cuda", torch.bfloat16):
            za, zp = f(xa.to(dev)), f(xp.to(dev))
        loss = place_loss(za, zp, life.to(dev), tick.to(dev), a.temp, a.gap)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == a.steps:
            row = reads(f, "place") | {"step": step, "loss": round(float(loss), 4)}
            log.append(row)
            print(json.dumps(row), flush=True)
            torch.save({"net": f.state_dict(), "log": log, "train": a.train, "args": vars(a)}, out / "place.pt")
