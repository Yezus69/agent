import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
SCENES = ("outside", "inside", "course")
FAIL = 0.25


def split(run, ep):
    h = int(hashlib.md5(f"{run}/{ep}".encode()).hexdigest(), 16) % 100
    return "test" if h < 10 else "val" if h < 15 else "train"


def labels(z):
    ft = z["film_tick"]
    k = np.maximum(np.searchsorted(z["tick"], ft, "right") - 1, 0)
    sc = np.array([SCENES.index(s) if s in SCENES else 0 for s in z["scene"][k]], np.int8)
    w = np.ones(len(ft), np.float32)
    s = 0
    while s < len(sc):
        e = s + 1
        while e < len(sc) and (sc[e] == 2) == (sc[s] == 2):
            e += 1
        if sc[s] < 2 and not (e < len(sc) and sc[e] == 2):
            w[s:e] = FAIL
        s = e
    return sc, w


def index(whole, castle, runs_root, minimum=64):
    seqs = []
    for run, only_castle in [(r, False) for r in whole] + [(r, True) for r in castle]:
        name = Path(run).resolve().relative_to(runs_root).as_posix()
        for p in sorted((Path(run) / "episodes").glob("e*.npz")):
            z = np.load(p)
            if len(z["film_tick"]) < minimum or np.any(np.diff(z["film_tick"]) != 1):
                continue
            sc, _ = labels(z)
            cuts = [(0, len(sc))]
            if only_castle:
                edge = np.flatnonzero(np.diff(np.r_[0, (sc < 2).astype(int), 0]))
                cuts = [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a >= minimum]
            for a, b in cuts:
                seqs.append({"key": f"{name.replace('/', '_')}_{p.stem}_{a:05d}", "run": name, "path": str(p), "a": int(a), "b": int(b), "T": int(b - a), "split": split(name, p.stem), "castle_only": only_castle})
    return seqs


def encoder(dev):
    from couch.agent.signals import Eyes

    return Eyes(dev, (240, 320), batch_size=128)


def encode(eyes, frames, bs=128):
    for i in range(0, len(frames), bs):
        yield eyes(frames[i:i + bs])


def fit_pca(eyes, seqs, every, dim, dev):
    import torch

    from couch.agent.film import jpegs

    s1, s2, n = torch.zeros(768, dtype=torch.float64, device=dev), torch.zeros(768, 768, dtype=torch.float64, device=dev), 0
    for s in seqs:
        if s["split"] != "train":
            continue
        z = np.load(s["path"])
        idx = np.arange(s["a"], s["b"], every)
        for p, _ in encode(eyes, jpegs(z, idx)):
            x = p.double().flatten(0, 1)
            s1 += x.sum(0)
            s2 += x.T @ x
            n += len(x)
    mean = s1 / n
    lam, V = torch.linalg.eigh(s2 / n - torch.outer(mean, mean))
    lam, V = lam.flip(0), V.flip(1)
    return {"mean": mean.float().cpu(), "W": (V[:, :dim] / lam[:dim].sqrt()).float().cpu(), "explained": float(lam[:dim].sum() / lam.sum()), "tokens": n}


def data(a):
    import torch

    from couch.agent.film import jpegs

    runs_root = Path(a.runs_root).resolve()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    seqs = index(a.whole, a.castle, runs_root)
    (out / "index.json").write_text(json.dumps(seqs, indent=0))
    eyes = encoder(dev)
    t0 = time.time()
    if not (out / "pca.pt").exists():
        pca = fit_pca(eyes, seqs, a.pca_every, a.dim, dev)
        torch.save(pca, out / "pca.pt")
        print(json.dumps({"pca_explained": pca["explained"], "pca_tokens": pca["tokens"], "s": round(time.time() - t0)}), flush=True)
    pca = torch.load(out / "pca.pt")
    mean, W = pca["mean"].to(dev), pca["W"].to(dev)
    todo = [s for s in seqs if not (out / f"{s['key']}.npz").exists()]

    def load(s):
        z = np.load(s["path"])
        sc, w = labels(z)
        sl = slice(s["a"], s["b"])
        return s, jpegs(z, np.arange(s["a"], s["b"])), {"pad": z["film_pad"][sl].astype(np.int8), "babble": z["film_babble"][sl], "tick": z["film_tick"][sl], "scene": sc[sl], "weight": w[sl]}

    frames_done = 0
    with ThreadPoolExecutor(2) as ex:
        fut = ex.submit(load, todo[0]) if todo else None
        for j in range(len(todo)):
            s, frames, meta = fut.result()
            if j + 1 < len(todo):
                fut = ex.submit(load, todo[j + 1])
            tok = np.lib.format.open_memmap(out / f"{s['key']}.npy", "w+", np.float16, (len(frames), 15, 20, a.dim))
            cls = np.zeros((len(frames), 768), np.float16)
            i = 0
            for p, c in encode(eyes, frames):
                tok[i:i + len(p)] = ((p.float() - mean) @ W).half().view(len(p), 15, 20, -1).cpu().numpy()
                cls[i:i + len(p)] = c.cpu().numpy()
                i += len(p)
            tok.flush()
            del tok
            np.save(out / f"{s['key']}_cls.npy", cls)
            np.savez(out / f"{s['key']}.npz", **meta)
            frames_done += len(frames)
            print(json.dumps({"seq": j + 1, "of": len(todo), "key": s["key"], "frames": frames_done, "fps": round(frames_done / (time.time() - t0)), "min": round((time.time() - t0) / 60, 1)}), flush=True)
            if (time.time() - t0) / 60 > a.budget:
                print(json.dumps({"stopped": "budget", "left": len(todo) - j - 1}), flush=True)
                break


def sequences(root, shift_seed=None):
    rng = np.random.default_rng(shift_seed)
    seqs = [s for s in json.loads((root / "index.json").read_text()) if (root / f"{s['key']}.npz").exists()]
    for s in seqs:
        m = np.load(root / f"{s['key']}.npz")
        s |= {k: m[k] for k in m.files}
        s["tok"] = np.load(root / f"{s['key']}.npy", mmap_mode="r")
        s["real"], s["realb"] = s["pad"], s["babble"]
        if shift_seed is not None and s["split"] == "train":
            k = int(rng.integers(s["T"] // 10, s["T"] - s["T"] // 10))
            s["pad"], s["babble"], s["shift"] = np.roll(s["pad"], k, 0), np.roll(s["babble"], k), k
    return seqs


def prev_of(pad):
    p = np.zeros_like(pad)
    p[0, 0] = 12
    p[1:] = pad[:-1]
    return p


class Lanes:
    def __init__(self, seqs, B, L, seed):
        self.seqs, self.B, self.L, self.rng = seqs, B, L, np.random.default_rng(seed)
        self.queue, self.cur, self.pos, self.epoch = [], [None] * B, np.zeros(B, int), 0
        self.pool = ThreadPoolExecutor(8)

    def pick(self):
        if not self.queue:
            self.queue, self.epoch = list(self.rng.permutation(len(self.seqs))), self.epoch + 1
        return self.seqs[self.queue.pop()]

    def chunk(self, s, a):
        L, b = self.L, min(self.L, s["T"] - a)
        tok = np.zeros((L, 15, 20, s["tok"].shape[-1]), np.float16)
        tok[:b] = s["tok"][a:a + b]
        pad, prev = np.zeros((L, s["pad"].shape[1]), np.int64), np.zeros((L, s["pad"].shape[1]), np.int64)
        pad[:b], prev[:b] = s["pad"][a:a + b], prev_of(s["pad"])[a:a + b]
        w = np.zeros(L, np.float32)
        w[:b] = s["weight"][a:a + b] * ~s["babble"][a:a + b]
        return tok, prev, pad, w

    def __call__(self):
        reset = np.zeros(self.B, bool)
        jobs = []
        for b in range(self.B):
            if self.cur[b] is None or self.pos[b] >= self.cur[b]["T"]:
                self.cur[b], self.pos[b], reset[b] = self.pick(), 0, True
            jobs.append((self.cur[b], self.pos[b]))
            self.pos[b] += self.L
        out = list(self.pool.map(lambda j: self.chunk(*j), jobs))
        return [np.stack([o[k] for o in out], 1) for k in range(4)] + [reset]


def evaluate(net, seqs, dev, L=256, G=32):
    import torch
    import torch.nn.functional as F

    rows = []
    net.eval()
    seqs = sorted(seqs, key=lambda s: s["T"])
    for g in range(0, len(seqs), G):
        grp = seqs[g:g + G]
        T = max(s["T"] for s in grp)
        h = None
        for a in range(0, T, L):
            b = min(L, T - a)
            tok = np.zeros((b, len(grp), 15, 20, grp[0]["tok"].shape[-1]), np.float16)
            prev = np.zeros((b, len(grp), grp[0]["real"].shape[1]), np.int64)
            for j, s in enumerate(grp):
                n = max(0, min(b, s["T"] - a))
                if n:
                    tok[:n, j] = s["tok"][a:a + n]
                    prev[:n, j] = prev_of(s["real"])[a:a + n]
            with torch.no_grad():
                st, bt, _, h = net(torch.from_numpy(tok).to(dev), torch.from_numpy(prev).to(dev), None, h)
            lsm = F.log_softmax(st.float(), -1).cpu().numpy()
            pb = torch.sigmoid(bt.float()).cpu().numpy()
            for j, s in enumerate(grp):
                n = max(0, min(b, s["T"] - a))
                if not n:
                    continue
                y, pv, keep = s["real"][a:a + n], prev[:n, j], ~s["realb"][a:a + n]
                btn = y[:, 1:].astype(bool)
                nll = -lsm[np.arange(n), j, y[:, 0]] - np.where(btn, np.log(pb[:n, j] + 1e-7), np.log(1 - pb[:n, j] + 1e-7)).sum(1)
                rows.append(np.stack([nll, lsm[:n, j].argmax(-1) == y[:, 0], ((pb[:n, j] > 0.5) == btn).all(1), s["scene"][a:a + n], keep, y[:, 0] != pv[:, 0], pv[:, 0] == y[:, 0], (pv[:, 1:] == y[:, 1:]).all(1)], 1)[keep])
    net.train()
    r = np.concatenate(rows).astype(np.float64)
    out = {}
    for name, m in [("all", np.ones(len(r), bool))] + [(sc, r[:, 3] == i) for i, sc in enumerate(SCENES)]:
        x = r[m]
        sw = x[:, 5] > 0
        out[name] = {"ticks": int(len(x)), "nll": x[:, 0].mean(), "stick_acc": x[:, 1].mean(), "button_acc": x[:, 2].mean(), "switch_ticks": int(sw.sum()), "switch_stick_acc": x[sw, 1].mean() if sw.any() else None,
                     "repeat_stick_acc": x[:, 6].mean(), "repeat_button_acc": x[:, 7].mean()}
    return out


def baseline(train, test):
    out = {}
    for i, sc in enumerate(SCENES):
        f = np.concatenate([s["real"][(s["scene"] == i) & ~s["realb"]] for s in train])
        y = np.concatenate([s["real"][(s["scene"] == i) & ~s["realb"]] for s in test])
        ps = (np.bincount(f[:, 0], minlength=25) + 1) / (len(f) + 25)
        pb = (f[:, 1:].sum(0) + 1) / (len(f) + 2)
        nll = -np.log(ps[y[:, 0]]) - np.where(y[:, 1:] > 0, np.log(pb), np.log(1 - pb)).sum(1)
        out[sc] = {"ticks": int(len(y)), "nll": nll.mean(), "stick_acc": (y[:, 0] == ps.argmax()).mean(), "button_acc": ((y[:, 1:] > 0) == (pb > 0.5)).all(1).mean()}
    n = sum(v["ticks"] for v in out.values())
    out["all"] = {"ticks": n} | {k: sum(v[k] * v["ticks"] for v in out.values() if v["ticks"]) / n for k in ("nll", "stick_acc", "button_acc")}
    return out


def train(a):
    import torch
    import torch.nn.functional as F

    from couch.agent.policy import Policy

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    root, out, dev = Path(a.data), Path(a.out), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out.mkdir(parents=True, exist_ok=True)
    seqs = sequences(root, a.shift_seed)
    tr, va, te = ([s for s in seqs if s["split"] == k] for k in ("train", "val", "test"))
    pca = torch.load(root / "pca.pt")
    torch.manual_seed(a.seed)
    net = Policy(a.buttons.split(","), pca["mean"], pca["W"]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    lanes = Lanes(tr, a.batch, a.chunk, a.seed)
    split = {k: {"seqs": len(v), "ticks": int(sum(s["T"] for s in v)), "episodes": sorted({f"{s['run']}/{Path(s['path']).stem}" for s in v}) if k == "test" else None} for k, v in (("train", tr), ("val", va), ("test", te))}
    info = {"args": vars(a), "split": split, "shifts": {s["key"]: s.get("shift") for s in tr} if a.shift_seed is not None else None}
    (out / "info.json").write_text(json.dumps(info, indent=1, default=str))
    log = open(out / "curve.jsonl", "a")
    h = torch.zeros(1, a.batch, net.cfg["hid"], device=dev)
    best, bad, t0, step, run = 1e9, 0, time.time(), 0, []
    with ThreadPoolExecutor(1) as ex:
        nxt = ex.submit(lanes)
        while step < a.steps and time.time() - t0 < a.minutes * 60 and bad < a.patience:
            tok, prev, pad, w, reset = nxt.result()
            nxt = ex.submit(lanes)
            tok, prev, pad, w = (torch.from_numpy(x).to(dev, non_blocking=True) for x in (tok, prev, pad, w))
            h = h * torch.as_tensor(~reset, device=dev)[None, :, None]
            st, bt, _, h = net(tok, prev, None, h)
            h = h.detach()
            nll = F.cross_entropy(st.flatten(0, 1), pad[..., 0].flatten(), reduction="none").view(w.shape) + F.binary_cross_entropy_with_logits(bt, pad[..., 1:].float(), reduction="none").sum(-1)
            loss = (nll * w).sum() / w.sum().clamp(min=1)
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1, (step + 1) / 500)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            run.append(loss.item())
            step += 1
            if step % a.every == 0:
                v = evaluate(net, va, dev)["all"]
                row = {"step": step, "epoch": lanes.epoch, "min": round((time.time() - t0) / 60, 2), "train_nll": float(np.mean(run)), "val_nll": v["nll"], "val_stick_acc": v["stick_acc"], "val_button_acc": v["button_acc"], "val_switch_stick_acc": v["switch_stick_acc"]}
                run = []
                if v["nll"] < best:
                    best, bad = v["nll"], 0
                    net.save(out / "policy.pt", step=step, val=v)
                else:
                    bad += 1
                row["best"] = best
                print(json.dumps(row), flush=True)
                log.write(json.dumps(row) + "\n")
                log.flush()
    net = Policy.load(out / "policy.pt", dev)
    res = {"steps": step, "minutes": round((time.time() - t0) / 60, 1), "best_step": torch.load(out / "policy.pt", weights_only=False)["step"], "test": evaluate(net, te, dev), "val": evaluate(net, va, dev), "baseline_test": baseline(tr, te)}
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, default=float), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--out", required=True)
    d.add_argument("--whole", nargs="*", default=[])
    d.add_argument("--castle", nargs="*", default=[])
    d.add_argument("--runs-root", default=str(Path(__file__).resolve().parents[1] / "runs"))
    d.add_argument("--dim", type=int, default=32)
    d.add_argument("--pca-every", type=int, default=97)
    d.add_argument("--budget", type=float, default=40)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--buttons", default="A,B,Z,C_LEFT,C_RIGHT")
    t.add_argument("--shift-seed", type=int)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--batch", type=int, default=96)
    t.add_argument("--chunk", type=int, default=64)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--steps", type=int, default=100000)
    t.add_argument("--minutes", type=float, default=38)
    t.add_argument("--every", type=int, default=500)
    t.add_argument("--patience", type=int, default=6)
    a = p.parse_args()
    {"data": data, "train": train}[a.cmd](a)
