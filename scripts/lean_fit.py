import argparse
import io
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent import hud
from couch.agent.lean import NB, NH, STICK, Net, Novelty, Place, extras, heads, infonce

ROOT = Path("/home/yezus/agent")
HUD_SETS = [("runs/n1/hud/frames.npz", "runs/n1/hud/labels.json"), ("runs/k1/hud/frames_k1.npz", "runs/k1/hud/labels_k1.json"),
            ("runs/k1/hud/frames_stars.npz", "runs/k1/hud/labels_stars.json"), ("runs/k1/hud/frames_flicker.npz", "runs/k1/hud/labels_flicker.json")]
LIVES = "runs/lab/Q2-C0b-lives/20261025-222753"
REPLAY = "runs/lab/Q4-pay/20261031-035531/learn/learner_replay.npz"


def log(out, row):
    print(json.dumps(row), flush=True)
    with open(Path(out) / "fit.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


def decode(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def group_of(src):
    s = str(src)
    if s.startswith("live"):
        return "n1body" + s.split(":")[-1]
    if s.startswith("stars"):
        return s.split(":")[0]
    return s.rsplit(":", 1)[0]


def lives_set():
    z = dict(np.load(ROOT / LIVES / "frames.npz"))
    meta = json.loads(str(z["meta"]))
    n = len(meta)
    rng = np.random.default_rng(1)
    order = list(rng.permutation(n))
    again = list(rng.choice(n, int(round(0.08 * n)), replace=False))
    sheets = [order[s:s + 8] for s in range(0, n, 8)]
    twice = [list(rng.permutation(again))[s:s + 8] for s in range(0, len(again), 8)]
    rows = {}
    for line in open(ROOT / LIVES / "raw.jsonl"):
        r = json.loads(line)
        key = str(r.get("key", ""))
        if not key.startswith("lives:") or not isinstance(r.get("answer"), list):
            continue
        _, rep, k = key.split(":")
        idx = (sheets if rep == "0" else twice)[int(k)]
        for o in r["answer"]:
            try:
                q = int(o.get("frame", 0)) - 1
            except (TypeError, ValueError, AttributeError):
                continue
            if 0 <= q < len(idx) and rep == "0":
                rows[int(idx[q])] = {k2: o.get(k2) for k2 in hud.KEYS}
    lab = {}
    for line in open(ROOT / LIVES / "labels.jsonl"):
        r = json.loads(line)
        if r["rep"] == 0:
            lab[r["item"]] = r["lives"]
    agree = sum(1 for i, r in rows.items() if i in lab and r.get("lives") == lab[i])
    items = []
    for i, r in rows.items():
        m = meta[i]
        items.append((f"q2:{m['run']}:{m['env']}", z["jpg"][z["off"][i]:z["off"][i + 1]].tobytes(), r, m["part"] == "test"))
    return items, {"q2_rows": len(rows), "q2_lives_agree_with_labels": agree, "q2_labels": len(lab)}


def fit_hud(a, out):
    items, info = lives_set()
    for fp, lp in HUD_SETS:
        z = dict(np.load(ROOT / fp))
        lab = json.load(open(ROOT / lp))
        for j, s in enumerate(z["src"]):
            r = lab.get(str(s))
            if isinstance(r, dict):
                g = group_of(s)
                items.append((g, z["jpg"][z["off"][j]:z["off"][j + 1]].tobytes(), r, zlib.crc32(g.encode()) % 7 == 0))
    test = np.array([it[3] for it in items])
    X = np.stack([decode(it[1]) for it in items])
    T = hud.targets([it[2] for it in items])
    info |= {"frames": len(items), "test": int(test.sum()), "coins_labelled": int((T["coins"][:, 0] >= 0).sum()), "stars_labelled": int((T["stars"][:, 0] >= 0).sum())}
    log(out, {"phase": "hud_data"} | info)
    dev = a.device
    ct = np.array([hud.value(torch.as_tensor(d)) if (d >= 0).all() else -2 for d in T["coins"]])
    synth = None
    if a.hud >= 2:
        G = Glyphs(X, ct)
        fix = G.relabel(X, ct)
        for i in fix:
            T["coins"][i] = -1
        ct = np.array([hud.value(torch.as_tensor(d)) if (d >= 0).all() else -2 for d in T["coins"]])
        test = test | (ct >= 10)
        synth = (G, np.flatnonzero(~test & (ct >= 1) & (ct <= 9)))
        log(out, {"phase": "glyphs", "advance": G.adv, "box": G.box, "templates_n": G.count, "dropped_as_mislabelled": len(fix),
                  "relabel_pairs": {f"{k}": v for k, v in sorted(__import__("collections").Counter((int(ct0), int(v)) for ct0, v in G.changes).items())}})
    tr = np.flatnonzero(~test)
    fitted = fit_reader(X[tr], {k: v[tr] for k, v in T.items()}, a.hud_steps, dev, a.seed, synth, tr)
    head = hud.Head().to(dev).eval()
    head.load_state_dict(fitted["head"])
    te = np.flatnonzero(test)
    with torch.no_grad():
        o = torch.cat([head(torch.as_tensor(X[te[s:s + 256]], device=dev)) for s in range(0, len(te), 256)])
    acc = hud.accuracy(o, {k: torch.as_tensor(v[te], device=dev) for k, v in T.items()})
    p = hud.split(o)
    cv = np.array([hud.value(d) for d in p["coins"].argmax(-1).cpu()])
    ct = np.array([hud.value(torch.as_tensor(d)) if (d >= 0).all() else -2 for d in T["coins"][te]])
    shown = ct >= 0
    by = {}
    for v in sorted(set(ct[shown].tolist())):
        m = ct == v
        by[int(v)] = [int(m.sum()), round(float((cv[m] == v).mean()), 3)]
    row = {"phase": "hud_test", "accuracy": {k: [round(x[0], 4), x[1]] for k, x in acc.items()}, "coins_exact_when_shown": round(float((cv[shown] == ct[shown]).mean()), 4) if shown.any() else None,
           "coins_by_value": by}
    if synth is not None:
        G, pool = synth
        rng = np.random.default_rng(99)
        src = np.flatnonzero(test & (ct >= 1) & (ct <= 9))
        xs, vs = G.make(X, ct, src[rng.integers(len(src), size=600)], rng)
        with torch.no_grad():
            o2 = torch.cat([head(torch.as_tensor(xs[s:s + 256], device=dev)) for s in range(0, len(xs), 256)])
        r2 = np.array([hud.value(d) for d in hud.split(o2)["coins"].argmax(-1).cpu()])
        row["synthetic_heldout_exact"] = round(float((r2 == vs).mean()), 4)
        row["synthetic_heldout_2digit"] = round(float((r2 == vs)[vs < 100].mean()), 4)
        row["synthetic_heldout_3digit"] = round(float((r2 == vs)[vs >= 100].mean()), 4)
    log(out, row)
    torch.save(fitted | {"info": info, "accuracy": {k: x[0] for k, x in acc.items()}}, Path(out) / "reader.pt")


class Glyphs:
    def __init__(self, X, ct, rows=(15, 31), cols=(196, 212)):
        self.box = [int(rows[0]), int(rows[1]), int(cols[0]), int(cols[1])]
        r0, r1, c0, c1 = self.box
        P = X[:, r0:r1, c0:c1].astype(np.float32)
        self.count = {}
        lab = ct.copy()
        for _ in range(2):
            self.med, self.mask = {}, {}
            for d in range(10):
                m = lab == d
                if d == 1:
                    m = m | ((ct >= 10) & (ct < 20))
                self.med[d] = np.median(P[m], 0)
                self.mask[d] = P[m].std(0).mean(-1) < 20
                self.count[d] = int(m.sum())
            near, _ = self.nearest(P)
            lab = np.where((ct >= 0) & (ct <= 9) & (near == ct), ct, -9)
        best = {}
        for adv in range(8, 17):
            errs = []
            for i in np.flatnonzero(ct >= 10):
                d2 = int(str(int(ct[i]))[1])
                Q = X[i, r0:r1, c0 + adv:c1 + adv].astype(np.float32)
                errs.append(float(((Q - self.med[d2]) ** 2).mean(-1)[self.mask[d2]].mean()))
            best[adv] = float(np.median(errs)) if errs else 1e9
        self.adv = int(min(best, key=best.get))
        self.changes = []

    def nearest(self, P):
        e = np.stack([((P - self.med[d][None]) ** 2).mean(-1)[:, self.mask[d]].mean(-1) for d in range(10)], 1)
        o = np.sort(e, 1)
        return e.argmin(1), o[:, 1] - o[:, 0]

    def relabel(self, X, ct, margin=400.0):
        r0, r1, c0, c1 = self.box
        near, gap = self.nearest(X[:, r0:r1, c0:c1].astype(np.float32))
        fix = {}
        for i in np.flatnonzero((ct >= 0) & (ct <= 9) & (near != ct) & (gap > margin)):
            fix[int(i)] = int(near[i])
            self.changes.append((int(ct[i]), int(near[i])))
        return fix

    def make(self, X, ct, idx, rng):
        r0, r1, c0, c1 = self.box
        xs, vs = X[idx].copy(), np.zeros(len(idx), np.int64)
        for q, i in enumerate(idx):
            k = 1 if rng.random() < 0.7 else 2
            ds = [int(rng.integers(10)) for _ in range(k)]
            for j, d in enumerate(ds):
                o = self.adv * (j + 1)
                reg = xs[q, r0:r1, c0 + o:c1 + o]
                reg[self.mask[d]] = self.med[d][self.mask[d]].round().astype(np.uint8)
            vs[q] = int(str(int(ct[i])) + "".join(map(str, ds)))
        return xs, vs


def fit_reader(X, T, steps, device, seed, synth=None, tr=None, batch=64, lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xg = torch.as_tensor(X, device=device)
    Tg = {k: torch.as_tensor(v, device=device) for k, v in T.items()}
    head = hud.Head().to(device)
    opt = torch.optim.AdamW([{"params": [p for n, p in head.named_parameters() if n != "where"]}, {"params": [head.where], "lr": 30 * lr, "weight_decay": 0.0}], lr, weight_decay=1e-2)
    pos = None if synth is None else {int(g): j for j, g in enumerate(tr)}
    for s in range(steps):
        i = torch.randint(len(Xg), (batch,), device=device)
        x, tt = Xg[i].float(), {k: v[i] for k, v in Tg.items()}
        if synth is not None:
            G, pool = synth
            src = pool[rng.integers(len(pool), size=batch // 2)]
            gx = np.stack([X[pos[int(g)]] for g in src])
            ctg = np.array([hud.value(torch.as_tensor(T["coins"][pos[int(g)]])) for g in src])
            xs, vs = G.make(gx, ctg, np.arange(len(src)), rng)
            j = torch.as_tensor([pos[int(g)] for g in src], device=device)
            x = torch.cat([x[:batch - len(src)], torch.as_tensor(xs, device=device).float()])
            tt = {k: torch.cat([v[:batch - len(src)], Tg[k][j]]) for k, v in tt.items()}
            tt["coins"][batch - len(src):] = torch.as_tensor(np.array([hud.digits(int(v), 3) for v in vs]), device=device)
        x = x * (0.85 + 0.3 * torch.rand(batch, 1, 1, 1, device=device)) + 20 * (torch.rand(batch, 1, 1, 3, device=device) - 0.5)
        x = torch.roll(x, (int(torch.randint(-2, 3, ())), int(torch.randint(-3, 4, ()))), (1, 2))
        loss = hud.loss(head(x.clamp(0, 255)), tt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g, base in zip(opt.param_groups, (lr, 30 * lr)):
            g["lr"] = base * 0.5 * (1 + np.cos(np.pi * (s + 1) / steps))
    head.eval()
    return {"head": head.state_dict()}


def load_replay(path):
    t0 = time.time()
    z = np.load(path)
    x, a, f, t = z["x"], z["a"], z["f"], int(z["t"])
    c = len(f)
    order = (np.arange(max(0, t - c), t)) % c
    return {"x": x, "a": a, "f": f, "order": order, "c": c, "n": f.shape[1], "seconds": round(time.time() - t0, 1)}


def fit_place(a, out, R):
    dev = a.device
    rng = np.random.default_rng(a.seed)
    x, f, order, n = R["x"], R["f"], R["order"], R["n"]
    L = len(order)
    held = np.arange(n) % 8 == 7
    train_b = np.flatnonzero(~held)
    fcum = np.cumsum(f[order], 0)

    def pairs(B, bodies, dmax):
        i = bodies[rng.integers(len(bodies), size=B)]
        d = rng.integers(1, dmax + 1, size=B)
        j = rng.integers(0, L - dmax - 1, size=B)
        ok = fcum[j + d, i] == fcum[j, i]
        return i[ok], j[ok], d[ok]

    place = Place().to(dev)
    opt = torch.optim.AdamW(place.parameters(), 3e-4, weight_decay=1e-4)
    for s in range(a.place_steps):
        i, j, d = pairs(a.place_batch, train_b, a.place_dt)
        xa = torch.as_tensor(x[order[j], i], device=dev)
        xb = torch.as_tensor(x[order[j + d], i], device=dev)
        loss, acc = infonce(place, xa, xb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(place.parameters(), 1.0)
        opt.step()
        if (s + 1) % 250 == 0:
            log(out, {"phase": "place", "step": s + 1, "loss": round(float(loss), 4), "acc": round(acc, 4)})
    place.eval()
    hb = np.flatnonzero(held)

    @torch.no_grad()
    def emb(rows, bodies):
        return torch.cat([place(torch.as_tensor(x[order[rows[s:s + 1024]], bodies[s:s + 1024]], device=dev)) for s in range(0, len(rows), 1024)])

    stats = {}
    for dt in (1, 10, 30, 100):
        i, j = hb[rng.integers(len(hb), size=8192)], rng.integers(0, L - dt - 1, size=8192)
        keep = fcum[j + dt, i] == fcum[j, i]
        i, j = i[keep], j[keep]
        dist = 1.0 - (emb(j, i) * emb(j + dt, i)).sum(-1).cpu().numpy()
        stats[f"dt{dt}"] = [round(float(np.percentile(dist, q)), 4) for q in (25, 50, 75, 90)]
    i1, i2 = hb[rng.integers(len(hb), size=8192)], hb[rng.integers(len(hb), size=8192)]
    j1, j2 = rng.integers(0, L, size=8192), rng.integers(0, L, size=8192)
    dist = 1.0 - (emb(j1, i1) * emb(j2, i2)).sum(-1).cpu().numpy()
    stats["random"] = [round(float(np.percentile(dist, q)), 4) for q in (25, 50, 75, 90)]
    theta = float(stats["dt30"][1])
    cells = {}
    for th in (0.5 * theta, theta, 1.5 * theta):
        nov = Novelty(len(hb), theta=th, device=dev)
        span = min(L, 18000)
        tot = 0.0
        for r in range(0, span, 2):
            e = emb(np.full(len(hb), r), hb)
            new = f[order[r], hb]
            for q in np.flatnonzero(new):
                nov.reset(q)
            rr, _ = nov.step(e, np.ones(len(hb), bool))
            tot += float(rr.sum())
        cells[round(th, 4)] = {"cells": nov.k, "body_hours": round(len(hb) * span / 36000, 2), "paid_per_body_hour": round(tot / (len(hb) * span / 36000), 1)}
    log(out, {"phase": "place_test", "cos_distance_percentiles_25_50_75_90": stats, "theta": round(theta, 4), "cells": cells})
    torch.save({"place": place.state_dict(), "theta": theta, "stats": stats, "cells": cells}, Path(out) / "place.pt")


def fit_bc(a, out, R):
    dev = a.device
    rng = np.random.default_rng(a.seed + 5)
    x, act, f, order, n = R["x"], R["a"], R["f"], R["order"], R["n"]
    L, T = len(order), a.bc_t
    held = np.arange(n) % 8 == 7
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), 3e-4, eps=1e-5)

    def batch(B, bodies):
        i = bodies[rng.integers(len(bodies), size=B)]
        j = rng.integers(0, L - T - 2, size=B)
        rows = order[(j[:, None] + np.arange(T + 1)[None]) % L]
        xs = x[rows[:, :T], i[:, None]]
        aa = act[rows, i[:, None]].astype(np.int64)
        ff = f[rows, i[:, None]]
        prev_s, prev_b = aa[:, :T, 0], (aa[:, :T, 1:1 + 5] > 0).astype(np.float32)
        nxt_s, nxt_b = aa[:, 1:, 0], (aa[:, 1:, 1:1 + 5] > 0).astype(np.float32)
        first = ff[:, :T].copy()
        first[:, 0] = True
        ex = np.zeros((B, T, STICK + NB + NH), np.float32)
        for t in range(T):
            ex[:, t] = extras(prev_s[:, t], prev_b[:, t], np.zeros((B, NH), np.float32), first[:, t])
        keep = (nxt_s == prev_s) & (nxt_b == prev_b).all(-1) & ~first & ~ff[:, 1:]
        valid = ~ff[:, 1:]
        return [torch.as_tensor(v, device=dev) for v in (xs, ex, first, nxt_s, nxt_b, keep, valid)]

    def losses(b):
        xs, ex, first, ns, nb, keep, valid = b
        logits, _, _ = net.seq(xs, ex, torch.zeros(len(xs), net.gru.hidden_size, device=dev), first)
        ls, lb, lk = heads(logits)
        newm = valid & ~keep
        km = valid & ~first
        l_s = -(ls.gather(-1, ns.unsqueeze(-1)).squeeze(-1))[newm].mean()
        l_b = F.binary_cross_entropy_with_logits(lb, nb, reduction="none").sum(-1)[newm].mean()
        l_k = F.binary_cross_entropy_with_logits(lk, keep.float(), reduction="none")[km].mean()
        acc_s = (ls.argmax(-1) == ns)[newm].float().mean()
        acc_k = ((lk > 0) == keep)[km].float().mean()
        acc_b = ((lb > 0) == (nb > 0.5)).all(-1)[newm].float().mean()
        return l_s + l_b + l_k, {"l_stick": float(l_s), "l_buttons": float(l_b), "l_keep": float(l_k), "acc_stick": float(acc_s), "acc_keep": float(acc_k), "acc_buttons": float(acc_b),
                                 "keep_rate": float(keep[km].float().mean()), "press_A": float(nb[..., 0][newm].mean())}

    tb, hb = np.flatnonzero(~held), np.flatnonzero(held)
    for s in range(a.bc_steps):
        loss, st = losses(batch(a.bc_batch, tb))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (s + 1) % 250 == 0:
            with torch.no_grad():
                _, te = losses(batch(a.bc_batch, hb))
            log(out, {"phase": "bc", "step": s + 1, "train": {k: round(v, 4) for k, v in st.items()}, "heldout": {k: round(v, 4) for k, v in te.items()}})
    torch.save({"net": net.state_dict(), "updates": 0, "source": "bc", "replay": REPLAY}, Path(out) / "bc.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hud", type=int, default=1)
    ap.add_argument("--hud-steps", type=int, default=6000)
    ap.add_argument("--place", type=int, default=1)
    ap.add_argument("--place-steps", type=int, default=4000)
    ap.add_argument("--place-batch", type=int, default=768)
    ap.add_argument("--place-dt", type=int, default=10)
    ap.add_argument("--bc", type=int, default=1)
    ap.add_argument("--bc-steps", type=int, default=4000)
    ap.add_argument("--bc-batch", type=int, default=24)
    ap.add_argument("--bc-t", type=int, default=64)
    ap.add_argument("--replay", default=str(ROOT / REPLAY))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    if a.hud:
        fit_hud(a, out)
    if a.place or a.bc:
        R = load_replay(a.replay)
        log(out, {"phase": "replay", "rows": len(R["order"]), "bodies": R["n"], "seconds": R["seconds"]})
        if a.place:
            fit_place(a, out, R)
        if a.bc:
            fit_bc(a, out, R)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
