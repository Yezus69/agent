import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.squirrel import MC_H, Pain, load, logp_ent, onehot, policy

WEST = 3000.0


def telem_chunks(run):
    out = []
    for f in sorted((Path(run) / "telem").glob("t*.npz")):
        with np.load(f) as z:
            out.append((int(f.stem[1:]), z["level"].astype(np.int16), z["pos"].astype(np.float32), z["health"].astype(np.int32), z["action"].astype(np.int64)))
    k0 = out[0][0]
    T = out[-1][0] + len(out[-1][1]) - k0
    n = out[0][1].shape[1]
    lv, pos, hp, act = np.full((T, n), -1, np.int16), np.zeros((T, n, 3), np.float32), np.zeros((T, n), np.int32), np.zeros((T, n), np.int64)
    for k, a, b, c, d in out:
        s = slice(k - k0, k - k0 + len(a))
        lv[s], pos[s], hp[s], act[s] = a, b, c, d
    return k0, lv, pos, hp, act


def row_off(run):
    for line in open(Path(run) / "judge.jsonl"):
        p = json.loads(line)
        if "row_off" in p:
            return int(p["row_off"])
    raise SystemExit("no row_off in judge.jsonl")


class Bodies:
    def __init__(self, rp, bodies):
        self.rp, self.bodies = rp, np.asarray(bodies)

    def __call__(self, rng, B, T, focus=0.0, blind=False, back=None):
        rp = self.rp
        t = rp.t
        lo = max(0, t - rp.c)
        s = rng.integers(lo, t - T + 1, B)
        e = self.bodies[rng.integers(len(self.bodies), size=B)][:, None]
        rows = s[:, None] + np.arange(T)
        k = rows % rp.c
        return rp.x[k, e], rp.a[k, e], rp.r[k, e], rp.f[k, e], np.where(rows < t - MC_H, rp.G[k, e], np.nan).astype(np.float32), rp.h[k, e], rp.dead[k, e]


class TimeShuffled(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, f):
        out = self.net(f)
        if out.dim() == 3:
            idx = torch.argsort(torch.rand(out.shape[0], out.shape[1], device=out.device), 1)
            out = torch.gather(out, 1, idx.unsqueeze(-1).expand_as(out))
        return out


def eval_set(rp, run, held, per, rng, win=64):
    off = row_off(run)
    k0, lv, pos, hp, act = telem_chunks(run)
    t, c = rp.t, rp.c
    lo = max(0, t - c)
    picks = {"route": [], "hill": [], "castle": []}
    tries = 0
    while min(len(v) for v in picks.values()) < per and tries < 400000:
        tries += 1
        b = int(held[rng.integers(len(held))])
        r = int(rng.integers(lo + win, t - 12))
        k = r - off
        j0, j1 = k - 1 - k0, k + 9 - k0
        if j0 < 0 or j1 >= len(lv) or rp.h[(r + 1) % c, b]:
            continue
        ws = (np.arange(r - win + 1, r + 11)) % c
        if rp.f[ws[1:], b].any() or rp.dead[ws, b].any() or act[j0, b] == 0 or act[j1, b] == 0:
            continue
        L, p = int(lv[j0, b]), pos[j0, b]
        if L == 9 and lv[j1, b] == 9 and np.abs(p).sum() > 0:
            z = "hill" if (p[0] >= WEST and p[1] > 500) else "route" if p[0] < WEST else None
        elif L in (6, 16, 26) and lv[j1, b] == L:
            z = "castle"
        else:
            z = None
        if z is None or len(picks[z]) >= per:
            continue
        picks[z].append((r, b, float(pos[j1, b, 1] - p[1]), float(np.linalg.norm(pos[j1, b] - p))))
    return picks


@torch.no_grad()
def label_pain(agent, w, shuffle=False, seed=0, chunk=512):
    rp, pain = agent.replay, Pain(agent.replay.n)
    rows = np.arange(max(0, rp.t - rp.c), rp.t)
    lost = np.zeros((len(rows), rp.n), np.int16)
    for s in range(0, len(rows), chunk):
        k = rows[s:s + chunk] % rp.c
        lv = agent.health.read(torch.as_tensor(rp.x[k], device=agent.dev)).cpu().numpy()
        for j in range(len(k)):
            got, _, back = pain.step(lv[j], rp.f[k[j]], np.zeros(rp.n, bool))
            for i in np.flatnonzero(got):
                lost[max(s + j - back[i], 0), i] += got[i]
    if shuffle:
        rng = np.random.default_rng([seed, 17])
        ok = ~rp.dead[rows % rp.c]
        for i in range(rp.n):
            cand = np.flatnonzero(ok[:, i])
            v = lost[:, i][lost[:, i] > 0]
            lost[:, i] = 0
            lost[rng.choice(cand, len(v), replace=False), i] = v
    for j, i in np.argwhere(lost > 0):
        rp.reward(int(rows[j]), int(i), -w * float(lost[j, i]), death=False, pain=True)
    return {"pain_writes": int((lost > 0).sum()), "pain_units": int(lost.sum()), "rows": int(len(rows)), "shuffled": bool(shuffle)}


def hit_set(rp, run, held, per, rng, win=64):
    off = row_off(run)
    k0, lv, _, hp, act = telem_chunks(run)
    t, c = rp.t, rp.c
    lo = max(0, t - c)
    picks, tries = {"prehit": [], "calm": []}, 0
    while min(len(v) for v in picks.values()) < per and tries < 2000000:
        tries += 1
        b = int(held[rng.integers(len(held))])
        r = int(rng.integers(lo + win, t - 45))
        j = r - off - 1 - k0
        if j < 0 or j + 41 >= len(lv) or rp.h[(r + 1) % c, b]:
            continue
        ws = np.arange(r - win + 1, r + 41) % c
        if rp.f[ws[1:], b].any() or rp.dead[ws, b].any():
            continue
        seg, a_, L = np.minimum(hp[j:j + 41, b] >> 8, 8), act[j:j + 41, b], lv[j:j + 41, b]
        if (a_ == 0).any() or (L != L[0]).any() or (hp[j:j + 41, b] < 0x100).any():
            continue
        fall = np.flatnonzero(np.diff(seg) < 0) + 1
        if len(fall) and 5 <= fall[0] <= 25 and len(picks["prehit"]) < per:
            picks["prehit"].append((r, b, float(seg[0] - seg[min(fall[0] + 10, 40)]), float(fall[0])))
        elif not len(fall) and len(picks["calm"]) < per:
            picks["calm"].append((r, b, 0.0, -1.0))
    return picks


@torch.no_grad()
def probe(agent, picks, seed=0, win=64, bs=64):
    rp = agent.replay
    out = {}
    for z, items in picks.items():
        if not items:
            continue
        lp, pa, ent, sticks, val, pot, dng = [], [], [], [], [], [], []
        for s in range(0, len(items), bs):
            part = items[s:s + bs]
            rows = np.array([[r - win + 1 + q for q in range(win)] for r, *_ in part]) % rp.c
            e = np.array([b for _, b, *_ in part])[:, None]
            x, a, f = rp.x[rows, e], rp.a[rows, e], rp.f[rows, e].copy()
            f[:, 0] = True
            torch.manual_seed(seed + s)
            with agent.amp():
                h, zz, _, _ = agent.observe_seq(torch.as_tensor(x, device=agent.dev), onehot(torch.as_tensor(a, device=agent.dev)), torch.as_tensor(f, device=agent.dev))
                fe = torch.cat([h[:, -1], zz[:, -1]], -1).float()
                logits = agent.actor(fe, torch.zeros_like(fe), torch.zeros(len(fe), device=agent.dev)).float()
                val.append(agent.value(fe).float().cpu().numpy())
                pot.append(agent.twohot.mean(agent.pot(fe)).float().cpu().numpy())
                dng.append(agent.danger(fe).float().squeeze(-1).cpu().numpy())
            did = torch.as_tensor(rp.a[(np.array([r for r, *_ in part]) + 1) % rp.c, e[:, 0]], device=agent.dev).float()
            l, en = logp_ent(logits, did)
            p, bt = policy(logits)
            lp.append(l.cpu().numpy())
            ent.append(en.cpu().numpy())
            pa.append(bt.cpu().numpy())
            sticks.append(p.cpu().numpy())
        out[z] = {"logp": np.concatenate(lp), "ent": np.concatenate(ent), "buttons": np.concatenate(pa), "stick": np.concatenate(sticks), "value": np.concatenate(val), "pot": np.concatenate(pot), "danger": np.concatenate(dng)}
    return out


def main():
    ap = argparse.ArgumentParser(description="offline instrument: train a checkpoint on its own replay with or without the 1-s sense credit (--pawr) and read how held-out decisions move")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--run", required=True, help="the run whose replay the checkpoint saved (telemetry and row offset; evaluation only)")
    ap.add_argument("--arm", choices=("pawr", "base", "shuffled"), required=True)
    ap.add_argument("--pawr", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=10, help="ticks of the sense's change that credit a decision")
    ap.add_argument("--warm", type=int, default=0, help="learner updates in which the baseline head trains before the credit reaches the actor")
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--probe-every", type=int, default=1000)
    ap.add_argument("--held", default="24,25,26,27,28,29,30,31")
    ap.add_argument("--per", type=int, default=3000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--health", default="", help="a fitted health sense: the replay is first labelled with its pain (units lost x --pain-w), telemetry-free")
    ap.add_argument("--pain-w", type=float, default=0.125)
    ap.add_argument("--pain-shuffle", type=int, default=0, help="1: the control - the same pains written at random rows of the same body")
    ap.add_argument("--pain-k", type=int, default=-1, help="ticks of decisions before a pain that the credit charges with it (0 = none; -1 = the whole --k window)")
    ap.add_argument("--pain-c", type=float, default=1.0, help="the credit counts each pain in its --pain-k window this many times")
    ap.add_argument("--sil", type=float, default=-1.0, help="self-imitation weight for this run (-1 = the checkpoint's)")
    ap.add_argument("--hits", type=int, default=0, help="also read held-out decisions 0.5-2.5 s before a health loss and calm ones (telemetry, evaluation only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["cfg"]
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    agent = load(a.ckpt, cfg["n"], dev, learn=True, replay=True, cap=cfg["cap"], batch=cfg["B"], ratio=cfg["ratio"], seed=a.seed)
    rp = agent.replay
    held = [int(x) for x in a.held.split(",")]
    train = [i for i in range(rp.n) if i not in held]
    rp.sample = Bodies(rp, train)
    agent.pawr, agent.pawr_k, agent.pawr_warm = (a.pawr if a.arm != "base" else 0.0), a.k, a.warm
    agent.pain_k = None if a.pain_k < 0 else a.pain_k
    agent.pain_c = a.pain_c
    if a.sil >= 0:
        agent.sil = a.sil
    if a.arm == "shuffled":
        agent.ps = TimeShuffled(agent.ps)
    painfo = {}
    if a.health:
        hs = torch.load(a.health, map_location=dev, weights_only=False)
        agent.health.put(hs["health"])
        agent.health_ok.fill_(True)
        painfo = label_pain(agent, a.pain_w, bool(a.pain_shuffle), a.seed)
    picks = eval_set(rp, a.run, held, a.per, np.random.default_rng(1234))
    if a.hits:
        picks |= hit_set(rp, a.run, held, a.per, np.random.default_rng(4321))
    json.dump({k: [list(map(float, v)) for v in vs] for k, vs in picks.items()}, open(out / "picks.json", "w"))
    head = {"arm": a.arm, "ckpt": a.ckpt, "replay_t": rp.t, "updates0": agent.updates, "pawr": agent.pawr, "train_bodies": train, "held": held, "picks": {k: len(v) for k, v in picks.items()}, "pain": painfo, "sil_run": agent.sil, "pain_k": agent.pain_k, "pain_c": agent.pain_c,
            "cfg": {k: cfg.get(k) for k in ("sil", "beta", "stick", "plan", "B", "T", "Hz", "lr", "ps_delta", "imag_ps")}}
    print(json.dumps(head), flush=True)
    base = probe(agent, picks)
    np.savez(out / "probe_0.npz", **{f"{z}_{k}": v for z, d in base.items() for k, v in d.items()})
    t0 = time.time()
    rows = []
    for u in range(1, a.updates + 1):
        st = agent.train_step(log=u % 50 == 0)
        if u % 50 == 0:
            row = {"u": u, "min": round((time.time() - t0) / 60, 2)} | {k: round(float(st[k]), 5) for k in ("actor", "critic", "sil", "sil_w", "pawr", "pawr_rows", "pawr_sd", "pawr_A_mean", "pot_n", "pawr_on", "pot_loss", "ent", "adv_abs", "g_actor", "rec", "rew", "r_pain", "danger_loss", "danger_mean", "harm_mean") if k in st}
            rows.append(row)
            print(json.dumps(row), flush=True)
        if u % a.probe_every == 0 or u == a.updates:
            pr = probe(agent, picks)
            np.savez(out / f"probe_{u}.npz", **{f"{z}_{k}": v for z, d in pr.items() for k, v in d.items()})
    json.dump({"head": head, "log": rows}, open(out / "train.json", "w"))
    if isinstance(agent.ps, TimeShuffled):
        agent.ps = agent.ps.net
    agent.save(out / "final.pt")


if __name__ == "__main__":
    main()
