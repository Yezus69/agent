import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent import far
from couch.agent.one import pad32
from couch.agent.world import NSC, World

COIN, STAR = 0.02, 1.0


def rewards(sc, new):
    coins, stars = np.rint(np.clip(sc[..., 4], 0, 1) * 100), np.rint(np.clip(sc[..., 5], 0, 1) * 120)
    r = np.zeros(coins.shape, np.float32)
    dc, ds = coins[1:] - coins[:-1], stars[1:] - stars[:-1]
    r[1:] = np.where(new[1:], 0.0, COIN * np.where((dc >= 1) & (dc <= 5), dc, 0.0) + STAR * (ds == 1))
    return r


class Tape:
    def __init__(self, run, dev):
        D = far.read(run, keys=("pad", "lid", "first", "sc"))
        toks, ticks = [], []
        for f in far.chunks(run):
            with np.load(f) as z:
                toks.append(torch.as_tensor(z["tok"], device=dev))
                ticks.append(int(f.stem[1:]) + int(z["stride"]) * np.arange(len(toks[-1])))
        self.tok, self.dev, self.run = torch.cat(toks), dev, str(run)
        self.T, self.n = D["lid"].shape
        at = np.full(self.T, -1, np.int64)
        at[np.concatenate(ticks) - D["t0"]] = np.arange(len(self.tok))
        new = np.ones((self.T, self.n), bool)
        new[1:] = D["first"][1:].astype(bool) | (D["lid"][1:] != D["lid"][:-1])
        term = np.zeros((self.T, self.n), bool)
        lives = Path(run) / "lives.jsonl"
        for l in (open(lives) if lives.exists() else ()):
            r = json.loads(l)
            if r["why"] == "death" and 0 < r["end"] - D["t0"] <= self.T:
                term[r["end"] - D["t0"] - 1, r["body"]] = True
        sc = D["sc"][..., :NSC].astype(np.float32)
        t = lambda x: torch.as_tensor(x, device=dev)
        self.at, self.pad, self.new, self.cont, self.sc, self.rew = t(at), t(D["pad"]), t(new), t(~term), t(sc), t(rewards(D["sc"].astype(np.float32), new))
        self.ticks = np.flatnonzero(at >= 0)

    def window(self, t0, b, T):
        idx = torch.as_tensor(t0, device=self.dev)[:, None] + torch.arange(T, device=self.dev)
        b = torch.as_tensor(b, device=self.dev)[:, None]
        at = self.at[idx]
        seen = at >= 0
        first = self.new[idx, b].clone()
        first[:, 0] = True
        return {"tok": self.tok[at.clamp(min=0), b] * seen[..., None, None, None], "sc": self.sc[idx, b] * seen[..., None], "seen": seen, "first": first,
                "prev": pad32(self.pad[idx - 1, b]), "act": pad32(self.pad[idx, b]), "reward": self.rew[idx, b], "cont": self.cont[idx, b].float()}

    def sample(self, B, T, rng):
        return self.window(rng.integers(1, self.T - T, B), rng.integers(0, self.n, B), T)


@torch.no_grad()
def openloop(world, tape, rng, n=256, ctx=24, ks=(3, 6, 15, 30)):
    from couch.agent.one import tok
    last = rng.choice(tape.ticks[(tape.ticks > ctx + 1) & (tape.ticks < tape.T - max(ks) - 4)], n)
    b = rng.integers(0, tape.n, n)
    W = tape.window(last - ctx + 1, b, ctx + max(ks))
    out = {}
    for name in ("model", "shuffled_pads", "no_frames"):
        prev = W["prev"][torch.randperm(n, device=tape.dev)] if name == "shuffled_pads" else W["prev"]
        seen = W["seen"].clone()
        seen[:, ctx:] = False
        if name == "no_frames":
            seen[:] = False
        with torch.autocast("cuda", torch.bfloat16):
            h, z, _, _, _ = world.observe(W["tok"] * seen[..., None, None, None], W["sc"] * seen[..., None], prev, W["first"], seen)
            for k in ks:
                ok = W["seen"][:, ctx - 1 + k] & ~W["first"][:, ctx:ctx + k].any(1)
                y = world.dec(torch.cat([h[:, ctx - 1 + k], z[:, ctx - 1 + k]], -1))[0]
                tgt = tok(W["tok"][:, ctx - 1 + k])
                out.setdefault(str(k), {})[name] = round(float(((y - tgt) ** 2).mean((1, 2, 3))[ok].mean()), 4)
                if name == "model":
                    out[str(k)] |= {"n": int(ok.sum()), "copy_last_frame": round(float(((tok(W["tok"][:, ctx - 1]) - tgt) ** 2).mean((1, 2, 3))[ok].mean()), 4),
                                    "mean_frame": round(float(((tgt.mean(0, keepdim=True) - tgt) ** 2).mean((1, 2, 3))[ok].mean()), 4)}
    return out


@torch.no_grad()
def heldout(world, tape, rng, B=64, T=64):
    b = tape.sample(B, T, rng)
    with torch.autocast("cuda", torch.bfloat16):
        loss, feat, m = world.model_loss(b)
        nll = -world.actor.logp(feat, b["act"]).mean()
    return {"rec_per_dim": round(m["rec"] / 19200, 4), "dyn": round(m["dyn"], 3), "pad_nll": round(float(nll), 3), "pad_nll_uniform": 8.07}


def surgery(world):
    g = {}
    for name, m in world.named_children():
        ps = [p for p in m.parameters() if p.grad is not None]
        if ps:
            g[name] = [round(float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in ps))), 4), round(float(torch.sqrt(sum((p.float() ** 2).sum() for p in ps))), 2)]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tapes", nargs="+", required=True, help="recorded own play (dump directories)")
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--size", default="M")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--bc", type=float, default=1.0, help="weight of copying the recorded pads into the actor (own replay)")
    ap.add_argument("--rl", type=int, default=0, help="1: the actor and critics also learn in imagination")
    ap.add_argument("--starts", type=int, default=1024)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev, rng, out = torch.device(a.device), np.random.default_rng(a.seed), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    tapes = [Tape(r, dev) for r in a.tapes]
    test = Tape(a.test, dev)
    print(json.dumps({"tapes": [[t.run.split("/")[-1], t.T, t.n, int(len(t.tok)), round(float(t.rew.sum()), 2), int((~t.cont.bool()).sum())] for t in tapes + [test]]}), flush=True)
    world = World(a.size).to(dev)
    step0 = 0
    if a.init:
        st = torch.load(a.init, map_location=dev, weights_only=False)
        world.load_state_dict(st["world"])
        step0 = int(st["step"])
    g = world.groups()
    opts = {"model": torch.optim.Adam(g["model"], lr=1e-4, eps=1e-8), "actor": torch.optim.Adam(g["actor"], lr=3e-5, eps=1e-5), "critic": torch.optim.Adam(g["critic"], lr=3e-5, eps=1e-5)}
    clip = {"model": 1000.0, "actor": 100.0, "critic": 100.0}
    print(json.dumps({"params_m": {k: round(sum(p.numel() for p in v) / 1e6, 2) for k, v in g.items()}}), flush=True)
    log, acc, t0 = out / "log.jsonl", [], time.time()
    for step in range(step0, step0 + a.steps):
        b = tapes[int(rng.integers(len(tapes)))].sample(a.B, a.T, rng)
        with torch.autocast("cuda", torch.bfloat16):
            loss, feat, m = world.model_loss(b)
            feat = feat.detach()
            la = -a.bc * world.actor.logp(feat, b["act"]).mean() if a.bc > 0 else 0.0
            m["pad_nll"] = float(la) / max(a.bc, 1e-9)
            lc = 0.0
            if a.rl:
                pick = torch.randperm(a.B * a.T, device=dev)[:a.starts]
                l1, lc, mb = world.behaviour_loss(feat.flatten(0, 1)[pick], b["cont"].flatten()[pick])
                la, m = la + l1, m | mb
        for o in opts.values():
            o.zero_grad(set_to_none=True)
        (loss + la + lc).backward()
        gn = {k: float(torch.nn.utils.clip_grad_norm_(g[k], clip[k])) for k in opts if a.rl or k != "critic"}
        for k, o in opts.items():
            if a.rl or k != "critic":
                o.step()
        if a.rl:
            world.slow_update()
        acc.append(m | {f"grad_{k}": v for k, v in gn.items()})
        if (step + 1) % a.every == 0 or step + 1 == step0 + a.steps:
            row = {"step": step + 1, "minutes": round((time.time() - t0) / 60, 2), "updates_per_s": round((step + 1 - step0) / (time.time() - t0), 2)} | {k: round(float(np.mean([x[k] for x in acc])), 4) for k in acc[0]}
            world.eval()
            row |= {"heldout": heldout(world, test, np.random.default_rng(1)), "openloop": openloop(world, test, np.random.default_rng(2)), "surgery_grad_weight": surgery(world)}
            world.train()
            with open(log, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            torch.save({"world": world.state_dict(), "size": a.size, "step": step + 1}, out / "world.tmp")
            (out / "world.tmp").replace(out / "world.pt")
            acc = []


if __name__ == "__main__":
    main()
