import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent import far
from couch.agent.one import GRID, K, NB, pad32
from couch.agent.world import NSC, World

COIN, STAR = 0.02, 1.0
POLICY = ("enc.", "inp.", "gru.", "gn.", "prior.", "post.", "actor.")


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


class Replay:
    def __init__(self, dev, gb=36.0, seg=250, kept=0.4, vault=0.1, lead=6):
        self.dev, self.seg, self.lead = dev, seg, lead
        self.slots = int(gb * 2 ** 30 / (seg * (GRID[0] * GRID[1] * K + 64)))
        self.nv = int(vault * self.slots)
        self.nr = int(kept * self.slots)
        z = lambda *s, dtype: torch.zeros(self.slots, seg, *s, dtype=dtype, device=dev)
        self.tok, self.sc, self.act = z(*GRID, K, dtype=torch.int8), z(NSC, dtype=torch.float16), z(1 + NB, dtype=torch.uint8)
        self.first, self.cont, self.reward = z(dtype=torch.bool), z(dtype=torch.bool), z(dtype=torch.float32)
        self.filled, self.key, self.where = np.zeros(self.slots, bool), [None] * self.slots, {}
        self.cv, self.cf, self.offered, self.steps, self.stars = 0, 0, 0, 0, 0

    def copy(self, src, dst):
        for x in (self.tok, self.sc, self.act, self.first, self.cont, self.reward):
            x[dst] = x[src]
        self.filled[dst] = True

    def keep(self, slot):
        self.copy(slot, self.cv % self.nv)
        self.cv += 1

    def add(self, name, t0, c, rng):
        C, n = c["first"].shape
        if C != self.seg:
            return 0
        g = {k: torch.as_tensor(c[k], device=self.dev) for k in ("tok", "sc", "act", "first", "cont", "reward")}
        for b in range(n):
            j = self.nv + self.nr + self.cf % (self.slots - self.nv - self.nr)
            if self.filled[j]:
                self.offered += 1
                r = self.offered - 1 if self.offered <= self.nr else int(rng.integers(self.offered))
                if r < self.nr:
                    self.copy(j, self.nv + r)
                self.where.pop(self.key[j], None)
            for k, x in (("tok", self.tok), ("sc", self.sc), ("act", self.act), ("first", self.first), ("cont", self.cont), ("reward", self.reward)):
                x[j] = g[k][:, b]
            self.filled[j], self.key[j] = True, (name, b, t0)
            self.where[(name, b, t0)] = j
            self.cf += 1
            if float(g["reward"][:, b].max()) >= 0.99 * STAR:
                self.stars += 1
                for back in range(self.lead, -1, -1):
                    s = self.where.get((name, b, t0 - back * self.seg))
                    if s is not None:
                        self.keep(s)
        self.steps += C * n
        return C * n

    def sample(self, B, T, rng):
        s = torch.as_tensor(rng.choice(np.flatnonzero(self.filled), B), device=self.dev)[:, None]
        idx = torch.as_tensor(rng.integers(0, self.seg - T + 1, B), device=self.dev)[:, None] + torch.arange(T, device=self.dev)
        act = pad32(self.act[s, idx])
        first = self.first[s, idx].clone()
        first[:, 0] = True
        return {"tok": self.tok[s, idx], "sc": self.sc[s, idx].float(), "seen": torch.ones_like(first), "first": first, "prev": torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], 1), "act": act,
                "reward": self.reward[s, idx], "cont": self.cont[s, idx].float()}

    def ingest(self, chunks, rng, most=4):
        got = 0
        for f in sorted(chunks.glob("*.npz"), key=lambda f: f.stat().st_mtime)[:most]:
            try:
                with np.load(f) as z:
                    c = {k: z[k] for k in z.files}
            except Exception:
                continue
            name, t0 = f.stem.rsplit("_", 1)
            got += self.add(name, int(t0), c, rng)
            f.unlink()
        return got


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


def atomic(obj, path):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="world.pt, policy.pt and log.jsonl go here; with --online, actors write chunks/ here")
    ap.add_argument("--online", type=int, default=0, help="1: learn from what the actors play now (chunks/ under --out), in imagination, and publish the policy for them")
    ap.add_argument("--tapes", nargs="*", default=[], help="recorded own play (dump directories): the world model learns from it and the actor copies its pads")
    ap.add_argument("--test", default="")
    ap.add_argument("--init", default="")
    ap.add_argument("--size", default="M")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--bc", type=float, default=1.0, help="weight of copying the recorded pads into the actor (own replay), on the ticks whose frame was recorded - in play every tick has its frame")
    ap.add_argument("--tape-share", type=float, default=0.25, help="online: share of updates drawn from the tapes at the start")
    ap.add_argument("--tape-until", type=float, default=200000, help="online: the tape share falls to zero by this update")
    ap.add_argument("--rl", type=int, default=0, help="1: the actor and critics also learn in imagination (always on with --online)")
    ap.add_argument("--starts", type=int, default=1024)
    ap.add_argument("--w-int", type=float, default=0.3)
    ap.add_argument("--actor-after", type=int, default=0, help="updates the critics learn for before imagination moves the actor (an actor that starts as a copy of recorded play is not shaken by untrained critics)")
    ap.add_argument("--warm", type=int, default=50000, help="online: played ticks in memory before learning from them")
    ap.add_argument("--gb", type=float, default=36.0)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev, rng, out = torch.device(a.device), np.random.default_rng(a.seed), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "STOP").unlink(missing_ok=True)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    tapes = [Tape(r, dev) for r in a.tapes]
    test = Tape(a.test, dev) if a.test else None
    replay = Replay(dev, a.gb) if a.online else None
    print(json.dumps({"tapes": [[t.run.split("/")[-1], t.T, t.n, int(len(t.tok)), round(float(t.rew.sum()), 2), int((~t.cont.bool()).sum())] for t in tapes + ([test] if test else [])],
                      "replay_slots": replay.slots if replay else 0}), flush=True)
    world = World(a.size).to(dev)
    g = world.groups()
    opts = {"model": torch.optim.Adam(g["model"], lr=1e-4, eps=1e-8), "actor": torch.optim.Adam(g["actor"], lr=3e-5, eps=1e-5), "critic": torch.optim.Adam(g["critic"], lr=3e-5, eps=1e-5)}
    clip = {"model": 1000.0, "actor": 100.0, "critic": 100.0}
    step, played = 0, 0
    src = Path(a.init) if a.init else out / "world.pt" if (out / "world.pt").exists() else None
    if src is not None:
        st = torch.load(src, map_location="cpu", weights_only=False)
        world.load_state_dict(st["world"])
        step, played = int(st["step"]), int(st.get("played", 0))
        for k, o in opts.items():
            if k in st.get("opts", {}):
                o.load_state_dict(st["opts"][k])
        del st
    print(json.dumps({"params_m": {k: round(sum(p.numel() for p in v) / 1e6, 2) for k, v in g.items()}, "from": str(src), "step": step}), flush=True)
    publish = lambda: atomic({"world": {k: v for k, v in world.state_dict().items() if k.startswith(POLICY)}, "size": a.size, "step": step}, out / "policy.pt")
    save = lambda: atomic({"world": world.state_dict(), "opts": {k: o.state_dict() for k, o in opts.items()}, "size": a.size, "step": step, "played": played}, out / "world.pt")
    if a.online:
        publish()
    log, acc, t0, step0, t_pub, t_save, rl = out / "log.jsonl", [], time.time(), step, time.time(), time.time(), bool(a.rl or a.online)
    done = lambda: (out / "STOP").exists() or (time.time() - t0 >= a.minutes * 60 if a.minutes else step - step0 >= a.steps)
    while not done():
        if a.online:
            played += replay.ingest(out / "chunks", rng)
            if replay.steps < a.warm and not tapes:
                time.sleep(1.0)
                continue
        share = a.tape_share * max(0.0, 1.0 - step / a.tape_until) if a.online else 1.0
        taped = bool(tapes) and (not a.online or replay.steps < a.warm or rng.random() < share)
        b = tapes[int(rng.integers(len(tapes)))].sample(a.B, a.T, rng) if taped else replay.sample(a.B, a.T, rng)
        with torch.autocast("cuda", torch.bfloat16):
            loss, feat, m = world.model_loss(b)
            feat = feat.detach()
            la, lc = 0.0, 0.0
            if taped and a.bc > 0:
                la = -a.bc * (world.actor.logp(feat, b["act"]) * b["seen"]).sum() / b["seen"].sum().clamp(min=1)
                m["pad_nll"] = float(la) / a.bc
            if rl and not taped:
                pick = torch.randperm(a.B * a.T, device=dev)[:a.starts]
                l1, lc, mb = world.behaviour_loss(feat.flatten(0, 1)[pick], b["cont"].flatten()[pick], w_int=a.w_int)
                la, m = la + (l1 if step - step0 >= a.actor_after else 0.0), m | mb
        for o in opts.values():
            o.zero_grad(set_to_none=True)
        (loss + la + lc).backward()
        gn = {k: float(torch.nn.utils.clip_grad_norm_(g[k], clip[k])) for k in opts}
        for o in opts.values():
            o.step()
        if rl and not taped:
            world.slow_update()
        step += 1
        acc.append(m | {f"grad_{k}": v for k, v in gn.items()} | {"taped": float(taped)})
        if a.online and time.time() - t_pub >= 30:
            publish()
            t_pub = time.time()
        if time.time() - t_save >= 600:
            save()
            t_save = time.time()
        if step % a.every == 0 or done():
            keys = sorted({k for x in acc for k in x})
            row = {"step": step, "minutes": round((time.time() - t0) / 60, 2), "updates_per_s": round((step - step0) / (time.time() - t0), 2), "played": played} | {k: round(float(np.mean([x[k] for x in acc if k in x])), 5) for k in keys}
            if replay is not None:
                row["replay"] = {"ticks_in_memory": int(replay.filled.sum()) * replay.seg, "kept_offered": replay.offered, "star_segments": replay.stars, "replayed_per_played": round((step - step0) * a.B * a.T / max(played, 1), 2)}
            world.eval()
            if test is not None:
                row |= {"heldout": heldout(world, test, np.random.default_rng(1)), "openloop": openloop(world, test, np.random.default_rng(2))}
            row["surgery_grad_weight"] = surgery(world)
            world.train()
            with open(log, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            acc = []
    save()
    if a.online:
        publish()


if __name__ == "__main__":
    main()
