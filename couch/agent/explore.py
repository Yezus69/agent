import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def ortho(m, gain=math.sqrt(2)):
    nn.init.orthogonal_(m.weight, gain)
    nn.init.zeros_(m.bias)
    return m


def trunk(c, act):
    return nn.Sequential(
        ortho(nn.Conv2d(c, 32, 8, 4)), act(), ortho(nn.Conv2d(32, 64, 4, 2)), act(), ortho(nn.Conv2d(64, 64, 3, 1)), act(), nn.AdaptiveAvgPool2d(7), nn.Flatten()
    )


class Policy(nn.Module):
    def __init__(self, c, factors):
        super().__init__()
        self.factors = list(factors)
        self.body = nn.Sequential(trunk(c, nn.ReLU), ortho(nn.Linear(3136, 256)), nn.ReLU(), ortho(nn.Linear(256, 448)), nn.ReLU())
        self.extra = nn.Sequential(ortho(nn.Linear(448, 448), 0.1), nn.ReLU())
        self.actor = nn.Sequential(ortho(nn.Linear(448, 448), 0.01), nn.ReLU(), ortho(nn.Linear(448, sum(factors)), 0.01))
        self.value = ortho(nn.Linear(448, 2), 0.01)

    def forward(self, x, action=None):
        h = self.body(x.float() / 255)
        logp = [F.log_softmax(l, 1) for l in self.actor(h).float().split(self.factors, 1)]
        if action is None:
            action = torch.cat([torch.multinomial(p.exp(), 1) for p in logp], 1)
        lp = sum(p.gather(1, action[:, i : i + 1]).squeeze(1) for i, p in enumerate(logp))
        ent = sum(-(p.exp() * p).sum(1) for p in logp)
        v = self.value(self.extra(h) + h).float()
        return action, lp, ent, v[:, 0], v[:, 1]


class Rnd(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.pred = nn.Sequential(trunk(c, nn.LeakyReLU), ortho(nn.Linear(3136, 512)), nn.ReLU(), ortho(nn.Linear(512, 512)), nn.ReLU(), ortho(nn.Linear(512, 512)))
        self.target = nn.Sequential(trunk(c, nn.LeakyReLU), ortho(nn.Linear(3136, 512))).requires_grad_(False)

    def forward(self, x):
        return (self.pred(x) - self.target(x)).pow(2)


class Rms:
    def __init__(self, shape, dev):
        self.mean, self.var, self.count = torch.zeros(shape, device=dev, dtype=torch.float64), torch.ones(shape, device=dev, dtype=torch.float64), 1e-4

    def update(self, x):
        m, v, k = x.mean(0).double(), x.var(0, unbiased=False).double(), x.shape[0]
        d, tot = m - self.mean, self.count + k
        self.var = (self.var * self.count + v * k + d.pow(2) * self.count * k / tot) / tot
        self.mean, self.count = self.mean + d * k / tot, tot


def train(
    env,
    run,
    size,
    gray,
    minutes,
    watch,
    resume=False,
    extrinsic=None,
    steps=128,
    stack=4,
    norm_rollouts=50,
    save_every=25,
    seed=0,
    lr=1e-4,
    gammas=(0.999, 0.99),
    lam=0.95,
    coefs=(2.0, 1.0),
    clip=0.1,
    ent_coef=0.001,
    vf_coef=0.5,
    rnd_prop=0.25,
    epochs=4,
    minibatches=4,
    max_norm=0.5,
    bf16=False,
    prior=None,
    prior_ticks=(0, 600),
    prior_every=12,
    potential=None,
    potential_scale=5.0,
    potential_every=2,
    cfg=None,
):
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev, run, rng = torch.device("cuda"), Path(run), np.random.default_rng(seed)
    run.mkdir(parents=True, exist_ok=True)
    n, c, nf = env.n, 1 if gray else 3, len(env.factors)
    policy, rnd = Policy(c * stack, env.factors).to(dev).to(memory_format=torch.channels_last), Rnd(c).to(dev).to(memory_format=torch.channels_last)
    params = [*policy.parameters(), *rnd.pred.parameters()]
    opt = torch.optim.Adam(params, lr=lr, eps=1e-5)
    obs_rms, ret_rms, rewems = Rms((c, *size), dev), Rms((), dev), torch.zeros(n, device=dev)
    st = {"updates": 0, "decisions": 0, "seconds": 0.0, "init_decisions": 0}
    ckpt = run / "ckpt.pt"
    if resume:
        k = torch.load(ckpt, map_location=dev, weights_only=False)
        policy.load_state_dict(k["policy"])
        rnd.load_state_dict(k["rnd"])
        opt.load_state_dict(k["opt"])
        (obs_rms.mean, obs_rms.var, obs_rms.count), (ret_rms.mean, ret_rms.var, ret_rms.count) = k["obs_rms"], k["ret_rms"]
        st, watch.state = k["st"], k["watch"]
        if k.get("cfg", cfg) != cfg:
            raise SystemExit(f"resume with a different configuration: {k.get('cfg')} != {cfg}")
        if k["rewems"].shape == rewems.shape:
            rewems = k["rewems"]
        torch.set_rng_state(k["rng"][0].cpu())
        torch.cuda.set_rng_state(k["rng"][1].cpu())
    elif ckpt.exists():
        raise SystemExit(f"{ckpt} exists: pass --resume or choose a new run directory")

    def save():
        k = {"policy": policy.state_dict(), "rnd": rnd.state_dict(), "opt": opt.state_dict(), "st": st, "watch": watch.state, "rewems": rewems, "cfg": cfg}
        k |= {"obs_rms": (obs_rms.mean, obs_rms.var, obs_rms.count), "ret_rms": (ret_rms.mean, ret_rms.var, ret_rms.count)}
        k |= {"rng": (torch.get_rng_state(), torch.cuda.get_rng_state())}
        torch.save(k, run / "ckpt.tmp")
        os.replace(run / "ckpt.tmp", ckpt)

    def log(row):
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    pin = torch.empty((n, *env.frame_hw, 3), dtype=torch.uint8).pin_memory()
    phi_raw = ema = best = torch.zeros(n, device=dev)
    looks = 0
    luma = torch.tensor([0.299, 0.587, 0.114], device=dev).view(1, 3, 1, 1)

    def see(frames):
        nonlocal phi_raw, looks
        pin.numpy()[:] = frames
        raw_frames = pin.to(dev)
        looks += 1
        if potential and looks % potential_every == 0:
            dark = raw_frames.float().mean((1, 2, 3)) < 10
            phi_raw = torch.where(dark, phi_raw, potential_scale * potential(raw_frames).float())
        x = raw_frames.permute(0, 3, 1, 2).float()
        if gray:
            x = (x * luma).sum(1, keepdim=True)
        return F.interpolate(x, size, mode="area").round().to(torch.uint8)

    def act(a):
        frames = env.step(a)
        d, t = env.dones(), env.telem()
        watch.step(t, d)
        return frames, d, t

    def push(hist, x, d):
        return torch.cat([hist[:, c:] * (1 - d).to(torch.uint8).view(n, 1, 1, 1), x], 1)

    def normed(x):
        return ((x.float() - mean) / std).clamp(-5, 5).contiguous(memory_format=torch.channels_last)

    def chunked(f, x, k=4096):
        return torch.cat([f(x[i : i + k]) for i in range(0, len(x), k)])

    random = lambda: np.stack([rng.integers(f, size=n) for f in env.factors], 1)
    stop = lambda: (run / "STOP").exists() or time.perf_counter() - t00 > minutes * 60
    t00 = time.perf_counter()
    hist, done = torch.zeros((n, c * stack, *size), dtype=torch.uint8, device=dev), torch.zeros(n, device=dev)
    for r in range(1 if resume else norm_rollouts):
        if stop():
            break
        buf = []
        for _ in range(stack if resume else steps):
            frames, d, _ = act(random())
            view = frames
            buf.append(see(frames))
            hist = push(hist, buf[-1], done)
            done = torch.from_numpy(d).to(dev).float()
        if not resume:
            obs_rms.update(torch.cat(buf).float())
            st["init_decisions"] += n * steps
    watch.report()
    ema = best = phi_raw
    mean, std = obs_rms.mean.float(), obs_rms.var.sqrt().float()
    log({"init_decisions": st["init_decisions"], "init_s": time.perf_counter() - t00, "resume": resume, "n": n, "factors": list(env.factors), "size": list(size), "gray": gray, "cfg": cfg})

    obs = torch.zeros((steps, n, c * stack, *size), dtype=torch.uint8, device=dev)
    nxt = torch.zeros((steps, n, c, *size), dtype=torch.uint8, device=dev)
    acts = torch.zeros((steps, n, nf), dtype=torch.long, device=dev)
    logps, rext, dones = (torch.zeros((steps, n), device=dev) for _ in range(3))
    own = torch.ones((steps, n), device=dev)
    age, lead, g = np.zeros(n, int), rng.integers(prior_ticks[0], prior_ticks[1] + 1, n) if prior else np.zeros(n, int), 0
    chunk, ptr = None, np.full(n, 10**9)
    vals = torch.zeros((2, steps + 1, n), device=dev)
    cast = lambda: torch.autocast("cuda", torch.bfloat16, enabled=bf16)
    while not stop():
        t0, tm = time.perf_counter(), {"env": 0.0, "act": 0.0, "see": 0.0}
        for t in range(steps):
            ta = time.perf_counter()
            obs[t], dones[t] = hist, done
            with torch.no_grad(), cast():
                a, logps[t], _, vals[0, t], vals[1, t] = policy(hist.contiguous(memory_format=torch.channels_last))
            a = a.cpu().numpy()
            if prior:
                led = age < lead
                if g % prior_every == 0 and led.any():
                    i = np.flatnonzero(led)
                    plan = prior(view[i])
                    if chunk is None:
                        chunk = np.zeros((n, *plan.shape[1:]), int)
                    chunk[i], ptr[i] = plan, 0
                has = led & (ptr < (chunk.shape[1] if chunk is not None else 0))
                a[led] = random()[led]
                if has.any():
                    a[has] = chunk[has, ptr[has]]
                    ptr[has] += 1
                own[t] = torch.from_numpy(~led).to(dev).float()
            acts[t] = torch.from_numpy(a).to(dev)
            tb = time.perf_counter()
            frames, d, tel = act(a)
            view, g = frames, g + 1
            age += 1
            if prior and d.any():
                age[d], lead[d], ptr[d] = 0, rng.integers(prior_ticks[0], prior_ticks[1] + 1, int(d.sum())), 10**9
            tc = time.perf_counter()
            if extrinsic:
                rext[t] = torch.from_numpy(extrinsic(tel)).to(dev).float()
            nxt[t] = x = see(frames)
            if potential:
                fresh = torch.from_numpy(d).to(dev) | (done > 0)
                ema = torch.where(fresh, phi_raw, 0.85 * ema + 0.15 * phi_raw)
                fresh = fresh | (own[t] == 0)
                rext[t] = (torch.maximum(ema, best) - best) * (~fresh).float()
                best = torch.where(fresh, ema, torch.maximum(ema, best))
            hist = push(hist, x, done)
            done = torch.from_numpy(d).to(dev).float()
            td = time.perf_counter()
            tm["act"] += tb - ta
            tm["env"] += tc - tb
            tm["see"] += td - tc
        with torch.no_grad():
            with cast():
                _, _, _, vals[0, steps], vals[1, steps] = policy(hist.contiguous(memory_format=torch.channels_last))
            raw = chunked(lambda x: rnd(normed(x)).sum(1) / 2, nxt.flatten(0, 1)).view(steps, n)
            rets = torch.zeros_like(raw)
            for t in range(steps):
                rets[t] = rewems = rewems * gammas[1] + raw[t]
            ret_rms.update(rets.flatten())
            rint = raw / ret_rms.var.sqrt().float()
            adv, last = torch.zeros((2, steps, n), device=dev), torch.zeros((2, n), device=dev)
            for t in reversed(range(steps)):
                live = 1 - (dones[t + 1] if t + 1 < steps else done)
                delta = torch.stack([rext[t] + gammas[0] * vals[0, t + 1] * live, rint[t] + gammas[1] * vals[1, t + 1]]) - vals[:, t]
                adv[:, t] = last = delta + lam * torch.stack([gammas[0] * live * last[0], gammas[1] * last[1]])
            ret = (adv + vals[:, :steps]).flatten(1)
            k_own = own.sum().clamp_min(1)
            adv_mu = (adv * own).sum((1, 2), keepdim=True) / k_own
            adv_sd = (((adv - adv_mu).pow(2) * own).sum((1, 2)) / k_own).sqrt()
            if potential or extrinsic:
                b_adv = (coefs[0] * adv[0] / (adv_sd[0] + 1e-8) + coefs[1] * adv[1] / (adv_sd[1] + 1e-8)).flatten()
            else:
                b_adv = (coefs[0] * adv[0] + coefs[1] * adv[1]).flatten()
            obs_rms.update(nxt.flatten(0, 1).float())
            mean, std = obs_rms.mean.float(), obs_rms.var.sqrt().float()
        b_obs, b_nxt, b_act, b_lp, b_own = obs.flatten(0, 1), nxt.flatten(0, 1), acts.flatten(0, 1), logps.flatten(), own.flatten()
        torch.cuda.synchronize()
        tu, stats = time.perf_counter(), []
        for _ in range(epochs):
            for mb in torch.randperm(steps * n, device=dev).chunk(minibatches):
                with cast():
                    _, lp, ent, ve, vi = policy(b_obs[mb].contiguous(memory_format=torch.channels_last), b_act[mb])
                err = rnd(normed(b_nxt[mb])).mean(1)
                mask = (torch.rand(len(mb), device=dev) < rnd_prop).float()
                rnd_loss = (err * mask).sum() / mask.sum().clamp_min(1)
                w = b_own[mb]
                k = w.sum().clamp_min(1)
                ratio, a = ((lp - b_lp[mb]) * w).exp(), b_adv[mb]
                mu = (a * w).sum() / k
                a = (a - mu) / (((a - mu).pow(2) * w).sum() / k).sqrt().add(1e-8)
                pg = (torch.max(-a * ratio, -a * ratio.clamp(1 - clip, 1 + clip)) * w).sum() / k
                ve_loss, vi_loss = 0.5 * ((ve - ret[0, mb]).pow(2) * w).sum() / k, 0.5 * ((vi - ret[1, mb]).pow(2) * w).sum() / k
                loss = pg - ent_coef * (ent * w).sum() / k + vf_coef * (ve_loss + vi_loss) + rnd_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, max_norm)
                opt.step()
                stats.append(torch.stack([pg, (ent * w).sum() / k, ve_loss, vi_loss, rnd_loss, (((ratio - 1) - (lp - b_lp[mb])) * w).sum() / k, (((ratio - 1).abs() > clip).float() * w).sum() / k]).detach())
        s = torch.stack(stats).mean(0).tolist()
        now = time.perf_counter()
        st["updates"] += 1
        st["decisions"] += n * steps
        st["seconds"] += now - t0
        row = {"update": st["updates"], "decisions": st["decisions"], "wall_s": round(st["seconds"], 1), "dec_s": round(n * steps / (now - t0)), "dec_s_avg": round(st["decisions"] / st["seconds"])}
        row |= {"int_raw": raw.mean().item(), "int_raw_max": raw.max().item(), "int_norm": rint.mean().item(), "ext": rext.sum().item() / n}
        row |= dict(zip(["pg_loss", "entropy", "v_loss_ext", "v_loss_int", "rnd_loss", "approx_kl", "clipfrac"], s))
        row |= {"v_ext": vals[0].mean().item(), "v_int": vals[1].mean().item(), "env_s": round(tm["env"], 2), "act_s": round(tm["act"], 2), "see_s": round(tm["see"], 2), "update_s": round(now - tu, 2)}
        row |= {"own": own.mean().item(), "phi": ema.mean().item() / potential_scale, "best": best.mean().item() / potential_scale, "adv_ext_sd": adv_sd[0].item(), "adv_int_sd": adv_sd[1].item(), "telem": watch.report()}
        log(row)
        print(json.dumps(row), flush=True)
        if st["updates"] % save_every == 0:
            save()
    save()
