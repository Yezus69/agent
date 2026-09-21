import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from couch.agent import store
from couch.agent.s1 import CELLS, GEO, META, S1, Calibration, prior_logits
from couch.agent.signals import Eyes, Sig, Targets, scene
from couch.agent.skills import Mem, Mind

WINDOW = 64
GRACE = 10
ANCHOR = np.array([0.5, 0.8], np.float32)


class Words:
    def __init__(self, device, name="unsloth/embeddinggemma-300m"):
        self.tok, self.device, self.cache = AutoTokenizer.from_pretrained(name), device, {}
        self.model = AutoModel.from_pretrained(name).to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, text):
        if text not in self.cache:
            h = self.model(**self.tok([text], return_tensors="pt").to(self.device)).last_hidden_state
            self.cache[text] = F.normalize(h.mean(1), dim=-1)[0].float()
        return self.cache[text]


class Buffer:
    def __init__(self, T, n, P, nfac, nf, hidden, dev):
        z = lambda *s, dtype=torch.float32: torch.zeros((T + 1, n, *s), dtype=dtype, device=dev)
        self.x = {"patches": z(P, 768, dtype=torch.float16), "gray": z(2, 60, 80, dtype=torch.uint8), "text": z(768), "target": z(2, 768 + GEO)}
        self.x |= {"meta": z(META), "prev_pad": z(nfac, dtype=torch.long), "prior": z(nf), "done": z()}
        self.act, self.logp, self.val, self.h0 = z(nfac, dtype=torch.long), z(), z(), torch.zeros((n, hidden), device=dev)
        self.goal = np.full((T + 1, n), "", "U48")
        self.attempt, self.term = np.zeros((T + 1, n), np.int64), np.zeros((T + 1, n), np.int8)
        self.ep, self.etick = np.zeros((T + 1, n), np.int64), np.zeros((T + 1, n), np.int64)
        self.since = np.zeros((T + 1, n), np.int64)
        self.trust = torch.zeros((T + 1, n), device=dev)

    def carry(self, other, T):
        for k in self.x:
            self.x[k][0] = other.x[k][T]
        for a, b in ((self.act, other.act), (self.logp, other.logp), (self.val, other.val), (self.trust, other.trust)):
            a[0] = b[T]
        for a, b in ((self.goal, other.goal), (self.attempt, other.attempt), (self.term, other.term), (self.ep, other.ep), (self.etick, other.etick), (self.since, other.since)):
            a[0] = b[T]


def play(
    env,
    run,
    minutes,
    learn=True,
    resume=False,
    realtime=False,
    steps=128,
    record=4,
    delay=True,
    prior_scale=5.0,
    shuffle=False,
    watch=None,
    seed=0,
    lr=2.5e-4,
    gamma=0.995,
    lam=0.95,
    clip=0.2,
    epochs=3,
    ent_coef=0.005,
    kl_coef=0.2,
    max_norm=0.5,
    round_every=10,
    save_every=10,
    device="cuda",
):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run, dev, rng, lrng = Path(run), torch.device(device), np.random.default_rng(seed), np.random.default_rng(seed + 1)
    run.mkdir(parents=True, exist_ok=True)
    n, factors, buttons, T = env.n, list(env.factors), tuple(env.buttons), steps
    (run / "meta.json").write_text(json.dumps({"buttons": list(buttons), "factors": factors, "realtime": realtime}))
    nfac, nf = len(factors), sum(factors)
    eyes, words, mind = Eyes(dev, env.frame_hw), Words(dev), Mind(run / "mind")
    targets = Targets(mind.targets_dir, dev)
    P = (env.frame_hw[0] // 16) * (env.frame_hw[1] // 16)
    actor, learner = S1(factors, P).to(dev).eval(), S1(factors, P).to(dev)
    opt = torch.optim.Adam(learner.parameters(), lr=lr, eps=1e-5)
    calib, st, ckpt = Calibration(), {"updates": 0, "ticks": 0, "seconds": 0.0, "skipped": 0}, run / "ckpt.pt"
    if resume and not ckpt.exists():
        raise SystemExit(f"{ckpt} does not exist")
    if (resume or not learn) and ckpt.exists():
        k = torch.load(ckpt, map_location=dev, weights_only=False)
        learner.load_state_dict(k["s1"])
        opt.load_state_dict(k["opt"])
        calib.load(k["calib"])
        st = k["st"]
    elif learn and ckpt.exists():
        raise SystemExit(f"{ckpt} exists: pass --resume or choose a new run directory")
    actor.load_state_dict(learner.state_dict())

    def save():
        torch.save({"s1": learner.state_dict(), "opt": opt.state_dict(), "calib": calib.state(), "st": st}, run / "ckpt.tmp")
        os.replace(run / "ckpt.tmp", ckpt)

    def log(row):
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    bufs = [Buffer(T, n, P, nfac, nf, actor.hidden, dev) for _ in range(2)]
    hist = {}

    def reset_hist():
        K = len(targets.names)
        hist.update(match=np.full((WINDOW + T + 1, n, K, 4), np.nan, np.float32), pad=np.zeros((WINDOW + T + 1, n, nfac), np.int8))
        hist.update({k: np.zeros((WINDOW + T + 1, n), np.float32) for k in ("motion", "cut", "dark")})

    def sig(i, lo, hi):
        lo = max(lo, int(ep_row[i]))
        return Sig(targets.names, hist["match"][lo:hi, i], hist["motion"][lo:hi, i], hist["cut"][lo:hi, i], hist["dark"][lo:hi, i], hist["pad"][lo:hi, i], buttons, targets.hi)

    mind.refresh()
    targets.refresh()
    reset_hist()
    skills, broken, said = dict(mind.skills), set(), {}
    writers = [store.Writer(run, i, lambda: targets.names) for i in range(min(record, n))]
    goal, attempt, since, want, want_n = [None] * n, np.zeros(n, np.int64), np.zeros(n, np.int64), [None] * n, np.zeros(n, int)
    mems = [Mem(mind.ledger) for _ in range(n)]
    ep, etick, psucc, ep_row = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.float32), np.zeros(n, np.int64)
    lag = rng.integers(0, 2, n) if delay and not realtime else np.zeros(n, int)
    still, last_cut, tops = np.zeros(n, int), np.zeros(n, int), {}
    h = torch.zeros((n, actor.hidden), device=dev)
    queued = older = np.zeros((n, nfac), np.int64)
    queued[:, 0] = older[:, 0] = 12
    prev_frames = prev_cls = prev_gray = rel_prev = None
    lock, fresh, worker = threading.Lock(), [None], [None]
    cast = lambda: torch.autocast("cuda", torch.bfloat16)

    now = lambda: st["ticks"] // n

    def say(kind, key, every=600, **event):
        if now() - said.get((kind, key), -every) >= every:
            said[(kind, key)] = now()
            store.emit(run, kind, **event)

    def finish(i, outcome, b, t):
        name = goal[i]
        if outcome in ("success", "failure", "timeout"):
            mind.ledger.record(name, skills[name].version, outcome, int(since[i]), float(np.clip(psucc[i], 0, 1)))
            mems[i].finish(name, outcome)
        b.term[max(t - 1, 0), i] = {"success": 1, "failure": 2, "timeout": 3, "episode": 5}.get(outcome, 4)
        if i < len(writers):
            store.emit(run, "goal", env=i, ep=int(ep[i]), t0=int(etick[i] - since[i]), t1=int(etick[i]) + (outcome != "episode"), goal=name, outcome=outcome, p_success=float(psucc[i]))
        goal[i] = None

    def decide(i, b, t, row):
        s = sig(i, row - WINDOW + 1, row + 1)
        if goal[i] is not None and since[i] >= GRACE:
            k, own = skills[goal[i]], sig(i, max(row - WINDOW + 1, row - int(since[i])), row + 1)
            try:
                outcome = "success" if k.success(own) is True else "failure" if k.failure(own) is True else "timeout" if since[i] >= k.timeout else None
            except Exception as e:
                broken.add(goal[i])
                say("skill_error", goal[i], name=goal[i], message=repr(e))
                outcome = "error"
            if outcome:
                finish(i, outcome, b, t)
                r = mind.ledger.row(k.name)
                if r["attempts"] >= 30 and r["mean_ticks"] < 2 * GRACE:
                    broken.add(k.name)
                    say("skill_error", k.name, name=k.name, message=f"terminates after {r['mean_ticks']:.0f} ticks on average over {r['attempts']} attempts: success/failure must describe an effect the agent causes during the attempt, and failure means it can no longer succeed, not that it has not succeeded yet")
        if mind.program is None:
            return say("idle", "program", reason="no program")
        mems[i].ticks, mems[i].goal = int(since[i]), goal[i]
        try:
            w = mind.program(s, mems[i])
        except Exception as e:
            return say("skill_error", "program", name="program", message=repr(e))
        if w is not None and (w not in skills or w in broken):
            say("idle", w, reason=f"program asked for {w!r}, which is not an active skill")
            w = None
        if w is not None:
            for name in skills[w].targets:
                if name not in targets.names:
                    say("unknown_target", name, name=name, skill=w)
        want_n[i] = want_n[i] + 1 if w == want[i] else 1
        want[i] = w
        if w != goal[i] and (goal[i] is None or want_n[i] >= 3):
            if goal[i] is not None:
                finish(i, "switch", b, t)
            goal[i], since[i] = w, 0
            if w is not None:
                attempt[i] += 1
                mems[i].start(w)

    def geometry(m, name):
        if name not in targets.names:
            return np.zeros((n, GEO), np.float32)
        g = np.nan_to_num(m[:, targets.names.index(name)])
        return np.concatenate([g, (g[:, 2:3] >= targets.hi[name]).astype(np.float32)], 1)

    def condition(m):
        geos, descs = {}, {}

        def geo_of(name):
            if name not in geos:
                geos[name] = geometry(m, name)
            return geos[name]

        def desc_of(name):
            if name not in descs:
                descs[name] = targets.desc([name])[0]
            return descs[name]

        text, tgt = torch.zeros((n, 768), device=dev), torch.zeros((n, 2, 768 + GEO), device=dev)
        meta, rel, mode, named, beta = np.zeros((n, META), np.float32), np.full((n, 2), np.nan, np.float32), ["none"] * n, [()] * n, np.zeros(n, np.float32)
        names = sorted(skills)
        for i, g in enumerate(goal):
            if g is None:
                continue
            k = skills[g]
            c = skills[names[(names.index(g) + 1) % len(names)]] if shuffle else k
            text[i] = words(c.text)
            for j, name in enumerate(c.targets[:2]):
                tgt[i, j] = torch.cat([desc_of(name), torch.from_numpy(geo_of(name)[i]).to(dev)])
            meta[i] = (np.log1p(since[i]) / 6, 1.0, since[i] / max(k.timeout, 1))
            geo = [geo_of(name)[i] for name in k.targets[:2]]
            if geo and geo[0][4]:
                anchor = geo[1][:2] if len(geo) > 1 and geo[1][4] else ANCHOR
                rel[i] = geo[0][:2] - anchor
            mode[i], named[i], beta[i] = k.prior, tuple(k.buttons), prior_scale * (1 - mind.ledger.rate(g))
        return text, tgt, torch.from_numpy(meta).to(dev), rel, torch.from_numpy(prior_logits(factors, buttons, rel, mode, named, beta, calib)).to(dev)

    def update(b, snap, base_hist):
        t0 = time.perf_counter()
        rew, known, label = np.zeros((T, n), np.float32), np.zeros((T, n), np.float32), np.zeros((T, n), np.float32)
        for i in range(n):
            a = 0
            while a < T:
                if not b.attempt[a, i]:
                    a += 1
                    continue
                e = a
                while e + 1 < T and b.attempt[e + 1, i] == b.attempt[a, i] and not b.term[e, i]:
                    e += 1
                name, term = b.goal[a, i], int(b.term[e, i])
                if name in snap:
                    lo, hi = max(WINDOW + a - int(b.since[a, i]), 0), WINDOW + e + (term != 5) + 1
                    s = Sig(base_hist["names"], base_hist["match"][lo:hi, i], base_hist["motion"][lo:hi, i], base_hist["cut"][lo:hi, i], base_hist["dark"][lo:hi, i], base_hist["pad"][lo:hi, i], buttons, base_hist["hi"])
                    try:
                        p = np.asarray(snap[name].progress(s), np.float32)
                        p = np.convolve(np.concatenate([np.full(4, p[0], np.float32), p]), np.ones(5, np.float32) / 5, "valid")
                        d = np.clip(np.diff(p), -0.1, 0.1)
                        rew[a : e + 1, i] = np.nan_to_num(d if term != 5 else np.append(d, 0.0))[-(e - a + 1) :]
                    except Exception as err:
                        broken.add(name)
                        say("skill_error", name, name=name, message=repr(err))
                rew[e, i] += {1: 1.0, 2: -0.5}.get(term, 0.0)
                if term in (1, 2, 3):
                    known[a : e + 1, i], label[a : e + 1, i] = 1.0, float(term == 1)
                if i < len(writers) and term:
                    tops.setdefault(name, []).append([i, int(b.ep[a, i]), int(b.etick[a, i]), int(b.etick[e, i]) + 1 + (term != 5), float(rew[a : e + 1, i].sum())])
                a = e + 1
        rew_t, term_t = torch.from_numpy(rew).to(dev), torch.from_numpy((b.term[:T] > 0).astype(np.float32)).to(dev)
        has, known_t, label_t = torch.from_numpy((b.attempt[:T] > 0).astype(np.float32)).to(dev), torch.from_numpy(known).to(dev), torch.from_numpy(label).to(dev)
        prim = torch.nan_to_num(b.x["target"][:, :, 0, 768 : 768 + 4])
        eff_y = (prim[1 : T + 1][..., [0, 1, 3]] - prim[:T][..., [0, 1, 3]]) * 10
        seen_t = b.x["target"][:, :, 0, 768 + 4]
        eff_w = has * seen_t[:T] * seen_t[1 : T + 1] * (1 - term_t)
        with torch.no_grad():
            adv, last = torch.zeros((T, n), device=dev), torch.zeros(n, device=dev)
            for t in reversed(range(T)):
                live = (1 - term_t[t]) * (1 - b.x["done"][t + 1])
                delta = rew_t[t] + gamma * b.val[t + 1] * live - b.val[t]
                adv[t] = last = delta + gamma * lam * live * last
            ret = adv + b.val[:T]
        stats, groups = [], np.array_split(lrng.permutation(n), max(n // 8, 1))
        for _ in range(epochs):
            for g in groups:
                g = torch.from_numpy(g).to(dev)
                x = {k: v[:T, g] for k, v in b.x.items()}
                with cast():
                    _, lp, ent, v, succ, effect, drift, _ = learner(x, b.h0[g], b.act[:T, g])
                w = has[:, g]
                k = w.sum().clamp_min(1)
                a = adv[:, g]
                a = (a - (a * w).sum() / k) / (((a - (a * w).sum() / k).pow(2) * w).sum() / k).sqrt().add(1e-8)
                ratio = ((lp - b.logp[:T, g]) * w).exp()
                pg = (torch.max(-a * ratio, -a * ratio.clamp(1 - clip, 1 + clip)) * w).sum() / k
                v_loss = 0.5 * ((v - ret[:, g]).pow(2) * w).sum() / k
                s_loss = (F.binary_cross_entropy_with_logits(succ, label_t[:, g], reduction="none") * known_t[:, g]).sum() / known_t[:, g].sum().clamp_min(1)
                e_loss = (F.smooth_l1_loss(effect, eff_y[:, g], reduction="none").sum(-1) * eff_w[:, g]).sum() / eff_w[:, g].sum().clamp_min(1)
                d_loss = (drift * b.trust[:T, g] * w).sum() / k
                loss = pg + 0.5 * v_loss - ent_coef * (ent * w).sum() / k + 0.5 * s_loss + 0.5 * e_loss + kl_coef * d_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(learner.parameters(), max_norm)
                opt.step()
                stats.append(torch.stack([pg, v_loss, (ent * w).sum() / k, s_loss, e_loss, (((ratio - 1) - (lp - b.logp[:T, g])) * w).sum() / k, d_loss]).detach())
        st["updates"] += 1
        row = dict(zip(["pg", "v_loss", "entropy", "s_loss", "e_loss", "kl", "drift"], torch.stack(stats).mean(0).tolist()))
        row |= {"update": st["updates"], "ticks": st["ticks"], "reward": float(rew.sum() / n), "goal_frac": float(has.mean()), "update_s": round(time.perf_counter() - t0, 2)}
        row |= {"success": int((b.term[:T] == 1).sum()), "failure": int((b.term[:T] == 2).sum()), "timeout": int((b.term[:T] == 3).sum()), "skipped": st["skipped"], "calib": calib.k}
        log(row)
        print(json.dumps(row), flush=True)
        if st["updates"] % round_every == 0 and tops:
            store.emit(run, "round", update=st["updates"], skills={k: {**mind.ledger.row(k), "top": sorted(v, key=lambda c: -c[4])[:3]} for k, v in tops.items()})
            tops.clear()
        if st["updates"] % save_every == 0:
            save()
        with lock:
            fresh[0] = {k: v.detach().clone() for k, v in learner.state_dict().items()}

    t00, t, cur, lats = time.perf_counter(), 0, 0, []
    stop = lambda: (run / "STOP").exists() or time.perf_counter() - t00 > minutes * 60
    try:
        while not stop():
            b, send = bufs[cur], np.where(lag[:, None] > 0, older, queued)
            frames = env.step(send[:, : 1 + len(buttons)])
            d = env.dones()
            if watch:
                watch(env.telem(), d)
            lat = env.latency_ms() if realtime else None
            if lat is not None:
                lats.extend(np.asarray(lat, np.float32).tolist())
            with lock:
                if fresh[0]:
                    actor.load_state_dict(fresh[0])
                    fresh[0] = None
            ft = torch.from_numpy(frames).to(dev)
            patches, cls = eyes(ft)
            gray = F.interpolate(ft.permute(0, 3, 1, 2).float().mean(1, keepdim=True), (60, 80), mode="area").round().to(torch.uint8)[:, 0]
            if prev_frames is None:
                prev_frames, prev_cls, prev_gray = frames, cls, gray
            motion, cut, dark = scene(frames, prev_frames, cls, prev_cls)
            m = targets.match(patches).float().cpu().numpy() if targets.names else np.zeros((n, 0, 4), np.float32)
            row = WINDOW + t
            for i in map(int, np.flatnonzero(d)):
                if goal[i] is not None:
                    finish(i, "episode", b, t)
                ep_row[i], motion[i], cut[i] = row, 0.0, 0.0
                ep[i], etick[i], want[i], still[i] = ep[i] + 1, 0, None, 0
                mems[i].reset()
                prev_gray[i] = gray[i]
                if i < len(writers):
                    writers[i].end_episode()
                if delay and not realtime:
                    lag[i] = rng.integers(0, 2)
            hist["match"][row], hist["motion"][row], hist["cut"][row], hist["dark"][row], hist["pad"][row] = m, motion, cut, dark, send
            b.goal[t], b.attempt[t], b.term[t] = "", 0, 0
            for i in range(n):
                if n <= 8 or (now() + i) % 3 == 0:
                    decide(i, b, t, row)
                still[i] = still[i] + 1 if motion[i] < 0.004 and goal[i] is not None else 0
                if i < len(writers) and still[i] == 50:
                    store.emit(run, "stall", env=i, ep=int(ep[i]), tick=int(etick[i]), goal=goal[i])
                if i < len(writers) and cut[i] > 0.4 and now() - last_cut[i] > 20:
                    last_cut[i] = now()
                    store.emit(run, "cut", env=i, ep=int(ep[i]), tick=int(etick[i]))
            text, tgt, meta, rel, prior = condition(m)
            if rel_prev is not None:
                calib.update(CELLS[send[:, 0]], np.where(d[:, None], np.nan, rel_prev), rel)
            rel_prev = rel
            x = {"patches": patches, "gray": torch.stack([gray, prev_gray], 1), "text": text, "target": tgt, "meta": meta, "prev_pad": torch.from_numpy(send).to(dev), "prior": prior, "done": torch.from_numpy(d.astype(np.float32)).to(dev)}
            if t == 0:
                b.h0.copy_(h)
            h_before = h
            with torch.no_grad(), cast():
                a, lp, _, v, succ, _, _, h = actor({k: u.unsqueeze(0) for k, u in x.items()}, h)
            for k, u in x.items():
                b.x[k][t] = u
            b.act[t], b.logp[t], b.val[t] = a[0], lp[0], v[0]
            b.trust[t] = torch.tensor([1 - mind.ledger.rate(g) if g else 0.0 for g in goal], device=dev)
            psucc = torch.sigmoid(succ[0]).cpu().numpy()
            b.goal[t], b.attempt[t] = [g or "" for g in goal], np.where([g is not None for g in goal], attempt, 0)
            b.ep[t], b.etick[t], b.since[t] = ep, etick, since
            for i, w in enumerate(writers):
                w.add(frames[i], send[i], goal[i], 0.0, time.perf_counter_ns(), float(lat[i]) if lat is not None else 0.0, m[i], motion[i], cut[i], dark[i], psucc[i])
            older, queued = queued, a[0].cpu().numpy()
            prev_frames, prev_cls, prev_gray = frames, cls, gray
            since += [g is not None for g in goal]
            etick += 1
            st["ticks"] += n
            if t < T:
                t += 1
                continue
            busy = worker[0] is not None and worker[0].is_alive()
            if learn and busy and not realtime:
                worker[0].join()
                busy = False
            if learn and not busy and b.attempt[:T].any():
                snap, base = dict(skills), {k: v.copy() for k, v in hist.items()} | {"names": list(targets.names), "hi": targets.hi}
                worker[0] = threading.Thread(target=update, args=(b, snap, base), daemon=True)
                worker[0].start()
                cur = 1 - cur
                bufs[cur].carry(b, T)
                bufs[cur].h0.copy_(h_before)
            else:
                st["skipped"] += int(learn)
                b.carry(b, T)
                b.h0.copy_(h_before)
            for k in hist:
                hist[k][: WINDOW + 1] = hist[k][T : T + WINDOW + 1]
            ep_row = np.maximum(ep_row - T, 0)
            t = 1
            for w in writers:
                w.flush()
            mind.ledger.save()
            changed = targets.refresh()
            if mind.refresh() or changed:
                skills, broken = dict(mind.skills), set()
                goal = [g if g in skills else None for g in goal]
                for name, message in getattr(mind, "errors", {}).items():
                    say("skill_error", name, name=name, message=message)
            if changed:
                reset_hist()
                ep_row[:] = WINDOW
                goal, rel_prev = [None] * n, None
            st["seconds"] = time.perf_counter() - t00
    finally:
        if worker[0] is not None:
            worker[0].join()
        for w in writers:
            w.flush()
        if learn:
            save()
        mind.ledger.save()
    return {"ticks": st["ticks"], "lat_ms": lats}
