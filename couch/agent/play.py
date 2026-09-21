import json
import os
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from couch.agent import store
from couch.agent.s1 import GEO, META, S1, prior_logits
from couch.agent.signals import Eyes, Sig, Targets, scene
from couch.agent.skills import GRACE, WINDOW, Mem, Mind

CHUNK = 64
SHAPE = 0.5
ANCHOR = np.array([0.5, 0.8], np.float32)
TERMINAL = {"success": 1.0, "failure": -0.5, "timeout": 0.0}


class Words:
    def __init__(self, device, name="unsloth/embeddinggemma-300m"):
        self.tok, self.device, self.cache = AutoTokenizer.from_pretrained(name), device, {}
        self.model = AutoModel.from_pretrained(name).to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, text):
        if text not in self.cache:
            h = self.model(**self.tok([text], return_tensors="pt").to(self.device)).last_hidden_state
            self.cache[text] = F.normalize(h.mean(1), dim=-1)[0].float().cpu().numpy()
        return self.cache[text]


class Ring:
    def __init__(self, size, n, P, nfac, nf, hidden):
        z = lambda *s, dtype=torch.float32: torch.zeros((size, n, *s), dtype=dtype)
        self.size = size
        self.x = {"patches": z(P, 768, dtype=torch.float16), "gray": z(2, 60, 80, dtype=torch.uint8), "text": z(768), "target": z(2, 768 + GEO)}
        self.x |= {"meta": z(META), "prev_pad": z(nfac, dtype=torch.long), "prior": z(nf)}
        self.y = {"act": z(nfac, dtype=torch.long), "logp": z(nfac), "open": z(nfac), "val": z(), "h0": z(hidden), "ret": z(), "adv": z(), "known": z(), "label": z()}

    def take(self, i, a, L):
        pos = torch.arange(a, a + L) % self.size
        return {k: v[pos, i] for k, v in (self.x | self.y).items()}


def batch(chunks, dev):
    out = {k: torch.zeros((CHUNK, len(chunks), *v.shape[1:]), dtype=v.dtype, device=dev) for k, v in chunks[0].items()}
    w = torch.zeros((CHUNK, len(chunks)), device=dev)
    for j, c in enumerate(chunks):
        L = len(c["act"])
        w[:L, j] = 1
        for k, v in c.items():
            out[k][:L, j] = v.to(dev, non_blocking=True)
    return out, w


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
    lr=1e-4,
    gamma=0.999,
    lam=0.95,
    clip=0.2,
    ent_coef=0.001,
    max_norm=0.5,
    ring=768,
    replay_ticks=30000,
    reuse=8,
    round_every=20,
    save_every=200,
    device="cuda",
):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run, dev, rng, lrng = Path(run), torch.device(device), np.random.default_rng(seed), np.random.default_rng(seed + 1)
    run.mkdir(parents=True, exist_ok=True)
    n, factors, buttons, H = env.n, list(env.factors), tuple(env.buttons), ring
    (run / "meta.json").write_text(json.dumps({"buttons": list(buttons), "factors": factors, "realtime": realtime}))
    nfac, nf = len(factors), sum(factors)
    eyes, words, mind = Eyes(dev, env.frame_hw), Words(dev), Mind(run / "mind")
    targets = Targets(mind.targets_dir, dev)
    P = (env.frame_hw[0] // 16) * (env.frame_hw[1] // 16)
    actor, learner = S1(factors, P).to(dev).eval(), S1(factors, P).to(dev)
    opt = torch.optim.Adam(learner.parameters(), lr=lr, eps=1e-5)
    st, ckpt = {"updates": 0, "ticks": 0, "seconds": 0.0, "dropped": 0, "stale": 0}, run / "ckpt.pt"
    if resume and not ckpt.exists():
        raise SystemExit(f"{ckpt} does not exist")
    if (resume or not learn) and ckpt.exists():
        k = torch.load(ckpt, map_location=dev, weights_only=False)
        learner.load_state_dict(k["s1"])
        opt.load_state_dict(k["opt"])
        st |= k["st"]
    elif learn and ckpt.exists():
        raise SystemExit(f"{ckpt} exists: pass --resume or choose a new run directory")
    actor.load_state_dict(learner.state_dict())

    def save():
        torch.save({"s1": learner.state_dict(), "opt": opt.state_dict(), "st": st}, run / "ckpt.tmp")
        os.replace(run / "ckpt.tmp", ckpt)

    def log(row):
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    R = Ring(H, n, P, nfac, nf, actor.hidden) if learn else None
    slots = R.x | R.y if learn else {}
    hist, descs = {}, {}

    def reset_hist():
        hist.update(names=list(targets.names), hi=targets.hi, match=np.full((H, n, len(targets.names), 4), np.nan, np.float32), pad=np.zeros((H, n, nfac), np.int8))
        hist.update({k: np.zeros((H, n), np.float32) for k in ("motion", "cut", "dark")})
        descs.clear()
        descs.update({name: targets.desc([name])[0].cpu().numpy() for name in targets.names})

    def sig(i, lo, hi):
        rows = np.arange(max(lo, int(ep_start[i]), tick - H + 1), hi) % H
        return Sig(hist["names"], hist["match"][rows, i], hist["motion"][rows, i], hist["cut"][rows, i], hist["dark"][rows, i], hist["pad"][rows, i], buttons, hist["hi"])

    mind.refresh()
    targets.refresh()
    reset_hist()
    skills, broken, said = dict(mind.skills), set(), {}
    writers = [store.Writer(run, i, lambda: targets.names) for i in range(min(record, n))]
    goal, since, want, want_n = [None] * n, np.zeros(n, np.int64), [None] * n, np.zeros(n, int)
    segs, seg0, mark, parked = [[] for _ in range(n)], np.zeros(n, np.int64), np.zeros(n, np.int64), [None] * n
    mems, won = [Mem(mind.ledger) for _ in range(n)], [set() for _ in range(n)]
    ep, etick, psucc, ep_start = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.float32), np.zeros(n, np.int64)
    ep[: len(writers)] = [w.ep for w in writers]
    lag = rng.integers(0, 2, n) if delay and not realtime else np.zeros(n, int)
    still, last_cut, tops = np.zeros(n, int), np.zeros(n, int), {}
    blank = lambda: {"began": time.time(), "episodes": 0, "depth": 0, "goal_ticks": 0, "ticks": 0, "skills": {}, "reached": {}, "press": np.zeros(nfac - 1)}
    win = blank()
    h = torch.zeros((n, actor.hidden), device=dev)
    queued = older = np.zeros((n, nfac), np.int64)
    queued[:, 0] = older[:, 0] = 12
    prev_ft = prev_cls = prev_gray = None
    lock, fresh, closed, pending, recent, fresh_l, halt = threading.Lock(), [None], deque(), deque(), deque(), deque(), threading.Event()
    cast = lambda: torch.autocast("cuda", torch.bfloat16)
    tick = 0

    now = lambda: st["ticks"] // n

    def say(kind, key, every=600, **event):
        if now() - said.get((kind, key), -every) >= every:
            said[(kind, key)] = now()
            store.emit(run, kind, **event)

    def shaped(i, k, lo, hi):
        try:
            p = SHAPE * k.progress(sig(i, lo, hi))
            return np.diff(np.convolve(np.concatenate([np.full(4, p[0], np.float32), p]), np.ones(5, np.float32) / 5, "valid"))
        except Exception as err:
            broken.add(k.name)
            say("skill_error", k.name, name=k.name, message=repr(err))
            return np.zeros(max(hi - lo - 1, 0), np.float32)

    def local(i, k, e, boot, last=0.0):
        a, mark[i] = max(int(mark[i]), tick - H + CHUNK), e + 1
        if e < a:
            return
        r = np.zeros(e - a + 1, np.float32)
        d = shaped(i, k, int(seg0[i]), e + 2)[-len(r) :]
        r[len(r) - len(d) :] = d
        r[-1] += last
        pos = torch.arange(a, e + 1) % H
        val, adv, gae = R.y["val"][pos, i].numpy(), np.zeros_like(r), 0.0
        for j in reversed(range(len(r))):
            adv[j] = gae = r[j] + gamma * boot - val[j] + gamma * lam * gae
            boot = val[j]
        R.y["adv"][pos, i] = torch.from_numpy(adv)
        recent.append((i, a, e, k.name, k.version, st["updates"]))

    def settle(i, k, outcome, spans, judged):
        spans = [(max(a, tick - H + CHUNK), e) for a, e in spans if e >= max(a, tick - H + CHUNK)]
        if not spans or outcome == "error":
            return 0.0
        rs = []
        for j, (a, e) in enumerate(spans):
            r = np.zeros(e - a + 1, np.float32)
            d = shaped(i, k, a, e + 1 + (judged or j + 1 < len(spans)))
            r[: len(d)] = d
            rs.append(r)
        rs[-1][-1] += TERMINAL.get(outcome, 0.0)
        total, nxt = float(sum(r.sum() for r in rs)), 0.0
        if outcome not in TERMINAL:
            nxt = float(R.y["val"][spans[-1][1] % H, i])
            spans[-1], rs[-1] = (spans[-1][0], spans[-1][1] - 1), rs[-1][:-1]
        for (a, e), r in zip(reversed(spans), reversed(rs)):
            g = np.zeros_like(r)
            for j in reversed(range(len(r))):
                g[j] = nxt = r[j] + gamma * nxt
            if len(r):
                pos = torch.arange(a, e + 1) % H
                R.y["ret"][pos, i] = torch.from_numpy(g)
                R.y["known"][pos, i], R.y["label"][pos, i] = float(outcome in TERMINAL), float(outcome == "success")
                closed.append((i, a, e, k.name, k.version, outcome == "success"))
        return total

    def finish(i, outcome, judged=True):
        k, spans = skills[goal[i]], segs[i] + [(int(seg0[i]), tick - 1)]
        if outcome in TERMINAL:
            mems[i].finish(k.name, outcome)
        if outcome in TERMINAL and k.name not in mind.suspect:
            mind.ledger.record(k.name, k.version, outcome, int(since[i]), float(np.clip(psucc[i], 0, 1)))
            row = win["skills"].setdefault(k.name, [0, 0])
            row[0], row[1] = row[0] + 1, row[1] + (outcome == "success")
            if outcome == "success":
                won[i].add(k.name)
        else:
            mind.ledger.censor(k.name, k.version)
        verdict = "switch" if k.name in mind.suspect else outcome
        if learn and verdict in TERMINAL and judged:
            local(i, k, tick - 1, 0.0, TERMINAL[verdict])
        elif learn:
            local(i, k, tick - 2, float(R.y["val"][(tick - 1) % H, i]))
        total = settle(i, k, verdict, spans, judged) if learn else 0.0
        if i < len(writers):
            t0, t1 = int(etick[i] - (tick - spans[0][0])), int(etick[i]) + (outcome != "episode")
            store.emit(run, "goal", env=i, ep=int(ep[i]), t0=max(t0, 0), t1=t1, goal=k.name, outcome=outcome, p_success=float(psucc[i]))
            tops.setdefault(k.name, []).append([i, int(ep[i]), max(t0, 0), t1, total + (outcome == "success")])
        goal[i], segs[i] = None, []

    def drop(i):
        if parked[i] and skills.get(parked[i][0]) is parked[i][3]:
            mind.ledger.censor(parked[i][0], parked[i][3].version)
            if learn:
                settle(i, parked[i][3], "switch", parked[i][2], True)
        parked[i] = None

    def decide(i):
        if goal[i] is not None and since[i] >= GRACE:
            k, own = skills[goal[i]], sig(i, max(tick - WINDOW + 1, segs[i][0][0] if segs[i] else int(seg0[i])), tick + 1)
            try:
                outcome = "success" if k.success(own) is True else "failure" if k.failure(own) is True else "timeout" if since[i] >= k.timeout else None
            except Exception as e:
                broken.add(goal[i])
                say("skill_error", goal[i], name=goal[i], message=repr(e))
                outcome = "error"
            if outcome:
                finish(i, outcome)
                r = mind.ledger.row(k.name)
                if r["attempts"] >= 30 and r["mean_ticks"] <= GRACE + 1:
                    broken.add(k.name)
                    say("skill_error", k.name, name=k.name, message=f"ends at the first judged tick on average ({r['mean_ticks']:.0f} ticks over {r['attempts']} attempts): its verdict is already true when the attempt starts. success/failure must describe an effect the agent causes during the attempt")
        if mind.program is None:
            return say("idle", "program", reason="no program")
        mems[i].ticks, mems[i].goal, mems[i].now = int(since[i]), goal[i], int(etick[i])
        s, w = sig(i, tick - WINDOW + 1, tick + 1), None
        for name, program in (("program", mind.program), ("previous program", mind.fallback)):
            try:
                w = program(s, mems[i]) if program else None
            except Exception as e:
                say("skill_error", name, name=name, message=repr(e))
            if w is not None and (w not in skills or w in broken):
                say("idle", w, reason=f"{name} asked for {w!r}, which is not an active skill")
                w = None
            if w is not None:
                if name != "program":
                    say("program_gap", w, reason=f"the active program returned no usable goal where the previous program returns {w!r}; the previous program's goal is being used. Fix the program: it must never leave the agent without a goal where the previous one had one")
                break
        for name in skills[w].targets if w else ():
            if name not in targets.names:
                say("unknown_target", name, name=name, skill=w)
        want_n[i] = want_n[i] + 1 if w == want[i] else 1
        want[i] = w
        if w != goal[i] and (goal[i] is None or want_n[i] >= 3):
            if goal[i] is not None:
                drop(i)
                if learn:
                    local(i, skills[goal[i]], tick - 2, float(R.y["val"][(tick - 1) % H, i]))
                parked[i] = (goal[i], int(since[i]), segs[i] + [(int(seg0[i]), tick - 1)], skills[goal[i]])
            elif parked[i] and parked[i][0] != w:
                drop(i)
            goal[i], since[i], segs[i], seg0[i], mark[i] = w, 0, [], tick, tick
            if parked[i] and parked[i][0] == w:
                since[i], segs[i], parked[i] = parked[i][1], parked[i][2], None
            if w is not None:
                mems[i].start(w)

    def condition(m):
        text, tgt, meta = np.zeros((n, 768), np.float32), np.zeros((n, 2, 768 + GEO), np.float32), np.zeros((n, META), np.float32)
        rel, mode, named, beta = np.full((n, 2), np.nan, np.float32), ["none"] * n, [()] * n, np.zeros(n, np.float32)
        opened = np.zeros((n, nfac), np.float32)
        names, geos = sorted(skills), {}
        for name in targets.names:
            g = np.nan_to_num(m[:, targets.names.index(name)])
            geos[name] = np.concatenate([g, (g[:, 2:3] >= targets.hi[name]).astype(np.float32)], 1)
        for i, g in enumerate(goal):
            if g is None:
                continue
            k = skills[g]
            c = skills[names[(names.index(g) + 1) % len(names)]] if shuffle else k
            text[i] = words(c.text)
            for j, name in enumerate(c.targets[:2]):
                if name in geos:
                    tgt[i, j] = np.concatenate([descs[name], geos[name][i]])
            meta[i] = (np.log1p(since[i]) / 6, 1.0, since[i] / max(k.timeout, 1))
            geo = [geos[name][i] for name in k.targets[:2] if name in geos]
            if len(geo) == len(k.targets[:2]) and geo and geo[0][4]:
                rel[i] = geo[0][:2] - (geo[1][:2] if len(geo) > 1 and geo[1][4] else ANCHOR)
            mode[i], named[i], beta[i] = k.prior, tuple(k.buttons), prior_scale * (1 - mind.ledger.rate(g))
            opened[i] = [1.0] + [b in k.buttons for b in buttons]
        prior = prior_logits(factors, buttons, rel, mode, named, beta, queued[:, 0])
        return tuple(torch.from_numpy(v).to(dev) for v in (text, tgt, meta, prior, opened))

    def learn_loop():
        replay, stats, t_step = [], [], time.perf_counter()
        usable = lambda a, name, version: tick - a <= H - 16 and name in skills and skills[name].version == version and name not in mind.suspect
        cut = lambda a, e: [(c, min(CHUNK, e + 1 - c)) for c in range(a, e + 1, CHUNK) if e + 1 - c >= 4]
        while not halt.is_set():
            while closed:
                i, a, e, name, version, won = closed.popleft()
                pending.extend((i, c, L, name, version, won) for c, L in cut(a, e))
            while recent:
                i, a, e, name, version, born = recent.popleft()
                fresh_l.extend((i, c, L, name, version, born) for c, L in cut(a, e))
            while realtime and len(pending) > 96:
                pending.popleft()
                st["dropped"] += 1
            if len(pending) + len(fresh_l) < 8 and not ((pending or fresh_l) and time.perf_counter() - t_step > 2):
                time.sleep(0.02)
                continue
            t_step = time.perf_counter()
            loc, new = [], []
            while fresh_l and len(loc) < 8:
                i, a, L, name, version, born = fresh_l.popleft()
                if usable(a, name, version) and st["updates"] - born <= 8:
                    loc.append(R.take(i, a, L))
                else:
                    st["stale"] += 1
            while pending and len(new) < 8:
                i, a, L, name, version, won = pending.popleft()
                if not usable(a, name, version):
                    st["dropped"] += 1
                    continue
                new.append(R.take(i, a, L))
                if won:
                    replay.append([name, version, new[-1], 0])
            replay = [r for r in replay if r[3] < reuse and r[0] in skills and skills[r[0]].version == r[1] and r[0] not in mind.suspect]
            count = {}
            for r in replay:
                count[r[0]] = count.get(r[0], 0) + 1
            while sum(len(r[2]["act"]) for r in replay) > replay_ticks:
                big = max(count, key=count.get)
                replay.remove(next(r for r in replay if r[0] == big))
                count[big] -= 1
            if not loc and not new:
                continue
            share = np.array([1 / count[r[0]] for r in replay])
            old = [replay[j] for j in lrng.choice(len(replay), min(8, max(len(replay) // 4, 1)), replace=False, p=share / share.sum())] if replay else []
            for r in old:
                r[3] += 1
            data, w = batch(loc + new + [r[2] for r in old], dev)
            kind = torch.tensor([0] * len(loc) + [1] * len(new) + [2] * len(old), device=dev)
            wl, ww, wi = w * (kind == 0), w * (kind == 1), w * (kind > 0)
            mean = lambda x, m: (x * m).sum() / m.sum().clamp_min(1)
            with cast():
                _, lp, ent, v, succ, _, drift, _ = learner({k: data[k] for k in R.x}, data["h0"][0], data["act"])
            lp = (lp * data["open"]).sum(-1)
            step = (lp - (data["logp"] * data["open"]).sum(-1)) * wl
            ratio, kl = step.exp(), mean(step.exp() - 1 - step, wl)
            pg = -mean(torch.min(ratio * data["adv"], ratio.clamp(1 - clip, 1 + clip) * data["adv"]), wl) * (kl < 0.02)
            weight = (data["ret"] - v.detach() - 0.05).clamp(0, 1) * data["known"] * data["label"]
            imitate = -mean(weight * lp, wi)
            v_loss, known = mean(F.huber_loss(v, data["ret"], reduction="none"), ww), data["known"] * ww
            s_loss = mean(F.binary_cross_entropy_with_logits(succ, data["label"], reduction="none"), known)
            loss = pg + imitate + 0.5 * v_loss + 0.1 * s_loss - ent_coef * mean(ent, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learner.parameters(), max_norm)
            opt.step()
            st["updates"] += 1
            stats.append(torch.stack([pg, kl, imitate, mean(weight, wi), v_loss, s_loss, mean(ent, w), mean(drift, w), mean(v - data["ret"], known), wl.sum(), ww.sum(), (wi - ww).sum()]).detach())
            with lock:
                fresh[0] = {k: v.detach().clone() for k, v in learner.state_dict().items()}
            if len(stats) == 20:
                names = ["pg", "kl", "imitate", "weight", "v_loss", "s_loss", "stick_entropy", "drift", "v_bias", "local_ticks", "whole_ticks", "replay_ticks"]
                row = {k: round(x, 4) for k, x in zip(names, torch.stack(stats).mean(0).tolist())}
                log(row | {"update": st["updates"], "ticks": st["ticks"], "held": count, "pending": len(pending) + len(fresh_l), "dropped": st["dropped"], "stale": st["stale"]})
                stats = []
            if st["updates"] % save_every == 0:
                save()

    worker = threading.Thread(target=learn_loop, daemon=True)
    if learn:
        worker.start()
    t00 = t_win = time.perf_counter()
    lats = []
    stop = lambda: (run / "STOP").exists() or time.perf_counter() - t00 > minutes * 60
    try:
        while not stop():
            send = np.where(lag[:, None] > 0, older, queued)
            frames = env.step(send)
            d, live = env.dones(), env.live()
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
            if prev_ft is None:
                prev_ft, prev_cls, prev_gray = ft, cls, gray
            motion, cut, dark = scene(ft, prev_ft, cls, prev_cls)
            m = targets.match(patches).float().cpu().numpy() if targets.names else np.zeros((n, 0, 4), np.float32)
            for i in map(int, np.flatnonzero(d | ~live)):
                if goal[i] is not None:
                    finish(i, "episode", False)
                drop(i)
                ep_start[i], motion[i], cut[i], want[i], still[i] = tick, 0.0, 0.0, None, 0
                if not d[i]:
                    continue
                win["episodes"], win["depth"] = win["episodes"] + 1, win["depth"] + len(won[i])
                for name in won[i]:
                    win["reached"][name] = win["reached"].get(name, 0) + 1
                won[i].clear()
                ep[i], etick[i] = ep[i] + 1, 0
                mems[i].reset()
                prev_gray[i] = gray[i]
                if i < len(writers):
                    writers[i].end_episode()
                if delay and not realtime:
                    lag[i] = rng.integers(0, 2)
            row = tick % H
            hist["match"][row], hist["motion"][row], hist["cut"][row], hist["dark"][row], hist["pad"][row] = m, motion, cut, dark, send
            for i in map(int, np.flatnonzero(live)):
                decide(i)
                still[i] = still[i] + 1 if motion[i] < 0.012 and goal[i] is not None else 0
                if i < len(writers) and still[i] == 50:
                    store.emit(run, "stall", env=i, ep=int(ep[i]), tick=int(etick[i]), goal=goal[i])
                if i < len(writers) and cut[i] > 0.4 and now() - last_cut[i] > 20:
                    last_cut[i] = now()
                    store.emit(run, "cut", env=i, ep=int(ep[i]), tick=int(etick[i]))
            text, tgt, meta, prior, opened = condition(m)
            x = {"patches": patches, "gray": torch.stack([gray, prev_gray], 1), "text": text, "target": tgt, "meta": meta, "prev_pad": torch.from_numpy(send).to(dev), "prior": prior}
            h = h * (1 - torch.from_numpy(d.astype(np.float32)).to(dev)).unsqueeze(1)
            with torch.no_grad(), cast():
                a, lp, _, v, succ, _, _, h2 = actor({k: u.unsqueeze(0) for k, u in x.items()}, h)
            if learn:
                for k, u in (x | {"act": a[0], "logp": lp[0], "open": opened, "val": v[0], "h0": h}).items():
                    slots[k][row].copy_(u, non_blocking=True)
                vals = v[0].float().cpu().numpy()
                for i in range(n):
                    if goal[i] is not None and live[i] and tick - mark[i] >= CHUNK:
                        local(i, skills[goal[i]], tick - 1, float(vals[i]))
            h = h2
            psucc = torch.sigmoid(succ[0]).cpu().numpy()
            for i, w in enumerate(writers):
                if live[i]:
                    w.add(frames[i], send[i], goal[i], 0.0, time.perf_counter_ns(), float(lat[i]) if lat is not None else 0.0, m[i], motion[i], cut[i], dark[i], psucc[i])
            older, queued = queued, a[0].cpu().numpy()
            prev_ft, prev_cls, prev_gray = ft, cls, gray
            has = np.array([g is not None for g in goal])
            since += has
            etick += 1
            tick += 1
            st["ticks"] += n
            win["goal_ticks"], win["ticks"], win["press"] = win["goal_ticks"] + int(has.sum()), win["ticks"] + n, win["press"] + send[:, 1:].sum(0)
            while learn and not realtime and len(pending) + len(fresh_l) > 96 and worker.is_alive():
                time.sleep(0.005)
            if tick % steps:
                continue
            for w in writers:
                w.flush()
            mind.ledger.save()
            if win["episodes"] >= 2 * n:
                rate = {k: round(v / win["episodes"], 4) for k, v in win["reached"].items()}
                event = {"episodes": win["episodes"], "depth": round(win["depth"] / win["episodes"], 4), "goal_frac": round(win["goal_ticks"] / win["ticks"], 4), "reached": rate, "skills": win["skills"], "began": win["began"]}
                store.emit(run, "window", **event)
                log(event | {"ticks": st["ticks"], "tps": round(win["ticks"] / (time.perf_counter() - t_win), 1), "updates": st["updates"], "press": dict(zip(buttons, (win["press"] / win["ticks"]).round(4).tolist()))})
                win, t_win = blank(), time.perf_counter()
            if (tick // steps) % round_every == 0 and tops:
                store.emit(run, "round", update=st["updates"], skills={k: {**mind.ledger.row(k), "top": sorted(v, key=lambda c: -c[4])[:3]} for k, v in tops.items()})
                tops.clear()
            changed = targets.refresh()
            if mind.refresh() or changed:
                fresh_skills = dict(mind.skills)
                for i in range(n):
                    if goal[i] is not None and (changed or skills[goal[i]] is not fresh_skills.get(goal[i])):
                        finish(i, "switch", False)
                    if parked[i] and (changed or parked[i][3] is not fresh_skills.get(parked[i][0])):
                        drop(i)
                skills, broken = fresh_skills, set()
                for name, message in mind.errors.items():
                    say("skill_error", name, name=name, message=message)
            if changed:
                reset_hist()
                ep_start[:] = tick
            st["seconds"] = time.perf_counter() - t00
    finally:
        halt.set()
        if learn:
            worker.join()
            save()
        for w in writers:
            w.flush()
        mind.ledger.save()
    return {"ticks": st["ticks"], "lat_ms": lats}
