import json
import copy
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
BURN = 32
ANCHOR = np.array([0.5, 0.8], np.float32)
TERMINAL = {"success": 1.0, "failure": 0.0, "timeout": 0.0}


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
        self.x |= {"meta": z(META), "prev_pad": z(nfac, dtype=torch.long), "prior": z(nf), "open": z(nf)}
        self.y = {"act": z(nfac, dtype=torch.long), "mu": z(nf), "val": z(), "h0": z(hidden), "ret": z(), "known": z(), "label": z(), "policy": z()}

    def take(self, i, a, L, begin):
        start = max(begin, a - BURN)
        pos = torch.arange(start, a + L) % self.size
        return {k: v[pos, i] for k, v in (self.x | self.y).items()} | {"weight": (torch.arange(start, a + L) >= a).float()}


def batch(chunks, dev):
    out = {k: torch.zeros((CHUNK + BURN, len(chunks), *v.shape[1:]), dtype=v.dtype, device=dev) for k, v in chunks[0].items()}
    for j, c in enumerate(chunks):
        L = len(c["act"])
        for k, v in c.items():
            out[k][:L, j] = v.to(dev, non_blocking=True)
    return out, out.pop("weight")


def objective(model, data, w, fresh, outputs, inspect=False):
    _, r, probs, v, succ, drift, _ = outputs
    mean = lambda x, m: (x * m).sum() / m.sum().clamp_min(1)
    attribution = r.new_zeros(5)
    if model.direct:
        lp = sum(p.clamp_min(1e-8).log().gather(-1, data["act"][..., j, None]).squeeze(-1)
                 for j, p in enumerate(probs.split(model.factors, -1)))
        old_lp = sum(p.clamp_min(1e-8).log().gather(-1, data["act"][..., j, None]).squeeze(-1)
                     for j, p in enumerate(data["mu"].split(model.factors, -1)))
        ratio = (lp - old_lp).clamp(-20, 20).exp()
        weight = data["ret"] - data["val"]
        mask = fresh * data["known"] * data["policy"]
        pg = -mean(torch.minimum(ratio * weight, ratio.clamp(0.8, 1.2) * weight), mask)
        kl = 0.1 * mean(drift, mask)
        actor = pg + kl
        if inspect and mask.any():
            gp, gk = [torch.autograd.grad(term, model.actor[-1].weight, retain_graph=True)[0] for term in (pg, kl)]
            attribution = torch.stack([gp.norm(), gk.norm(), (gp * gk).sum(), F.cosine_similarity(gp.flatten(), gk.flatten(), dim=0, eps=1e-12), mask.sum()])
    else:
        weight = ((data["ret"] - v.detach() - 0.05) / 0.25).clamp(0, 4) * data["known"] * data["label"] * data["policy"]
        contrast = ((model.onehot(data["act"]) - data["mu"]) * r).sum(-1)
        actor = -mean(weight * contrast, w)
    known = data["known"] * fresh
    v_loss = mean(F.huber_loss(v, data["ret"], reduction="none"), fresh)
    s_loss = mean(F.binary_cross_entropy_with_logits(succ, data["label"], reduction="none"), known)
    stats = torch.stack([actor, mean(weight, mask if model.direct else w), mean((r.abs() > 0.33).float().mean(-1), w), v_loss, s_loss, mean(drift, w), mean(v - data["ret"], known), fresh.sum(), (w - fresh).sum(), mean((data["val"] - data["ret"]).square(), known), mean(data["ret"], known), mean(data["ret"].square(), known), (fresh * data["known"] * data["policy"]).sum(), known.sum()])
    return actor + 0.5 * v_loss + 0.1 * s_loss, torch.cat([stats, attribution])


def play(
    env,
    run,
    minutes,
    learn=True,
    resume=False,
    realtime=False,
    steps=128,
    record=4,
    delay=False,
    prior_scale=5.0,
    shuffle=False,
    watch=None,
    seed=0,
    model_seed=None,
    direct=True,
    episode_limit=0,
    lr=1e-4,
    gamma=0.999,
    max_norm=0.5,
    ring=768,
    replay_ticks=30000,
    reuse=8,
    round_every=20,
    save_every=200,
    device="cuda",
):
    run = Path(run)
    previous_meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    model_seed = previous_meta.get("model_seed", seed) if model_seed is None else model_seed
    torch.manual_seed(model_seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run, dev, rng, rng_l = Path(run), torch.device(device), np.random.default_rng(seed), np.random.default_rng(seed + 1)
    run.mkdir(parents=True, exist_ok=True)
    n, factors, buttons, H = env.n, list(env.factors), tuple(env.buttons), ring
    (run / "meta.json").write_text(json.dumps({"buttons": list(buttons), "factors": factors, "realtime": realtime, "model_seed": model_seed, "seed": seed}))
    nfac, nf = len(factors), sum(factors)
    eyes, words, mind = Eyes(dev, env.frame_hw, batch_size=n), Words(dev), Mind(run / "mind")
    targets = Targets(mind.targets_dir, dev)
    P = (env.frame_hw[0] // 16) * (env.frame_hw[1] // 16)
    actor, learner = S1(factors, P, direct=direct).to(dev).eval(), S1(factors, P, direct=direct).to(dev)
    opt = torch.optim.Adam(learner.parameters(), lr=lr, eps=1e-5)
    st, ckpt = {"updates": 0, "ticks": 0, "seconds": 0.0, "dropped": 0}, run / "ckpt.pt"
    if resume and not ckpt.exists():
        raise SystemExit(f"{ckpt} does not exist")
    if (resume or not learn) and ckpt.exists():
        k = torch.load(ckpt, map_location=dev, weights_only=False)
        learner.load_state_dict(k["s1"])
        learner.direct = actor.direct = k.get("direct", False)
        opt.load_state_dict(k["opt"])
        st |= k["st"]
    elif learn and ckpt.exists():
        raise SystemExit(f"{ckpt} exists: pass --resume or choose a new run directory")
    actor.load_state_dict(learner.state_dict())
    if not learn:
        st.update(ticks=0, seconds=0.0, dropped=0)

    def save():
        torch.save({"s1": learner.state_dict(), "opt": opt.state_dict(), "st": st, "direct": learner.direct}, run / "ckpt.tmp")
        os.replace(run / "ckpt.tmp", ckpt)
        archive = run / "checkpoints" / f"{st['updates']:06d}.pt"
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists():
            os.link(ckpt, archive)

    if learn and not resume:
        torch.save({"s1": learner.state_dict(), "opt": opt.state_dict(), "st": st.copy(), "direct": learner.direct}, run / "initial.pt")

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
    for skill in skills.values():
        words(skill.text)
    writers = [store.Writer(run, i, lambda: targets.names) for i in range(min(record, n))]
    goal, since, want, want_n = [None] * n, np.zeros(n, np.int64), [None] * n, np.zeros(n, int)
    segs, seg0, parked = [[] for _ in range(n)], np.zeros(n, np.int64), [None] * n
    rates = mind.ledger if learn else copy.deepcopy(mind.ledger)
    mems, won = [Mem(rates) for _ in range(n)], [set() for _ in range(n)]
    ep, etick, psucc, ep_start = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.float32), np.zeros(n, np.int64)
    ep[: len(writers)] = [w.ep for w in writers]
    lag = rng.integers(0, 2, n) if delay and not realtime else np.zeros(n, int)
    still, last_cut, tops = np.zeros(n, int), np.zeros(n, int), {}
    blank = lambda: {"began": time.time(), "episodes": 0, "depth": 0, "goal_ticks": 0, "ticks": 0, "skills": {}, "reached": {}, "press": np.zeros(nfac - 1)}
    win = blank()
    h = torch.zeros((n, actor.hidden), device=dev)
    policy = actor.capture({k: v.to(dev) for k, v in Ring(1, n, P, nfac, nf, actor.hidden).x.items()}, h) if realtime else lambda x, h: actor(x, h, compute_drift=False)
    torch.manual_seed(seed)
    queued = older = np.zeros((n, nfac), np.int64)
    queued[:, 0] = older[:, 0] = 12
    prev_ft = prev_cls = prev_gray = None
    lock, fresh, closed, pending, halt = threading.Lock(), [None], deque(), deque(), threading.Event()
    failed = []
    cast = lambda: torch.autocast("cuda", torch.bfloat16)
    tick = completed = 0

    now = lambda: st["ticks"] // n

    def say(kind, key, every=600, **event):
        if now() - said.get((kind, key), -every) >= every:
            said[(kind, key)] = now()
            store.emit(run, kind, **event)

    def settle(i, k, outcome, spans):
        spans = [(max(a, tick - H + CHUNK), e) for a, e in spans if e >= max(a, tick - H + CHUNK)]
        if not spans or outcome == "error":
            return 0.0
        rs = [np.zeros(e - a + 1, np.float32) for a, e in spans]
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
                closed.append((i, a, e, k.name, k.version, outcome == "success", max(int(ep_start[i]), tick - H + 1)))
        return total

    def finish(i, outcome):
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
        total = settle(i, k, outcome, spans) if learn and k.name not in mind.suspect else 0.0
        if i < len(writers):
            t0, t1 = int(etick[i] - (tick - spans[0][0])), int(etick[i]) + (outcome != "episode")
            store.emit(run, "goal", env=i, ep=int(ep[i]), t0=max(t0, 0), t1=t1, goal=k.name, outcome=outcome, p_success=float(psucc[i]))
            tops.setdefault(k.name, []).append([i, int(ep[i]), max(t0, 0), t1, total + (outcome == "success")])
        goal[i], segs[i] = None, []

    def drop(i):
        if parked[i] and skills.get(parked[i][0]) is parked[i][3]:
            mind.ledger.censor(parked[i][0], parked[i][3].version)
            if learn and parked[i][0] not in mind.suspect:
                settle(i, parked[i][3], "switch", parked[i][2])
        parked[i] = None

    def decide(i):
        if i < len(writers) and parked[i]:
            name, age, spans, k = parked[i]
            cut = spans[-1][1] + 1
            if age >= GRACE and 0 < tick - cut <= GRACE and skills.get(name) is k and name not in mind.suspect:
                try:
                    fired = k.failure(sig(i, max(tick - WINDOW + 1, spans[0][0]), tick + 1)) is True
                except Exception:
                    fired = False
                if fired:
                    source_tick, cut_tick = int(etick[i] - tick + spans[0][0]), int(etick[i] - tick + cut)
                    say("program_gap", f"interrupted:{name}:{goal[i]}", env=i, ep=int(ep[i]), goal=name, interrupted_by=goal[i], version=k.version, source_tick=source_tick, cut_tick=cut_tick, verdict_tick=int(etick[i]), t0=max(0, cut_tick - WINDOW), t1=int(etick[i]) + 1, reason="Parent actions received no failure credit at interruption; its failure verifier fired shortly afterward. Inspect whether the failure was already present and align the verifier and program timing if so.")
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
                parked[i] = (goal[i], int(since[i]), segs[i] + [(int(seg0[i]), tick - 1)], skills[goal[i]])
            elif parked[i] and parked[i][0] != w:
                drop(i)
            goal[i], since[i], segs[i], seg0[i] = w, 0, [], tick
            if parked[i] and parked[i][0] == w:
                since[i], segs[i], parked[i] = parked[i][1], parked[i][2], None
            if w is not None:
                mems[i].start(w)

    def condition(m):
        text, tgt, meta = np.zeros((n, 768), np.float32), np.zeros((n, 2, 768 + GEO), np.float32), np.zeros((n, META), np.float32)
        rel, mode, named, beta = np.full((n, 2), np.nan, np.float32), ["none"] * n, [()] * n, np.zeros(n, np.float32)
        opened = np.zeros((n, nf), np.float32)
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
            meta[i] = (np.log1p(since[i]) / 6, 1.0, since[i] / max(c.timeout, 1))
            geo = [geos[name][i] for name in c.targets[:2] if name in geos]
            if len(geo) == len(c.targets[:2]) and geo and geo[0][4]:
                rel[i] = geo[0][:2] - (geo[1][:2] if len(geo) > 1 and geo[1][4] else ANCHOR)
            mode[i], named[i], beta[i] = c.prior, tuple(c.buttons), prior_scale * (1 - rates.rate(g))
            opened[i] = np.repeat([1.0] + [b in c.buttons for b in buttons], factors)
        prior = prior_logits(factors, buttons, rel, mode, named, beta, send[:, 0])
        return tuple(torch.from_numpy(v).to(dev) for v in (text, tgt, meta, prior, opened))

    def updates():
        replay, stats, t_step = [], [], time.perf_counter()
        usable = lambda a, name, version: tick - a <= H - 16 and name in skills and skills[name].version == version and name not in mind.suspect
        while not halt.is_set():
            while closed:
                i, a, e, name, version, won, begin = closed.popleft()
                pending.extend((i, c, min(CHUNK, e + 1 - c), name, version, won, begin) for c in range(a, e + 1, CHUNK) if e + 1 - c >= 4)
            while realtime and len(pending) > 96:
                pending.popleft()
                st["dropped"] += 1
            if len(pending) < 8 and not (pending and time.perf_counter() - t_step > 2):
                time.sleep(0.02)
                continue
            t_step, new = time.perf_counter(), []
            while pending and len(new) < 8:
                i, a, L, name, version, won, begin = pending.popleft()
                if not usable(a, name, version):
                    st["dropped"] += 1
                    continue
                new.append(R.take(i, a, L, max(begin, tick - H + 1)))
                if won and not learner.direct:
                    replay.append([name, version, new[-1], 0])
            replay = [r for r in replay if r[3] < reuse and r[0] in skills and skills[r[0]].version == r[1] and r[0] not in mind.suspect]
            count = {}
            for r in replay:
                count[r[0]] = count.get(r[0], 0) + 1
            while sum(len(r[2]["act"]) for r in replay) > replay_ticks:
                big = max(count, key=count.get)
                replay.remove(next(r for r in replay if r[0] == big))
                count[big] -= 1
            if not new:
                continue
            share = np.array([1 / count[r[0]] for r in replay])
            old = [replay[j] for j in rng_l.choice(len(replay), min(8, max(len(replay) // 4, 1)), replace=False, p=share / share.sum())] if replay else []
            for r in old:
                r[3] += 1
            data, w = batch(new + [r[2] for r in old], dev)
            ww = w * torch.tensor([1.0] * len(new) + [0.0] * len(old), device=dev)
            with cast():
                outputs = learner({k: data[k] for k in R.x}, data["h0"][0], data["act"])
            loss, metrics = objective(learner, data, w, ww, outputs, inspect=len(stats) == 19)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learner.parameters(), max_norm, error_if_nonfinite=True)
            opt.step()
            st["updates"] += 1
            stats.append(metrics.detach())
            with lock:
                fresh[0] = {k: v.detach().clone() for k, v in learner.state_dict().items()}
            if len(stats) == 20:
                names = ["actor", "weight", "residual_over_033", "v_loss", "s_loss", "drift", "v_bias", "fresh_ticks", "replay_ticks", "acting_v_mse", "return_mean", "return_square_mean", "known_policy_ticks", "known_ticks", "actor_grad_pg", "actor_grad_kl", "actor_grad_dot", "actor_grad_cos", "actor_grad_ticks"]
                values = torch.stack(stats)
                counts, summary = values[:, 13], values.mean(0)
                columns = [4, 6, 9, 10, 11]
                summary[columns] = (values[:, columns] * counts[:, None]).sum(0) / counts.sum().clamp_min(1)
                summary[-5:] = values[-1, -5:]
                row = {k: x if k.startswith("actor_grad_") else round(x, 4) for k, x in zip(names, summary.tolist())}
                log(row | {"update": st["updates"], "ticks": st["ticks"], "held": count, "pending": len(pending), "dropped": st["dropped"]})
                stats = []
            if st["updates"] % save_every == 0:
                save()

    def learn_loop():
        try:
            updates()
        except BaseException as error:
            failed.append(error)

    worker = threading.Thread(target=learn_loop, daemon=True)
    if learn:
        worker.start()
    t00 = t_win = time.perf_counter()
    lats = []
    stop = lambda: (run / "STOP").exists() or time.perf_counter() - t00 > minutes * 60 or (episode_limit and completed >= episode_limit)
    try:
        while not stop():
            if failed:
                raise RuntimeError("learner stopped") from failed[0]
            send = np.where(lag[:, None] > 0, older, queued)
            frames = env.step(send)
            if realtime:
                send = env.executed_actions()
                if learn and tick:
                    R.y["policy"][(tick - 1) % H] = torch.from_numpy((~env.late_actions() & (send == queued).all(1)).astype(np.float32))
            d, live = env.dones(), env.live()
            completed += int(d.sum())
            if watch:
                watch(env.telem(), d)
            lat = env.latency_ms() if realtime else None
            if lat is not None and tick == 0:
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
                    finish(i, "episode")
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
            x = {"patches": patches, "gray": torch.stack([gray, prev_gray], 1), "text": text, "target": tgt, "meta": meta, "prev_pad": torch.from_numpy(send).to(dev), "prior": prior, "open": opened}
            h = h * (1 - torch.from_numpy(d.astype(np.float32)).to(dev)).unsqueeze(1)
            with torch.no_grad(), cast():
                a, _, mu, v, succ, _, h2 = policy({k: u.unsqueeze(0) for k, u in x.items()}, h)
            if learn:
                R.y["policy"][row] = 1
                for k, u in (x | {"act": a[0], "mu": mu[0], "val": v[0], "h0": h}).items():
                    slots[k][row].copy_(u, non_blocking=True)
            h = h2
            older, queued = queued, a[0].cpu().numpy()
            if realtime:
                env.submit(queued)
                lats.extend(np.asarray(env.latency_ms(), np.float32).tolist())
            psucc = torch.sigmoid(succ[0]).cpu().numpy()
            for i, w in enumerate(writers):
                if live[i]:
                    w.add(frames[i], send[i], goal[i], 0.0, time.perf_counter_ns(), float(lat[i]) if lat is not None else 0.0, m[i], motion[i], cut[i], dark[i], psucc[i])
            prev_ft, prev_cls, prev_gray = ft, cls, gray
            has = np.array([g is not None for g in goal])
            since += has
            etick += 1
            tick += 1
            st["ticks"] += n
            win["goal_ticks"], win["ticks"], win["press"] = win["goal_ticks"] + int(has.sum()), win["ticks"] + n, win["press"] + send[:, 1:].sum(0)
            while learn and not realtime and len(pending) > 64 and worker.is_alive():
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
                timing = {"latency_ms": dict(zip(("p50", "p99"), np.nanpercentile(lats, [50, 99]).round(2).tolist())), "deadlines": env.deadline_stats()} if realtime else {}
                log(event | timing | {"ticks": st["ticks"], "tps": round(win["ticks"] / (time.perf_counter() - t_win), 1), "updates": st["updates"], "press": dict(zip(buttons, (win["press"] / win["ticks"]).round(4).tolist()))})
                win, t_win = blank(), time.perf_counter()
            if (tick // steps) % round_every == 0 and tops:
                store.emit(run, "round", update=st["updates"], skills={k: {**mind.ledger.row(k), "top": sorted(v, key=lambda c: -c[4])[:3]} for k, v in tops.items()})
                tops.clear()
            changed = targets.refresh()
            if mind.refresh() or changed:
                fresh_skills = dict(mind.skills)
                for i in range(n):
                    if goal[i] is not None and (changed or skills[goal[i]] is not fresh_skills.get(goal[i])):
                        finish(i, "switch")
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
