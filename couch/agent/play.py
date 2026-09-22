import json
import copy
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from couch.agent import store
from couch.agent.s1 import GEO, META, S1, Motor, Critic, prior_logits
from couch.agent.signals import Eyes, Sig, Targets, scene
from couch.agent.skills import GRACE, WINDOW, Mem, Mind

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
    capture=False,
    probe_rate=None,
    ring=768,
    round_every=20,
    device="cuda",
    review_counts=None,
):
    run = Path(run)
    probe_rate = (0.02 if learn else 0.0) if probe_rate is None else float(probe_rate)
    if not 0 <= probe_rate <= 1:
        raise ValueError("probe_rate must lie between zero and one")
    previous_meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    model_seed = previous_meta.get("model_seed", seed) if model_seed is None else model_seed
    torch.manual_seed(model_seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run, dev, rng = Path(run), torch.device(device), np.random.default_rng(seed)
    run.mkdir(parents=True, exist_ok=True)
    n, factors, buttons, H = env.n, list(env.factors), tuple(env.buttons), ring
    run_meta = {"buttons": list(buttons), "factors": factors, "realtime": realtime, "model_seed": model_seed,
                "seed": seed, "envs": n, "recorded_envs": min(record, n), "replay_session": time.time_ns(), "probe_rate": probe_rate}
    nfac, nf = len(factors), sum(factors)
    ckpt = run / "ckpt.pt"
    k = torch.load(ckpt, map_location=dev, weights_only=False) if (resume or not learn) and ckpt.exists() else None
    motor = k is None and learn or k is not None and k.get("architecture") == "motor"
    eyes, words, mind = Eyes(dev, env.frame_hw, batch_size=n), None if motor else Words(dev), Mind(run / "mind")
    targets = Targets(mind.targets_dir, dev)
    P = (env.frame_hw[0] // 16) * (env.frame_hw[1] // 16)
    actor = (Motor(factors) if motor else S1(factors, P, direct=direct)).to(dev).eval()
    critic = Critic(factors).to(dev).eval() if motor else None
    reviews = k.get("critic", {}).get("counts", {}) if k else {}
    if critic is not None and k and "critic" in k:
        critic.load_state_dict(k["critic"]["model"])
    st, ckpt = {"updates": 0, "ticks": 0, "seconds": 0.0, "dropped": 0}, run / "ckpt.pt"
    if resume and not ckpt.exists():
        raise SystemExit(f"{ckpt} does not exist")
    if (resume or not learn) and ckpt.exists():
        actor.load_state_dict(k["s1"])
        if not motor:
            actor.direct = k.get("direct", False)
        st |= k["st"]
    elif learn and ckpt.exists():
        raise SystemExit(f"{ckpt} exists: pass --resume or choose a new run directory")
    if not learn:
        st.update(ticks=0, seconds=0.0, dropped=0)

    def feature_id(state):
        digest = hashlib.sha256(("motor" if motor else str(actor.direct)).encode())
        for name, value in state.items():
            if (motor and name == "projection") or (not motor and not name.startswith(("actor.", "value.", "success."))):
                digest.update(name.encode())
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    body_id = feature_id(actor.state_dict())
    if (learn or capture) and previous_meta.get("feature_sha256", body_id) != body_id:
        raise RuntimeError("Stored replay uses a different frozen representation")
    meta_path = run / "meta.json"
    meta_path.write_text(json.dumps(previous_meta | run_meta | {"feature_sha256": body_id,
                               "architecture": "motor" if motor else "legacy"}))
    if learn and not resume:
        initial = {"s1": actor.state_dict(), "st": st.copy(), "factors": factors,
                   **({"architecture": "motor"} if motor else {"direct": actor.direct})}
        torch.save(initial, run / "initial.pt")
        torch.save(initial, ckpt)
    loaded_mtime = ckpt.stat().st_mtime_ns if ckpt.exists() else 0
    experience = store.Experience(run) if motor and (learn or capture) else None
    learner = None
    if learn and not motor:
        raise RuntimeError("The legacy learner is retired; its checkpoints remain available for frozen evaluation")

    def log(row):
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    hist, descs, goal_specs = {}, {}, {}

    def reset_hist():
        if experience:
            experience.flush()
        hist.update(names=list(targets.names), hi=targets.hi, match=np.full((H, n, len(targets.names), 4), np.nan, np.float32), pad=np.zeros((H, n, nfac), np.int8))
        hist.update({k: np.zeros((H, n), np.float32) for k in ("motion", "cut", "dark")})
        descs.clear()
        descs.update({name: targets.desc([name])[0].cpu().numpy() for name in targets.names})
        if motor:
            query = np.array([list(descs[name]) + targets._data[name]["box"] + [targets._data[name]["fixed"]]
                              for name in targets.names], np.float32).reshape(-1, 773)
            hist["query"] = torch.from_numpy(query).to(dev)
            hist["visual"] = torch.zeros((5, n, 1280), device=dev, dtype=torch.float16)
            if experience:
                experience.metadata = {"query": query, "names": np.array(targets.names, dtype="U48"),
                                       "hi": np.array([targets.hi[name] for name in targets.names], np.float32),
                                       "goal_specs": np.array(json.dumps(goal_specs))}

    def sig(i, lo, hi):
        rows = np.arange(max(lo, int(ep_start[i]), tick - H + 1), hi) % H
        return Sig(hist["names"], hist["match"][rows, i], hist["motion"][rows, i], hist["cut"][rows, i], hist["dark"][rows, i], hist["pad"][rows, i], buttons, hist["hi"])

    mind.refresh()
    targets.refresh()
    reset_hist()
    skills, broken, said = dict(mind.skills), set(), {}
    goal_specs.update({skill.key: {"text": skill.text, "targets": skill.targets} for skill in skills.values()})
    if experience:
        experience.metadata["goal_specs"] = np.array(json.dumps(goal_specs))
    if words:
        for skill in skills.values():
            words(skill.text)
    writers = [store.Writer(run, i, lambda: targets.names) for i in range(min(record, n))]
    effects = [] if not learn else None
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
    zero = lambda *shape, dtype=torch.float32: torch.zeros((1, n, *shape), dtype=dtype, device=dev)
    inputs = {"patches": zero(P, 768, dtype=torch.float16), "gray": zero(2, 60, 80, dtype=torch.uint8),
              "text": zero(768), "target": zero(2, 768 + GEO), "meta": zero(META),
              "prev_pad": zero(nfac, dtype=torch.long), "prior": zero(nf), "open": zero(nf)}
    policy = None if motor else actor.capture(inputs, h) if realtime else lambda x, h: actor(x, h, compute_drift=False)
    torch.manual_seed(seed)
    queued = older = np.zeros((n, nfac), np.int64)
    queued[:, 0] = older[:, 0] = 12
    value_context = np.zeros((n, 3), np.float32)
    pads = np.indices(factors).reshape(nfac, -1).T
    pad_tensor = torch.from_numpy(pads[None]).to(dev)
    prev_ft = prev_cls = prev_gray = None
    cast = lambda: torch.autocast("cuda", torch.bfloat16)
    tick = completed = 0
    assessment_offset = 0
    pending_goals = []
    probe_plan, probe_left, probe_id, queued_probe = np.zeros((n, 5, nfac), np.int64), np.zeros(n, int), np.zeros(n, np.int64), np.zeros(n, np.int64)
    if learn:
        child_env = os.environ.copy()
        child_env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="2")
        learner = subprocess.Popen([sys.executable, "-u", "scripts/learn.py", "--run", str(run),
                                   "--source", str(run), "--resume", "--follow", "--minutes", str(minutes + 2),
                                   "--updates", "100000000", "--seed", str(seed)], env=child_env,
                                  stdout=(run / "learner.log").open("w"), stderr=subprocess.STDOUT,
                                  creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        (run / "learner.pid").write_text(str(learner.pid))

    now = lambda: st["ticks"] // n

    def say(kind, key, every=600, **event):
        if now() - said.get((kind, key), -every) >= every:
            said[(kind, key)] = now()
            store.emit(run, kind, **event)

    def effect(i, k, outcome, active_ticks, paused=False):
        if effects is not None:
            effects.append({"env": i, "ep": int(ep[i]), "name": k.name, "version": k.version, "outcome": outcome,
                            "active_ticks": int(active_ticks), "timeout": k.timeout, "while_parked": paused,
                            "certified": outcome == "success" and k.name not in mind.suspect and not paused})

    def settle(i, k, outcome, active_ticks, spans, paused=False):
        effect(i, k, outcome, active_ticks, paused)
        if outcome in TERMINAL:
            mems[i].finish(k.name, outcome)
        if outcome in TERMINAL and k.name not in mind.suspect and not paused:
            mind.ledger.record(k.name, k.version, outcome, int(active_ticks), float(np.clip(psucc[i], 0, 1)))
            row = win["skills"].setdefault(k.name, [0, 0])
            row[0], row[1] = row[0] + 1, row[1] + (outcome == "success")
            if outcome == "success":
                won[i].add(k.name)
        else:
            mind.ledger.censor(k.name, k.version)
        total = float(outcome == "success")
        if i < len(writers):
            t0, t1 = int(etick[i] - (tick - spans[0][0])), int(etick[i]) + (outcome != "episode")
            observed = [[max(0, int(lo + etick[i] - tick)), int(hi + etick[i] - tick)] for lo, hi in spans]
            if not paused:
                observed[-1][1] = t1
            pending_goals.append(dict(env=i, ep=int(ep[i]), t0=max(t0, 0), t1=t1, goal=k.name, outcome=outcome,
                                      while_parked=paused, p_success=float(psucc[i]), session=run_meta["replay_session"],
                                      attempt=int(spans[0][0] * n + i + 1), semantic=k.key, version=k.version,
                                      text=k.text, targets=k.targets, spans=observed))
            if not paused:
                tops.setdefault(k.name, []).append([i, int(ep[i]), max(t0, 0), t1, total + (outcome == "success")])

    def finish(i, outcome):
        settle(i, skills[goal[i]], outcome, since[i], segs[i] + [(int(seg0[i]), tick)])
        goal[i], segs[i] = None, []

    def drop(i):
        if parked[i]:
            effect(i, parked[i][3], "censored", parked[i][1])
        if parked[i] and skills.get(parked[i][0]) is parked[i][3]:
            mind.ledger.censor(parked[i][0], parked[i][3].version)
        parked[i] = None

    def decide(i):
        mems[i].now = int(etick[i])
        if parked[i]:
            name, age, spans, k = parked[i]
            if age >= GRACE and skills.get(name) is k:
                try:
                    observed = sig(i, tick - WINDOW + 1, tick + 1)
                    outcome = "success" if k.success(observed) is True else "failure" if k.failure(observed) is True else None
                except Exception as error:
                    say("skill_error", name, name=name, message=repr(error))
                    outcome = "error"
                if outcome:
                    settle(i, k, outcome, age, spans, paused=True)
                    parked[i] = None
        if goal[i] is not None and since[i] >= GRACE:
            k, own = skills[goal[i]], sig(i, tick - WINDOW + 1, tick + 1)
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
                parked[i] = (goal[i], int(since[i]), segs[i] + [(int(seg0[i]), tick)], skills[goal[i]])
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

    def control(visual, m):
        value_context[:, 0], value_context[:, 2] = np.log1p(since) / 6, np.log1p(still) / 6
        value_context[:, 1] = [since[i] / max(skills[name].timeout, 1) if name else 0 for i, name in enumerate(goal)]
        hist["visual"][tick % 5] = visual
        for i in np.flatnonzero(d | (tick - ep_start < 4)):
            hist["visual"][:, i] = visual[i]
        rows = np.maximum(tick + np.arange(-4, 1)[:, None], ep_start[None])
        past_pad = torch.from_numpy(hist["pad"][rows % H, np.arange(n)]).to(dev).transpose(0, 1)
        match = torch.from_numpy(hist["match"][rows[[0, 2, 4]] % H, np.arange(n)]).to(dev).transpose(0, 1)
        sight = hist["visual"][(tick + np.array([-4, -2, 0])) % 5].transpose(0, 1)
        with torch.inference_mode(), cast():
            features = actor.features(sight, match, hist["query"], past_pad)
        names = sorted(skills)
        action = np.empty((n, nfac), np.int64)
        for i, name in enumerate(goal):
            selected = None if name is None else skills[names[(names.index(name) + 1) % len(names)]] if shuffle else skills[name]
            refs = selected.targets[:2] if selected else []
            geo = [m[i, targets.names.index(ref)] if ref in targets.names else None for ref in refs]
            rel = np.full((1, 2), np.nan, np.float32)
            if geo and geo[0] is not None and np.isfinite(geo[0][:3]).all() and geo[0][2] >= targets.hi[refs[0]]:
                anchor = geo[1][:2] if len(geo) > 1 and geo[1] is not None and np.isfinite(geo[1][:3]).all() and geo[1][2] >= targets.hi[refs[1]] else ANCHOR
                rel[0] = geo[0][:2] - anchor
            logits = prior_logits(factors, buttons, rel, [selected.prior if selected else "none"],
                                  [tuple(selected.buttons) if selected else ()],
                                  np.array([prior_scale / np.sqrt(1 + (review_counts if review_counts is not None else reviews).get(selected.key, 0) / 8) if selected else 0], np.float32), send[i:i + 1, 0])[0]
            weights = logits[pads + np.cumsum([0] + factors[:-1])].sum(1) + np.log(0.1 / 0.9) * pads[:, 1:].sum(1)
            if selected and reviews.get(selected.key, 0):
                indices = [targets.names.index(ref) for ref in refs if ref in targets.names]
                feature = features[i, indices].mean(0) if indices else features[i].mean(0) if len(targets.names) else features.new_zeros(actor.hidden)
                feature = torch.cat([feature, torch.as_tensor(value_context[i], device=dev)])
                feature[-2] = since[i] / max(selected.timeout, 1)
                with torch.inference_mode(), cast():
                    values = critic(feature[None], pad_tensor, selected.key)[0].float().clamp(0, 1).cpu().numpy()
                weights += values / 0.02
            weights = np.exp(weights - weights.max())
            action[i] = pads[rng.choice(len(pads), p=weights / weights.sum())]
        queued_probe[:] = 0
        if probe_rate:
            probe_left[d | ~live] = 0
            begin = live & (probe_left == 0) & (rng.random(n) < probe_rate)
            indices = np.flatnonzero(begin)
            probe_plan[indices] = pads[rng.integers(len(pads), size=len(indices)), None]
            probe_left[indices], probe_id[indices] = 5, tick * n + indices + 1
            indices = np.flatnonzero(probe_left > 0)
            action[indices] = probe_plan[indices, 5 - probe_left[indices]]
            queued_probe[indices] = probe_id[indices]
            probe_left[indices] -= 1
        return action

    t00 = t_win = time.perf_counter()
    lats = []
    stop = lambda: (run / "STOP").exists() or time.perf_counter() - t00 > minutes * 60 or (episode_limit and completed >= episode_limit)
    try:
        while not stop():
            send = np.where(lag[:, None] > 0, older, queued)
            frames = env.step(send)
            frame_ns = env.frame_times_ns() if realtime else np.full(n, tick * 100_000_000, np.int64)
            if realtime:
                send = env.executed_actions()
            executed_probe = np.where((send == queued).all(1), queued_probe, 0)
            d, live = env.dones(), env.live()
            completed += int(d.sum())
            if watch:
                watch(env.telem(), d)
            lat = env.latency_ms() if realtime else None
            if lat is not None and tick == 0:
                lats.extend(np.asarray(lat, np.float32).tolist())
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
            if motor:
                visual = actor.observe(patches, cls, env.frame_hw)
                older, queued = queued, control(visual, m)
                psucc[:] = 0
            else:
                text, tgt, meta, prior, opened = condition(m)
                x = {"patches": patches, "gray": torch.stack([gray, prev_gray], 1), "text": text, "target": tgt, "meta": meta, "prev_pad": torch.from_numpy(send).to(dev), "prior": prior, "open": opened}
                h = h * (1 - torch.from_numpy(d.astype(np.float32)).to(dev)).unsqueeze(1)
                with torch.no_grad(), cast():
                    a, _, mu, v, succ, _, h2 = policy({k: u.unsqueeze(0) for k, u in x.items()}, h)
                h = h2
                older, queued = queued, a[0].cpu().numpy()
                psucc = torch.sigmoid(succ[0]).cpu().numpy()
            if realtime:
                env.submit(queued)
                lats.extend(np.asarray(env.latency_ms(), np.float32).tolist())
            if experience and motor:
                experience.add({"visual": visual.cpu().numpy(), "match": m.copy(), "pad": send.astype(np.int8),
                                "valid": live & ~d, "session": np.full(n, run_meta["replay_session"], np.int64),
                                "env": np.arange(n, dtype=np.int16), "ep": ep.copy(), "tick": etick.copy(), "ns": frame_ns,
                                "probe": executed_probe.copy(), "context": value_context.copy(),
                                "goal": np.array([skills[name].key if name else "" for name in goal], dtype="U32"),
                                "attempt": np.array([(segs[i][0][0] if segs[i] else seg0[i]) * n + i + 1 if name else 0 for i, name in enumerate(goal)], np.int64)})
            for i, w in enumerate(writers):
                if live[i]:
                    w.add(frames[i], send[i], goal[i], 0.0, time.perf_counter_ns(), float(lat[i]) if lat is not None else 0.0, m[i], motion[i], cut[i], dark[i], psucc[i])
            for i in {event["env"] for event in pending_goals}:
                writers[i].flush()
            for event in pending_goals:
                store.emit(run, "goal", **event)
            pending_goals.clear()
            prev_ft, prev_cls, prev_gray = ft, cls, gray
            has = np.array([g is not None for g in goal])
            since += has
            etick += 1
            tick += 1
            st["ticks"] += n
            win["goal_ticks"], win["ticks"], win["press"] = win["goal_ticks"] + int(has.sum()), win["ticks"] + n, win["press"] + send[:, 1:].sum(0)
            if tick % steps:
                continue
            if learner and learner.poll() is not None:
                raise RuntimeError(f"Motor learner exited with code {learner.returncode}; see {run / 'learner.log'}")
            for w in writers:
                w.flush()
            mind.ledger.save()
            assessments = run / "mind" / "assessments.jsonl"
            if assessments.exists():
                with assessments.open("rb") as stream:
                    stream.seek(assessment_offset)
                    content = stream.read()
                end = content.rfind(b"\n") + 1
                assessment_offset += end
                for line in content[:end].splitlines():
                    row = json.loads(line)
                    i = row.get("env", -1)
                    if row.get("session") == run_meta["replay_session"] and 0 <= i < n and row.get("ep") == ep[i] and row.get("semantic") == getattr(skills.get(row.get("goal")), "key", None):
                        mems[i].review(row["goal"], row["t1"] - 1, row["outcome"], row["endpoint_tick"])
            if learn and ckpt.exists() and ckpt.stat().st_mtime_ns != loaded_mtime:
                k = torch.load(ckpt, map_location=dev, weights_only=False)
                if feature_id(k["s1"]) != body_id:
                    raise RuntimeError("Learner changed the replay feature projection")
                actor.load_state_dict(k["s1"])
                if critic is not None and "critic" in k:
                    critic.load_state_dict(k["critic"]["model"])
                    reviews = k["critic"]["counts"]
                st["updates"] = k["st"]["updates"]
                loaded_mtime = ckpt.stat().st_mtime_ns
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
                goal_specs.update({skill.key: {"text": skill.text, "targets": skill.targets} for skill in skills.values()})
                if experience:
                    experience.metadata["goal_specs"] = np.array(json.dumps(goal_specs))
                for name, message in mind.errors.items():
                    say("skill_error", name, name=name, message=message)
            if changed:
                reset_hist()
                ep_start[:] = tick
            st["seconds"] = time.perf_counter() - t00
    finally:
        if effects is not None:
            for i in range(n):
                if goal[i] is not None:
                    effect(i, skills[goal[i]], "censored", since[i])
                if parked[i]:
                    effect(i, parked[i][3], "censored", parked[i][1])
        if experience:
            experience.flush()
        if learner:
            (run / "STOP").touch()
            try:
                learner.wait(timeout=20)
            except subprocess.TimeoutExpired:
                learner.terminate()
                learner.wait(timeout=10)
            if ckpt.exists():
                state = torch.load(ckpt, map_location="cpu", weights_only=False)
                state["st"].update(ticks=st["ticks"], seconds=time.perf_counter() - t00, dropped=st["dropped"])
                torch.save(state, run / "ckpt.tmp")
                for retry in range(20):
                    try:
                        os.replace(run / "ckpt.tmp", ckpt)
                        break
                    except PermissionError:
                        if retry == 19:
                            raise
                        time.sleep(0.05)
        for w in writers:
            w.flush()
        mind.ledger.save()
    return {"ticks": st["ticks"], "lat_ms": lats, "effects": effects}
