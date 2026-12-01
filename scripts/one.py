import argparse
import collections
import copy
import fcntl
import json
import os
import queue
import signal
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch import adapter
from couch.agent.one import (
    BRAIN, CRITIC, DEPTH, EFF, EVENTS, EYES, GRID, HORIZONS, K, NAMED, NB, NMEM, OFF_SIM, PLACES, POLICY, STICK, STILL, STILL_PICTURE, WORLD,
    Cache, HintGuide, Kept, L2InitAdamW, Net, Places, Prefs, Progress, Reader, Tape, TwoHot,
    agc_clip_, follow, forecast_loss, heat, kl_pp, load_net, mem_tick, own_logits, pick_windows, pref_loss, probs, publish,
    read_window, reads, repaid, rl_loss, sample, stack_windows, step, tempered, unroll, weights_hash,
)

GROUPS = (EYES + BRAIN, POLICY, CRITIC + WORLD, DEPTH)


def jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def _pad_moment(old_t, target_shape):
    if old_t.shape == target_shape:
        return old_t
    if old_t.ndim == len(target_shape) == 4 and old_t.shape[0] == target_shape[0] and old_t.shape[2:] == target_shape[2:] and target_shape[1] > old_t.shape[1]:
        pad = torch.zeros(old_t.shape[0], target_shape[1] - old_t.shape[1], *old_t.shape[2:], dtype=old_t.dtype, device=old_t.device)
        return torch.cat([old_t, pad], 1)
    if old_t.ndim == len(target_shape) and old_t.shape[1:] == target_shape[1:] and target_shape[0] > old_t.shape[0]:
        pad = torch.zeros(target_shape[0] - old_t.shape[0], *old_t.shape[1:], dtype=old_t.dtype, device=old_t.device)
        return torch.cat([old_t, pad], 0)
    return None


def carry_opt(saved, opt, net=None, old_keys=None):
    cur, groups = opt.state_dict(), saved["param_groups"]
    n_cur, n_old = len(cur["param_groups"]), len(groups)
    if net is None or old_keys is None:
        if n_old < n_cur or any(len(g["params"]) != len(c["params"]) for g, c in zip(groups[:n_cur], cur["param_groups"], strict=True)):
            raise ValueError(f"saved optimizer groups {[len(g['params']) for g in groups]} do not match {[len(c['params']) for c in cur['param_groups']]}")
        if n_old == n_cur:
            opt.load_state_dict(saved)
            return n_cur
        state = {i_new: saved["state"][i_old] for g, c in zip(groups[:n_cur], cur["param_groups"], strict=True)
                 for i_old, i_new in zip(g["params"], c["params"], strict=True) if i_old in saved["state"]}
        opt.load_state_dict({"state": state, "param_groups": [dict(c) | {k: v for k, v in g.items() if k != "params"} for g, c in zip(groups[:n_cur], cur["param_groups"], strict=True)]})
        return n_cur
    named = list(net.named_parameters())
    by_group = [[(name, p) for name, p in named if name.startswith(pre)] for pre in GROUPS]
    n_match = min(n_old, n_cur)
    state = {}
    for g_old, g_cur, g_named in zip(groups[:n_match], cur["param_groups"][:n_match], by_group[:n_match], strict=True):
        existing = [(i_new, p) for i_new, (name, p) in zip(g_cur["params"], g_named, strict=True) if name in old_keys]
        if len(existing) != len(g_old["params"]):
            continue
        for i_old, (i_new, p) in zip(g_old["params"], existing, strict=True):
            if i_old not in saved["state"]:
                continue
            st_old = saved["state"][i_old]
            mapped, ok = {}, True
            for k, v in st_old.items():
                if torch.is_tensor(v) and v.ndim > 0:
                    mv = _pad_moment(v, p.shape)
                    if mv is None:
                        ok = False
                        break
                    mapped[k] = mv
                else:
                    mapped[k] = v
            if ok:
                state[i_new] = mapped
    new_groups = [dict(c) | ({k: v for k, v in groups[i].items() if k not in ("params", "lr", "weight_decay", "l2_wd")} if i < n_old else {})
                  for i, c in enumerate(cur["param_groups"])]
    opt.load_state_dict({"state": state, "param_groups": new_groups})
    return len(state)


def make_init_params(net, saved=None):
    seed = net.cfg.get("init_seed")
    if seed is not None:
        ref = Net(
            net.cfg["size"], net.cfg["ctx"], net.cfg.get("button_floor", 0.01),
            stick_n=net.stick_n, n_buttons=net.nb, n_sc=net.n_sc,
            with_where=net.cfg.get("with_where", True),
            qk_norm=net.cfg.get("qk_norm", True),
            legacy_norm=net.cfg.get("legacy_norm", False),
            logit_cap=net.cfg.get("logit_cap", 12.0),
            init_seed=seed,
        )
        ref_sd = dict(ref.named_parameters())
        return {p: (ref_sd[k].detach().to(device=p.device, dtype=p.dtype).clone() if k in ref_sd and ref_sd[k].shape == p.shape else p.detach().clone())
                for k, p in net.named_parameters() if p.ndim >= 2}
    saved_init = (saved or {}).get("init_params") or {}
    return {p: (saved_init[k].detach().to(device=p.device, dtype=p.dtype).clone() if k in saved_init and tuple(saved_init[k].shape) == tuple(p.shape) else p.detach().clone())
            for k, p in net.named_parameters() if p.ndim >= 2}


def start_net(a, dev, stick_n=STICK, n_buttons=NB):
    if a.ckpt:
        return load_net(a.ckpt, dev)
    return Net(a.size, stick_n=stick_n, n_buttons=n_buttons, init_seed=a.seed).to(dev).eval(), {}, []


def prices_of(a):
    return dict(objective=a.objective_pay, progress=a.progress_pay, hurt=a.hurt_cost, death=a.death_cost, place=a.place_pay, pref=a.pref_pay)


class RecordingWriter:
    def __init__(self):
        self.pool, self.pending = ThreadPoolExecutor(1), collections.deque()

    def submit(self, work, *args):
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()
        self.pending.append(self.pool.submit(work, *args))

    def close(self):
        self.pool.shutdown()
        for job in self.pending:
            job.result()


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)


class Archive:
    def __init__(self, run, stride=10, size=96):
        self.dir, self.size, self.stride, self.every = Path(run) / "archive", size, stride, max(1, 600 // stride)
        self.buf, self.t0 = [], 0
        self.writer = RecordingWriter()
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, frames, act, first):
        import cv2
        if not self.buf:
            self.t0 = t
        self.buf.append(([cv2.resize(f, (self.size, self.size * 3 // 4), interpolation=cv2.INTER_AREA) for f in frames], act, first))
        if len(self.buf) >= self.every:
            self.flush()

    def flush(self):
        if self.buf:
            buf, t0, self.buf = self.buf, self.t0, []
            self.writer.submit(self._write, buf, t0)

    def counter(self, tick, frames, before, after):
        from PIL import Image
        for body in np.flatnonzero((after >= 0) & (after != before)):
            self.writer.submit(Image.fromarray(frames[body].copy()).save, self.dir / f"counter_b{body}_t{tick}_{before[body]}_to_{after[body]}.png")

    def _write(self, buf, t0):
        import cv2
        jp = [cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1] for row in buf for f in row[0]]
        save_arrays(self.dir / f"a{t0:08d}.npz", jpg=np.concatenate(jp), off=np.cumsum([0] + [len(j) for j in jp]),
                    act=np.stack([r[1] for r in buf]), first=np.stack([r[2] for r in buf]), n=len(buf[0][0]), stride=self.stride)

    def close(self):
        self.flush()
        self.writer.close()


def check_actor(a):
    if (a.frozen or a.rt) and a.reader_from:
        raise SystemExit("The external scene reader is for training only")
    if a.rt and a.follow:
        raise SystemExit("A real-time exam needs one fixed checkpoint")
    pool = Path(a.pool) if a.pool else None
    if a.hints and (a.frozen or a.rt or pool is None):
        raise SystemExit("--hints is for learning actors only (H7)")
    if a.bold > 1 and (a.frozen or a.rt or (pool is None and not a.reader_from)):
        raise SystemExit("--bold is for learning actors only")
    if a.frozen and pool is not None:
        raise SystemExit("a frozen exam cannot subscribe to policy updates; use --record-tape to keep its play")
    if a.follow and (not a.frozen or pool is not None or a.reader_from):
        raise SystemExit("--follow is for a frozen probe outside the pool")


def play(a):
    check_actor(a)
    path = Path(tempfile.gettempdir()) / f"one-actors-{os.getuid()}.lock"
    mode = fcntl.LOCK_EX if a.rt else fcntl.LOCK_SH
    with path.open("a") as lease:
        try:
            fcntl.flock(lease, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Waiting for the active real-time exam or gameplay fleet to finish.", flush=True)
            fcntl.flock(lease, mode)
        return _play(a)


def _play(a):
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_device(dev)
    game = adapter.game(a.game)
    stick_n, nb, still_cell = int(getattr(game, "STICK", STICK)), len(game.BUTTONS), int(getattr(game, "STILL", STILL))
    run, n, half = Path(a.run), a.envs, dev.type == "cuda"
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    net, s0, held_fresh = start_net(a, "cpu", stick_n=stick_n, n_buttons=nb)
    if net.stick_n != stick_n or net.nb != nb:
        raise SystemExit(f"network controller ({net.stick_n}, {net.nb}) does not match game {a.game} ({stick_n}, {nb})")
    pol_up = int(s0.get("updates", s0.get("rl_updates", 0)))
    weights = weights_hash({k: v for k, v in net.state_dict().items() if k not in held_fresh})[:12]
    rungs = len(s0["ladder"][1]) if not a.frozen and s0.get("ladder") else PLACES
    seen_init = None if a.frozen else s0.get("seen")
    del s0
    net.to(dev)
    pool = Path(a.pool) if a.pool else None
    action_mask = getattr(game, "ACTION_MASK", None)
    sims = run / "sims"
    saves = game.Saves(sims, n, a.lineage)
    starts = saves.start()
    json.dump(vars(a) | {"weights": weights, "start_updates": pol_up, "starting_saves": starts}, open(run / "config.json", "w"), indent=1)
    env = game.fleet(n, sims, a.seed, rt=bool(a.rt), gpus=tuple(int(g) for g in a.gpus.split(",")), shards=a.shards, restart_every=round(a.restart_every * 600))
    senses = game.Senses(n, dev)
    tape_root = pool if pool is not None else run / "tapes" if a.record_tape else None
    tape = Tape(tape_root / f"{run.name}-{os.urandom(4).hex()}", n, a.tape_cap, create=True, stick_n=stick_n, n_buttons=nb,
                meta={"game": a.game, "buttons": list(game.BUTTONS), "senses": senses.identity, "fixed_weights": pool is None, "bold": float(a.bold)}) if tape_root is not None else None
    earned = Kept(run / "earned", stick_n=stick_n, n_buttons=nb, n_sc=net.n_sc) if tape is not None else None
    pending_awards, award_writer = set(), RecordingWriter() if earned is not None else None
    judge, archive = game.Judge(run), Archive(run, a.archive, a.archive_size) if a.archive else None
    cache, mem = Cache(net, n, dev, torch.bfloat16 if half else torch.float32), torch.zeros(n, NMEM, device=dev)
    lid, start, since, blind = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    prev_tok, away, ladder = None, np.zeros(n, np.int64), Progress(n)
    hot = heat(seen_init, a.bold) if a.bold > 1 and seen_init is not None else None
    reader = Reader(Path(a.pool or a.reader_from) / "places", dev) if a.lookup and (a.pool or a.reader_from) else None
    if reader is not None:
        reader.scan()
    hints = HintGuide(pool / "hints", dev, goal=reader.goal[0] if reader is not None and reader.goal else None, stick_n=stick_n, n_buttons=nb) if a.hints and pool is not None else None
    if hints is not None:
        hints.scan()
    hint_mask = (np.arange(n) % 2 == 0) if a.hint_half else np.ones(n, bool)
    th = TwoHot().to(dev) if a.plan > 0 else None
    readable = torch.zeros(PLACES, dtype=torch.bool, device=dev)
    readable[1:rungs + 1] = not (a.pool or a.reader_from)
    life, total = np.zeros((n, len(EVENTS))), np.zeros((n, len(EVENTS)))
    prev_pad = np.tile(np.array([still_cell] + [0] * nb, np.uint8), (n, 1))
    press_edges, stick_changes, pad_changes = np.zeros((n, nb), np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    hist = np.zeros((n, EFF, nb), np.float32)
    acc, delays = collections.Counter(), collections.Counter()
    stop = lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60) or (run / "STOP").exists()

    def think_trunk(tok, pad, sc, first):
        with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=half):
            h, m, was = mem_tick(net, step(net, cache, tok, pad, sc, first), mem, first)
        with torch.no_grad():
            hf = h.float()
            if reader is not None:
                soft, off, sim, paused, belief = reader.read(tok, return_paused=True, distribution=True)
                return hf, m, was, torch.stack([soft, off, sim]).cpu().numpy(), paused.cpu().numpy(), belief
            if getattr(net, "where", None) is None:
                z = np.zeros(n, np.float32)
                return hf, m, was, np.stack([z, np.ones_like(z), z]), np.zeros(n, bool), None
            odds = net.where(tok).float().masked_fill(~(readable | (torch.arange(PLACES, device=dev) == 0)), -float("inf")).softmax(-1)
            way = odds * readable
            soft = (way @ torch.arange(PLACES, device=dev, dtype=torch.float32)) / way.sum(-1).clamp(min=1e-9)
            return hf, m, was, torch.stack([soft, odds[:, 0], torch.ones_like(soft)]).cpu().numpy(), np.zeros(n, bool), odds

    def pay(row, i, channel, amount):
        acc[EVENTS[channel]] += amount
        total[i, channel] += amount
        if row >= start[i]:
            life[i, channel] += amount
        if tape is not None and tape.pay(row, i, channel, amount) and channel == EVENTS.index("objective") and amount > 0:
            pending_awards.add((int(i), int(row)))

    def save_award(body, at):
        jsonl(run / "events.jsonl", {"kind": "objective_clip", "body": body, "at": at, "saved": earned.offer(tape, body, at, a.burn + 4 * a.T)})

    def end(i, why, cut_tick=None):
        at = t if cut_tick is None else int(cut_tick)
        if at > start[i]:
            jsonl(run / "lives.jsonl", {"body": int(i), "life": int(lid[i]), "start": int(start[i]), "end": at, "why": why, "top": int(ladder.top[i])} | {k: round(float(life[i, j]), 3) for j, k in enumerate(EVENTS)})
        lid[i], start[i], life[i] = lid[i] + 1, t, 0

    t, t_wall = 0, time.time()
    t_log = t_load = t_save = t_wall
    pol_mt, goal_seen, home_ref = 0, None, 4.0
    frames = env.initial_frames()
    try:
        while not stop(t, time.time() - t_wall):
            first = env.dones()
            first_np = np.asarray(first, bool)
            for i in np.flatnonzero(first if t > 0 else np.zeros(n, bool)):
                end(i, "restart")
            seen = senses.look(t, frames, first, start)
            tok, lit, sc = seen["tok"], seen["lit"], seen["sc"]
            if tape is not None:
                tape.open(t)
            hist = np.concatenate([hist[:, 1:], (prev_pad[:, 1:1 + nb] > 0).astype(np.float32)[:, None, :]], 1)
            blind = np.where(seen["unreadable"], blind + 1, 0)
            stuck = (a.stuck > 0) & (blind >= a.stuck) & ~first_np
            blind[stuck] = 0
            died = np.zeros(n, bool)
            for row, i in seen["deaths"]:
                if row < start[i]:
                    continue
                died[i] = True
                acc["deaths"] += 1
                if tape is not None and tape.end(row, t, i) and row < t:
                    acc["death_charge"] += tape.charge(row, start[i], i)
                end(i, "death", row)
            for row, i, channel, amount in seen["events"]:
                pay(row, i, channel, amount)
            for row, i, level in seen["levels"]:
                jsonl(run / "events.jsonl", {"kind": "objective", "tick": int(t), "body": i, "at": row, "held": level, "life": int(lid[i])})
            if archive is not None:
                archive.counter(t, frames, *senses.objective)
            pad_t = torch.as_tensor(prev_pad, device=dev)
            sc_t = torch.as_tensor(sc, device=dev)
            first_t = torch.as_tensor(first, device=dev, dtype=torch.bool)
            h_now, mem, m_in, read, paused_np, belief = think_trunk(tok, pad_t, sc_t, first_t)
            with torch.no_grad():
                lg = net.act(h_now, torch.as_tensor(hist.reshape(n, -1), device=dev),
                             torch.as_tensor(np.minimum(since, 255), device=dev), pad_t[:, 0], cache.last_prop, sc_t).float()
            moved = np.ones(n, bool) if prev_tok is None else ((tok.float() - prev_tok.float()).abs().mean((1, 2, 3)) >= STILL_PICTURE).cpu().numpy()
            prev_tok = tok
            off_known = lit & ~paused_np & (read[1] >= 0.5) & (read[2] >= OFF_SIM) if reader is not None else None
            went = ladder.step(read[0], lit & (read[1] < 0.5) & moved & ~paused_np, first, died, off_known=off_known, home=home_ref if reader is not None else None)
            away = np.where(first_np, 0, np.where(lit & (read[1] < 0.5) & ~paused_np, np.maximum(away - 10, 0), away + 1))
            lost = (a.lost > 0) & (away >= a.lost) & ~first_np & ~stuck
            stuck, away[lost] = stuck | lost, 0
            if a.plan > 0:
                plan_m = lit & ~paused_np & ~first_np
                if plan_m.any():
                    ids = torch.as_tensor(np.flatnonzero(plan_m), device=dev)
                    with torch.autocast(dev.type, torch.bfloat16, enabled=half):
                        planned, _ = net.plan(h_now[ids], lg[ids], th, sc=sc_t[ids], plan_scale=a.plan)
                    lg = lg.clone()
                    lg[ids, :net.na] = planned[:, :net.na].to(lg.dtype)
                    acc["wm_plan"] += int(plan_m.sum())
            if hot is not None:
                lg = tempered(lg, torch.as_tensor(hot[ladder.at], device=dev, dtype=lg.dtype), mask=action_mask, stick_n=net.stick_n, stick_scale=0.5)
            if hints is not None:
                h_bias, h_hit = hints.guide(tok, hint_mask & lit & ~paused_np, belief)
                lg = lg + h_bias.to(lg.dtype)
                acc["hint_hits"] += int(h_hit.sum())
            acc["went"] += float(went.sum())
            acc["paused"] += int(paused_np.sum())
            pa, sw = sample(lg, gen, net.floor, net.stick_n)
            fresh, pa = sw.cpu().numpy(), pa.cpu().numpy()
            hp = np.where(fresh[:, None], pa, prev_pad).astype(np.uint8)
            mu_play = probs(lg, net.floor, net.stick_n).cpu().numpy()
            held, since = np.minimum(since, 255).astype(np.uint8), np.where(fresh, 1, since + 1)
            if stuck.any():
                env.restart(stuck)
                for i in np.flatnonzero(stuck):
                    jsonl(run / "events.jsonl", {"kind": "reset", "body": int(i), "tick": int(t), "why": "off the way" if lost[i] else "lives unreadable"})
            shown = frames.copy() if archive is not None and t % archive.stride == 0 else None
            env.send(hp)
            for row, i, channel, amount in senses.late(t):
                pay(row, i, channel, amount)
            sent = env.submitted_sequences() if a.rt and (tape is not None or archive is not None) else None
            frames = env.recv()
            applied = env.executed_actions().astype(np.uint8) if a.rt else hp
            received = ~env.dones() & ~stuck
            if a.rt:
                received &= env.live() & ~env.late_actions()
                lat = env.latency_ms()
                delays.update(np.rint(lat[np.isfinite(lat)] * 10).astype(np.int64))
            if sent is not None:
                received &= (sent >= 0) & (env.applied_sequences() == sent) & (applied == hp).all(1)
            if tape is not None:
                tape.fill(t, tok.cpu().numpy(), applied, mu_play.astype(np.float16), m_in.half().cpu().numpy(), sc, first_np, lit, fresh & received,
                          lid.astype(np.int32), held, received, senses.settled(t, tape.oldest, start), went, ladder.at.astype(np.int8), ladder.top.astype(np.int8))
                for body, at in tuple(pending_awards):
                    if at < tape.ready()[body]:
                        award_writer.submit(save_award, body, at)
                        pending_awards.discard((body, at))
            if shown is not None:
                archive.add(t, shown, applied, first)
            judge.add(t, env.telem())
            press_edges += (applied[:, 1:] > prev_pad[:, 1:]) & ~first_np[:, None]
            stick_changes += (applied[:, 0] != prev_pad[:, 0]) & ~first_np
            pad_changes += (applied != prev_pad).any(1) & ~first_np
            prev_pad = applied
            acc["ticks"] += n
            acc["fresh"] += int(fresh.sum())
            t += 1
            now = time.time()
            source = pool if pool is not None else Path(a.reader_from) if a.reader_from else Path(a.follow).parent if a.follow else None
            if source is not None and now - t_load >= a.pub_every:
                t_load = now
                if reader is not None and reader.scan():
                    ladder.reset()
                    jsonl(run / "events.jsonl", {"kind": "ladder", "tick": int(t), "goal": reader.goal[0] if reader.goal else None, "places": len(reader.goal[1]) if reader.goal else 0})
                if hints is not None:
                    hints.scan(goal=reader.goal[0] if reader is not None and reader.goal else None)
                f = source / "policy.pt"
                if f.exists() and f.stat().st_mtime_ns != pol_mt:
                    try:
                        modified = f.stat().st_mtime_ns
                        got = torch.load(f, map_location=dev, weights_only=False)
                        if a.frozen:
                            got = {"net": got["net"], "updates": got["updates"]}
                        if pool is not None or a.follow:
                            net.load_state_dict(got["net"], strict=False)
                            pol_up = got["updates"]
                        else:
                            net.load_state_dict({k: v for k, v in got["net"].items() if k.startswith("where.")}, strict=False)
                        pol_mt = modified
                        if got.get("readable") and not a.follow:
                            readable[:] = False
                            readable[[k for k in got["readable"] if 0 < k < PLACES]] = True
                        if got.get("home") is not None:
                            home_ref = float(got["home"])
                        if got.get("seen") is not None and a.bold > 1:
                            hot = heat(got["seen"], a.bold)
                        if got.get("ladder") is not None and got["ladder"] != goal_seen:
                            if goal_seen is not None:
                                ladder.reset()
                                jsonl(run / "events.jsonl", {"kind": "ladder", "tick": int(t), "goal": got["ladder"][0], "places": len(got["ladder"][1])})
                            goal_seen = got["ladder"]
                    except Exception as error:
                        print(json.dumps({"policy_load_failed": repr(error)}), flush=True)
            if a.lineage and now - t_save >= 900:
                t_save = now
                print(json.dumps({"t": t, "lineage_objectives": saves.merge()}), flush=True)
            if now - t_log >= a.log_every:
                row = {"tick": t, "minutes": round((now - t_wall) / 60, 2), "body_hours": round(t * n / 36000, 3), "steps_per_s": round(acc["ticks"] / (now - t_log), 1), "updates": pol_up,
                       "deaths": acc["deaths"], "decisions": acc["fresh"], "went": acc["went"], "paused": acc["paused"], "hint_hits": acc["hint_hits"], "wm_plan": acc["wm_plan"],
                       "furthest": np.bincount(ladder.top, minlength=1).tolist()} | {k: round(acc[k], 2) for k in EVENTS}
                if a.rt and delays:
                    ms = np.array(sorted(delays), np.int64)
                    cum = np.cumsum([delays[k] for k in ms])
                    row["frame_to_pad_ms"] = {q: float(ms[np.searchsorted(cum, p * cum[-1])] / 10) for q, p in (("p50", .5), ("p95", .95))}
                jsonl(run / "log.jsonl", row)
                print(json.dumps(row), flush=True)
                acc, t_log = collections.Counter(), now
    finally:
        judge.flush()
        if award_writer is not None:
            award_writer.close()
        if archive is not None:
            archive.close()
        if a.lineage:
            try:
                print(json.dumps({"lineage_objectives": saves.merge()}), flush=True)
            except Exception as error:
                print(json.dumps({"save_failed": repr(error)}), flush=True)
        out = {"ticks": t, "body_hours": round(t * n / 36000, 4), "wall_seconds": round(time.time() - t_wall, 2), "events": {k: total[:, j].tolist() for j, k in enumerate(EVENTS)},
               "weights": weights, "senses": senses.identity, "checkpoint": str(Path(a.ckpt).resolve()) if a.ckpt else None, "frozen": bool(a.frozen), "starting_saves": starts,
               "controller": {"buttons": list(game.BUTTONS), "press_edges": press_edges.tolist(), "stick_changes": stick_changes.tolist(), "pad_changes": pad_changes.tolist()}}
        if tape is not None:
            out["tape"] = tape.path
            tape.meta["closed"] = True
            tape.write_meta()
        if a.rt:
            out["latency_samples"], out["rt"] = sum(delays.values()), env.deadline_stats()
        if delays:
            ms = np.array(sorted(delays), np.int64)
            cum = np.cumsum([delays[k] for k in ms])
            out["frame_to_pad_ms"] = {q: float(ms[np.searchsorted(cum, p * cum[-1])] / 10) for q, p in (("p50", .5), ("p95", .95), ("p99", .99))}
        env.close()
        json.dump(out, open(run / "meta.json", "w"), indent=1)


class Loader:
    def __init__(self, tapes, kept, front, rng, B, T, P, workers=16, replay=(), share=0.0, seen=None, rare=0.0, choices=16):
        self.tapes, self.kept, self.front, self.rng, self.size, self.stop = tapes, kept, front, rng, (B, T, P), False
        self.replay, self.share, self.seen, self.rare, self.choices = list(replay), share, seen, rare, choices
        self.pool, self.q = ThreadPoolExecutor(workers), queue.Queue(2)
        threading.Thread(target=self.run, daemon=True).start()

    def batch(self):
        B, T, P = self.size
        live = [tp for tp in list(self.tapes.values()) if tp is not None]
        fronts = self.front.ready()
        k, f = min(len(self.kept), B // 8), min(len(fronts), max(1, B // 4)) if fronts else 0
        r = min(int(round(B * self.share)), max(0, B - k - f - 1)) if self.replay else 0
        picks = self.pick(live, B - k - f - r) if live else None
        old = self.pick(self.replay, r) if r > 0 else []
        if picks is None or old is None:
            return None
        odds = None
        if f and self.rare > 0 and self.seen is not None and self.seen.sum() > 0:
            pls = np.clip([self.front.place(x) for x in fronts], 0, len(self.seen) - 1)
            cnts = np.bincount(pls, minlength=len(self.seen)).astype(np.float64)
            w = ((self.seen / self.seen.sum() + 0.002) ** -self.rare)[pls] / np.maximum(cnts[pls], 1.0)
            odds = w / w.sum()
        wins = list(self.pool.map(lambda p: read_window(*p, T, P), picks)) + [self.kept.window(self.rng, T, P) for _ in range(k)] + [self.front.window(self.rng, T, P, fronts, odds) for _ in range(f)]
        olds = list(self.pool.map(lambda p: read_window(*p, T, P), old))
        return stack_windows([w | {"rp": np.bool_(False), "clip": np.bool_(i >= len(picks))} for i, w in enumerate(wins)] +
                             [w | {"rp": np.bool_(True), "clip": np.bool_(False)} for w in olds])

    def pick(self, tapes, n):
        B, T, P = self.size
        if self.rare <= 0 or self.seen is None or self.seen.sum() <= 0:
            return pick_windows(tapes, self.rng, n, T, P)
        cand = pick_windows(tapes, self.rng, n * self.choices, T, P)
        if cand is None:
            return None
        share = (self.seen / self.seen.sum() + 0.002) ** -self.rare
        w = np.array([share[np.clip(np.asarray(tp.read("rung", np.arange(s, s + T) % tp.c, b), np.int64), 0, len(share) - 1)].mean() for tp, b, s in cand])
        return [cand[i] for i in self.rng.choice(len(cand), size=n, replace=False, p=w / w.sum())]

    def run(self):
        while not self.stop:
            try:
                batch = self.batch()
            except Exception as error:
                if self.stop:
                    return
                print(json.dumps({"loader_batch_failed": repr(error)[:300]}), file=sys.stderr, flush=True)
                time.sleep(1)
                continue
            if batch is None:
                time.sleep(0.5)
            while batch is not None and not self.stop:
                try:
                    self.q.put(batch, timeout=0.5)
                    batch = None
                except queue.Full:
                    pass

    def get(self):
        try:
            return self.q.get(timeout=2.0)
        except queue.Empty:
            return None

    def close(self):
        self.stop = True
        self.pool.shutdown(wait=False)


def learn(a):
    dev = torch.device(a.device)
    half = dev.type == "cuda"
    if half:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_device(dev)
    torch.manual_seed(a.seed)
    run, pool = Path(a.run), Path(a.pool)
    run.mkdir(parents=True, exist_ok=True)
    pool.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    game = adapter.game(a.game)
    stick_n, nb = int(getattr(game, "STICK", STICK)), len(game.BUTTONS)
    net, s0, fresh = start_net(a, dev, stick_n=stick_n, n_buttons=nb)
    prices = prices_of(a)
    net.train()
    named = dict(net.named_parameters())
    groups = [[p for name, p in named.items() if name.startswith(pre)] for pre in GROUPS]
    if sum(map(len, groups)) != len(named):
        raise SystemExit(f"weights belong to no learning group: {[k for k in named if not any(k.startswith(pre) for pre in GROUPS)]}")
    mu_scale = 384.0 / net.d
    rates = (a.lr * mu_scale, a.pi_lr * mu_scale, a.v_lr * mu_scale, a.pi_lr * mu_scale)
    init_params = make_init_params(net, saved=s0)
    opt = L2InitAdamW([{"params": g, "lr": lr, "l2_wd": a.wd} for g, lr in zip(groups, rates, strict=True)], eps=1e-6, weight_decay=a.wd, init_params=init_params)
    resumed = 0
    if "opt" in s0 and not a.fresh_opt:
        try:
            resumed = carry_opt(s0["opt"], opt, net=net if fresh else None, old_keys=set(s0["net"]) if fresh else None)
        except ValueError as why:
            if not fresh:
                raise SystemExit(f"{why}: use --fresh-opt 1 to start optimizer cold") from why
    th, rng = TwoHot().to(dev), np.random.default_rng([a.seed, 29])
    P, T, B = a.burn, a.T, a.bs
    loaded = (load_net(a.ref, dev)[0] if a.ref else copy.deepcopy(net)).eval()
    loaded.mem.flatten_parameters()
    ema = copy.deepcopy(net).eval()
    ema.mem.flatten_parameters()
    kept = Kept(pool / "kept", stick_n=net.stick_n, n_buttons=net.nb, n_sc=net.n_sc)
    places = Places(pool / "places")
    front = Kept(pool / "front", sure=True, stick_n=net.stick_n, n_buttons=net.nb, n_sc=net.n_sc)
    prefs = Prefs(pool / "prefs")
    reader = Reader(pool / "places", dev) if a.lookup else None
    stepped = np.asarray(np.zeros(256) if s0.get("stepped") is None else s0["stepped"], np.int64).copy()
    fronts = np.zeros(256, np.int64)
    seen = np.asarray(np.zeros(PLACES) if s0.get("seen") is None else s0["seen"], np.float64).copy()
    if len(seen) < PLACES:
        seen = np.pad(seen, (0, PLACES - len(seen)))
    tapes, cursors = {}, ({} if a.clear_cursors else {k: np.asarray(v) for k, v in (s0.get("cursors") or {}).items()})
    replay = [Tape(p) for p in a.replay]
    for tp in replay:
        if not tp.native or tp.tok.shape[2:] != (*GRID, K) or tp.pad.shape[2:] != (1 + net.nb,) or tp.c < P + T + 130:
            raise SystemExit(f"{tp.path}: not a compatible tape")
    rows, budget, updates, base = int(s0.get("rows") or 0), float(s0.get("budget") or 0.0), 0, int(s0.get("updates", s0.get("rl_updates", 0)) or 0)
    home = s0.get("home")
    json.dump(vars(a) | {"prices": prices, "resumed_optimizer": resumed, "newly_initialised": fresh, "weights": weights_hash({k: v for k, v in net.state_dict().items() if k not in fresh})[:12]}, open(run / "config.json", "w"), indent=1)

    def scan():
        nonlocal rows, budget, home
        before = places.goal
        places.scan()
        prefs.scan(goal=places.goal[0] if places.goal else None)
        if reader is not None:
            reader.scan()
        if before is not None and places.goal is not None and places.goal != before:
            aim = json.load(open(pool / "places" / "goal.json"))
            again = follow(net, stepped, before, places.goal, aim, seen)
            was = aim.get("was") if again else None
            home = None if home is None or was is None else home + (was.index(int(round(home))) - int(round(home)) if int(round(home)) in was[1:] else 0)
            fronts[:] = 0
            jsonl(run / "learn.jsonl", {"goal_changed": places.goal[0], "places": list(places.goal[1]), "renumbered": again})
        for m in sorted(pool.glob("*/meta.json")):
            name = m.parent.name
            if name not in tapes:
                try:
                    tp = Tape(m.parent)
                    if tp.tok.shape[2:] != (*GRID, K) or tp.pad.shape[2:] != (1 + net.nb,) or tp.c < P + T + 130:
                        raise ValueError(f"{m.parent}: incompatible tape")
                    tapes[name] = tp
                    cursors.setdefault(tp.key, np.full(tp.n, tp.oldest, np.int64))
                except (ValueError, OSError, KeyError) as error:
                    tapes[name] = None
                    jsonl(run / "learn.jsonl", {"skipped_tape": name, "why": str(error)})
            tp = tapes[name]
            if tp is None:
                continue
            if not tp.meta.get("closed"):
                with m.open() as stream:
                    tp.meta["closed"] = json.load(stream)["meta"].get("closed", False)
            hi, lo = tp.ready(), np.maximum(cursors[tp.key], tp.oldest)
            new = int(np.maximum(0, hi - lo).sum())
            rows, budget = rows + new, budget + a.ratio * new
            for b in np.flatnonzero(hi > lo):
                r = np.arange(lo[b], hi[b])
                for at in r[np.asarray(tp.read("ev", r % tp.c, b))[:, 0] > 0]:
                    if kept.offer(tp, int(b), int(at), P + 4 * T):
                        jsonl(run / "learn.jsonl", {"kept_objective": name, "body": int(b), "at": int(at)})
                both = np.asarray(tp.read("rung", np.r_[r[0] - 1, r] % tp.c, b), np.int64)
                if r[0] <= tp.oldest:
                    both[0] = both[1]
                rung = both[1:]
                np.add.at(seen, np.clip(rung, 0, PLACES - 1), 1.0)
                for at in r[np.diff(both) > 0]:
                    k = int(rung[at - r[0]])
                    stepped[k] += 1
                    if a.front and time.time() - t0 >= a.front_wait * 60 and fronts[k] < a.front_cap and stepped[k] * a.front <= stepped.max() and front.offer(tp, int(b), int(at), P + 4 * T):
                        fronts[k] += 1
                        jsonl(run / "learn.jsonl", {"kept_front": name, "body": int(b), "at": int(at), "place": k, "file": f"{tp.key}-{int(b)}-{int(at)}.npz"})
            cursors[tp.key] = np.maximum(hi, cursors[tp.key])

    def state():
        out_st = {"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": base + updates, "opt": opt.state_dict(), "prices": prices, "rows": rows,
                  "budget": budget, "cursors": cursors, "learner_wall_seconds": s0.get("learner_wall_seconds", 0.0) + time.time() - t0, "stepped": stepped, "seen": seen, "ladder": places.goal, "home": home}
        if net.cfg.get("init_seed") is None:
            out_st["init_params"] = {k: opt.init_params[p].detach().cpu() for k, p in named.items() if p in opt.init_params}
        return out_st

    def pub():
        publish({"net": {k: v.detach().cpu() for k, v in net.state_dict().items()}, "updates": base + updates, "cfg": net.cfg, "ladder": places.goal,
                 "readable": [int(k) for k in np.flatnonzero(places.files >= NAMED)], "seen": seen.tolist(), "home": home}, pool / "policy.pt")

    t0 = t_pub = t_log = t_keep = time.time()
    if s0.get("ladder") is not None:
        places.goal = (s0["ladder"][0], tuple(s0["ladder"][1]))
    pub()
    scan()
    t_scan = time.time()
    loader = Loader(tapes, kept, front, rng, B, T, P, replay=replay, share=a.replay_share, seen=seen, rare=a.rare)
    acc, acc_n, cnt = collections.Counter(), collections.Counter(), 0
    try:
        while not (run / "STOP").exists() and not (a.minutes and time.time() - t0 >= a.minutes * 60) and not (a.updates and updates >= a.updates):
            if time.time() - t_scan >= 20:
                scan()
                t_scan = time.time()
            live = [tp for tp in tapes.values() if tp is not None]
            bt = loader.get() if budget >= B * T else None
            if bt is not None:
                bt = {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in bt.items()}
                with torch.autocast(dev.type, enabled=False):
                    soft_r, off_r, sim_r, paused = reads(net, bt, torch.as_tensor(places.files >= NAMED), reader, return_paused=True, return_sim=True)
                with torch.autocast(dev.type, torch.bfloat16, enabled=half):
                    ref_lg = own_logits(loaded, bt, P)
                    ref_odds = probs(ref_lg, loaded.floor, loaded.stick_n)
                    ema_lg = own_logits(ema, bt, P)
                    with torch.no_grad():
                        m = bt["mu"][:, P:P + T].float()
                        tick = torch.isfinite(m).all(-1) & (m[..., :net.stick_n].sum(-1) > 0) & bt["fresh"][:, P:P + T]
                        kl_w = (kl_pp(m.nan_to_num(0.5), ref_odds.float(), net.stick_n) * tick).sum(1) / tick.sum(1).clamp(min=1)
                        far = (kl_w > torch.where(bt["rp"], a.far_kl, max(a.far_kl, 8.0))) & ~bt["clip"]
                        bt["pg"], bt["rp"] = bt["pg"] & ~far, bt["rp"] | far
                    h, views, prop = unroll(net, bt, P, views=True, return_prop=True)
                    bt["went"], born = repaid(bt, soft_r, off_r, home, paused=paused, sim=sim_r if reader is not None else None)
                    home = float(np.mean(born)) if born and home is None else home if not born else home + 0.02 * len(born) * (float(np.mean(born)) - home)
                    eff_prices = dict(prices)
                    if eff_prices.get("pref", 0.0) > 0 and (len(prefs) < 16 or prefs.val_acc < 0.70):
                        eff_prices["pref"] = 0.0
                    l_rl, st_rl, q_out = rl_loss(net, th, bt, h, P, eff_prices, a.lam, paused=paused, prop=prop, ema_lg=ema_lg,
                                                 ref_lg=ref_lg if a.ckpt else None, kl_ema=a.kl_ema, kl_ref=a.kl_ref if a.ckpt else 0.0, return_q=True)
                    l_f, st = forecast_loss(net, h, bt, P, views=views, paused=paused, prop=prop, r_streams=q_out["r_streams"])
                    pb = prefs.batch(rng, 6)
                    if pb is not None:
                        l_pf, st_pf = pref_loss(net, {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in pb.items()})
                        if updates % 20 == 0:
                            st_pf.update(prefs.validate(net, dev))
                    else:
                        l_pf, st_pf = 0.0, {}
                loss = l_f + l_rl + l_pf
                for group, lr in zip(opt.param_groups, rates, strict=True):
                    group["lr"] = lr * min(1.0, (updates + 1) / 200)
                opt.zero_grad(set_to_none=True)
                if not torch.isfinite(loss):
                    acc["skipped"] += 1
                    acc_n["skipped"] += 1
                else:
                    loss.backward()
                    norms = [agc_clip_(g, clip_factor=0.1, eps=0.1, max_group_norm=10.0) for g in groups]
                    opt.step()
                    with torch.no_grad():
                        for pe, pn in zip(ema.parameters(), net.parameters(), strict=True):
                            pe.lerp_(pn, a.ema_tau)
                    updates, cnt, budget = updates + 1, cnt + 1, budget - B * T
                    for k, v in (st | st_rl | st_pf | {"g_body": norms[0], "g_pi": norms[1], "g_v": norms[2], "g_d": norms[3], "far_windows": float(far.sum())}).items():
                        acc[k] += v
                        acc_n[k] += 1
            elif live and all(tp.meta.get("closed") for tp in live) and budget < B * T:
                break
            else:
                time.sleep(0.2)
            now = time.time()
            if now - t_pub >= a.pub_every:
                pub()
                t_pub = now
            if now - t_keep >= a.keep_min * 60:
                publish(state(), run / f"net_u{base + updates}.pt")
                t_keep = now
            if now - t_log >= a.log_every:
                row = {"minutes": round((now - t0) / 60, 2), "updates": base + updates, "updates_per_s": round(cnt / max(now - t_log, 1e-6), 2),
                       "tapes": len(live), "rows": rows, "budget": round(budget), "kept": len(kept), "front": len(front), "places": len(places)} | {k: round(v / max(acc_n[k], 1), 5) for k, v in acc.items()}
                jsonl(run / "learn.jsonl", row)
                print(json.dumps(row), flush=True)
                acc, acc_n, cnt, t_log = collections.Counter(), collections.Counter(), 0, now
    finally:
        loader.close()
    pub()
    publish(state(), run / "net.pt")


def args(argv=None):
    ap = argparse.ArgumentParser(description="One: general video-game learner")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--size", default="S", choices=("S", "M", "L"))
    ap.add_argument("--game", default="sm64")
    ap.add_argument("--learn", type=int, default=0)
    ap.add_argument("--pool", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--pub-every", type=float, default=30.0)
    g = ap.add_argument_group("actor")
    g.add_argument("--envs", type=int, default=32)
    g.add_argument("--gpus", default="0")
    g.add_argument("--shards", type=int, default=8)
    g.add_argument("--body-hours", "--hours", dest="hours", type=float, default=0.0)
    g.add_argument("--frozen", type=int, default=0)
    g.add_argument("--follow", default="")
    g.add_argument("--rt", type=int, default=0)
    g.add_argument("--record-tape", action="store_true")
    g.add_argument("--reader-from", default="")
    g.add_argument("--bold", type=float, default=1.0)
    g.add_argument("--hints", type=int, default=0)
    g.add_argument("--hint-half", type=int, default=0)
    g.add_argument("--lookup", type=int, default=1)
    g.add_argument("--stuck", type=int, default=0)
    g.add_argument("--lost", type=int, default=0)
    g.add_argument("--restart-every", type=float, default=0.0)
    g.add_argument("--lineage", default="")
    g.add_argument("--tape-cap", type=int, default=13500)
    g.add_argument("--plan", type=float, default=0.0)
    g.add_argument("--archive", type=int, default=10)
    g.add_argument("--archive-size", type=int, default=96)
    g = ap.add_argument_group("learner")
    g.add_argument("--ema-tau", type=float, default=0.005)
    g.add_argument("--objective-pay", type=float, default=50.0)
    g.add_argument("--progress-pay", type=float, default=0.0)
    g.add_argument("--death-cost", type=float, default=0.5)
    g.add_argument("--hurt-cost", type=float, default=0.1)
    g.add_argument("--place-pay", type=float, default=0.5)
    g.add_argument("--pref-pay", type=float, default=0.5)
    g.add_argument("--front", type=float, default=20.0)
    g.add_argument("--replay", nargs="*", default=[])
    g.add_argument("--replay-share", type=float, default=0.25)
    g.add_argument("--rare", type=float, default=0.5)
    g.add_argument("--front-wait", type=float, default=15.0)
    g.add_argument("--front-cap", type=int, default=20)
    g.add_argument("--T", type=int, default=192)
    g.add_argument("--burn", type=int, default=448)
    g.add_argument("--bs", type=int, default=12)
    g.add_argument("--ratio", type=float, default=8.0)
    g.add_argument("--updates", type=int, default=0)
    g.add_argument("--lr", type=float, default=1e-5)
    g.add_argument("--pi-lr", type=float, default=1e-4)
    g.add_argument("--v-lr", type=float, default=None)
    g.add_argument("--wd", type=float, default=1e-2)
    g.add_argument("--fresh-opt", type=int, default=0)
    g.add_argument("--clear-cursors", type=int, default=0)
    g.add_argument("--lam", type=float, default=0.95)
    g.add_argument("--kl-ema", type=float, default=0.2)
    g.add_argument("--kl-ref", type=float, default=0.4)
    g.add_argument("--far-kl", type=float, default=1.0)
    g.add_argument("--ref", default="")
    g.add_argument("--keep-min", type=float, default=30.0)
    a = ap.parse_args(argv)
    if a.v_lr is None:
        a.v_lr = a.lr
    return a


if __name__ == "__main__":
    a = args()
    learn(a) if a.learn else play(a)
