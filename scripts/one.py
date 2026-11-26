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
from couch.adapter.base import stick_dir
from couch.agent.one import (BRAIN, CREDIT, CRITIC, PLACES, DEPTH, EFF, EVENTS, EYES, GRID, K, NA, NAMED, NB, NMEM, NSC, OFF_SIM, POLICY, STICK, STILL, STILL_PICTURE, WORLD, Cache, HintGuide, Kept, Net, Places, Progress, Reader,
                             Tape, TwoHot, cooled, forecast_loss, heat, kl_pp, parts, follow, load_net, mem_tick, own_logits, own_policy, pick_windows, probs,
                             publish, read_window, reads, repaid, rl_loss, rl_loss_direct, sample, stack_windows, step, tempered, unroll, weights_hash, where_loss)

_STICK_XY = np.array([stick_dir(c)[:2] if c != STILL else (0.0, 0.0) for c in range(STICK)], np.float32)
_STICK_CONE = (_STICK_XY @ _STICK_XY.T) > 0.70  # ±45° cone around each non-center stick cell

GROUPS = (EYES + BRAIN, POLICY + CREDIT, CRITIC + WORLD, DEPTH)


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
    raise ValueError(f"saved optimizer tensor shape {tuple(old_t.shape)} cannot be adapted to {tuple(target_shape)}")


def carry_opt(saved, opt, net=None, old_keys=None):
    """Load an optimizer state saved with the same groups, or one saved with more groups after them (the imagination groups removed 11-25: the shared groups
    carry over in order, the rest is dropped). When `net` and `old_keys` are given, newly added zero-init parameters start fresh while every existing
    parameter carries over its Adam moments (zero-padding widened enc.0 / where tensors). Anything else is refused."""
    cur, groups = opt.state_dict(), saved["param_groups"]
    n = len(cur["param_groups"])
    if len(groups) < n:
        raise ValueError(f"saved optimizer groups {[len(g['params']) for g in groups]} do not match {[len(c['params']) for c in cur['param_groups']]}")
    if net is None or old_keys is None:
        if any(len(g["params"]) != len(c["params"]) for g, c in zip(groups[:n], cur["param_groups"], strict=True)):
            raise ValueError(f"saved optimizer groups {[len(g['params']) for g in groups]} do not match {[len(c['params']) for c in cur['param_groups']]}")
        if len(groups) == n:
            opt.load_state_dict(saved)
            return n
        state = {i_new: saved["state"][i_old] for g, c in zip(groups[:n], cur["param_groups"], strict=True) for i_old, i_new in zip(g["params"], c["params"], strict=True) if i_old in saved["state"]}
        opt.load_state_dict({"state": state, "param_groups": [dict(c) | {k: v for k, v in g.items() if k != "params"} for g, c in zip(groups[:n], cur["param_groups"], strict=True)]})
        return n
    named = list(net.named_parameters())
    by_group = [[(name, p) for name, p in named if name.startswith(pre)] for pre in GROUPS]
    state = {}
    for g_old, g_cur, g_named in zip(groups[:n], cur["param_groups"], by_group, strict=True):
        existing = [(i_new, p) for i_new, (name, p) in zip(g_cur["params"], g_named, strict=True) if name in old_keys]
        if len(existing) != len(g_old["params"]):
            raise ValueError(f"saved optimizer group length {len(g_old['params'])} does not match existing params {len(existing)}")
        for i_old, (i_new, p) in zip(g_old["params"], existing, strict=True):
            if i_old not in saved["state"]:
                continue
            st_old = saved["state"][i_old]
            state[i_new] = {k: (_pad_moment(v, p.shape) if torch.is_tensor(v) and v.ndim > 0 else v) for k, v in st_old.items()}
    opt.load_state_dict({"state": state, "param_groups": [dict(c) | {k: v for k, v in g.items() if k != "params"} for g, c in zip(groups[:n], cur["param_groups"], strict=True)]})
    return n


def start_net(a, dev):
    if a.ckpt:
        return load_net(a.ckpt, dev)
    return Net(a.size).to(dev).eval(), {}, []


def prices_of(a):
    return dict(objective=a.objective_pay, progress=a.progress_pay, hurt=a.hurt_cost, death=a.death_cost, place=a.place_pay, effort=a.effort, press=a.press_cost, still=a.still_cost, stuck=a.stuck_cost)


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
        np.savez(self.dir / f"a{t0:08d}.npz", jpg=np.concatenate(jp), off=np.cumsum([0] + [len(j) for j in jp]), act=np.stack([r[1] for r in buf]),
                 first=np.stack([r[2] for r in buf]), n=len(buf[0][0]), stride=self.stride)

    def close(self):
        self.flush()
        self.writer.close()


def play(a):
    pool = Path(a.pool) if a.pool else None
    if a.hints and (a.frozen or a.rt or pool is None):
        raise SystemExit("--hints is for learning actors only (H7: frozen exams and controls play without teacher hints)")
    if a.anti_stuck and (a.frozen or a.rt or pool is None):
        raise SystemExit("--anti-stuck is for learning actors only (H7: frozen exams and controls play their policy as it is)")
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
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    game = adapter.game(a.game)
    run, n, dev = Path(a.run), a.envs, torch.device(a.device)
    half = dev.type == "cuda"
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    net, s0, held_fresh = start_net(a, "cpu")
    pol_up = int(s0.get("updates", s0.get("rl_updates", 0)))
    weights = weights_hash({k: v for k, v in net.state_dict().items() if k not in held_fresh})[:12]
    rungs = len(s0["ladder"][1]) if s0.get("ladder") else PLACES  # the checkpoint's ladder
    del s0
    net.to(dev)
    pool = Path(a.pool) if a.pool else None
    action_mask = getattr(game, "ACTION_MASK", None)
    if a.bold > 1 and (a.rt or (pool is None and not a.reader_from)):
        raise SystemExit("--bold needs the fleet's count of play at each place: a learning actor, or a frozen control that reads the learners' pool (--reader-from), so that an hour's gate compares like with like; an exam plays its policy as it is")
    if a.frozen and pool is not None:
        raise SystemExit("a frozen exam cannot subscribe to policy updates; use --record-tape to keep its play")
    if a.hints and (a.frozen or a.rt or pool is None):
        raise SystemExit("--hints is for learning actors only (H7: frozen exams and controls play without teacher hints)")
    if a.anti_stuck and (a.frozen or a.rt or pool is None):
        raise SystemExit("--anti-stuck is for learning actors only (H7: frozen exams and controls play their policy as it is)")
    sims = run / "sims"
    saves = game.Saves(sims, n, a.lineage)
    starts = saves.start()
    json.dump(vars(a) | {"weights": weights, "start_updates": pol_up, "starting_saves": starts}, open(run / "config.json", "w"), indent=1)
    env = game.fleet(n, sims, a.seed, rt=bool(a.rt), gpus=tuple(int(g) for g in a.gpus.split(",")), shards=a.shards, restart_every=round(a.restart_every * 600))
    senses = game.Senses(n, dev)
    tape_root = pool if pool is not None else run / "tapes" if a.record_tape else None
    tape = Tape(tape_root / f"{run.name}-{os.urandom(4).hex()}", n, a.tape_cap, create=True,
                meta={"game": a.game, "buttons": list(game.BUTTONS), "senses": senses.identity, "fixed_weights": pool is None, "bold": float(a.bold)}) if tape_root is not None else None
    judge, archive = game.Judge(run), Archive(run, a.archive, a.archive_size) if a.archive else None
    cache, mem = Cache(net, n, dev, torch.bfloat16 if half else torch.float32), torch.zeros(n, NMEM, device=dev)
    lid, start, since, blind = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    prev_tok = None
    away = np.zeros(n, np.int64)  # ticks in a row the place reader has called the frame off the way (or the screen was dark)
    ladder, hot = Progress(n), None
    reader = Reader(Path(a.pool or a.reader_from) / "places", dev) if a.lookup and (a.pool or a.reader_from) else None
    if reader is not None:
        reader.scan()
    hints = HintGuide(pool / "hints", dev, goal=reader.goal[0] if reader is not None and reader.goal else None) if a.hints and pool is not None else None
    if hints is not None:
        hints.scan()
    hint_mask = (np.arange(n) % 2 == 0) if a.hint_half else np.ones(n, bool)
    emb_ring = torch.zeros(16, n, 1600, device=dev, dtype=torch.float16 if half else torch.float32) if a.anti_stuck else None
    emb_len, push_run, esc_t, esc_cell = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), np.full(n, STILL, np.int64)
    readable = torch.zeros(PLACES, dtype=torch.bool, device=dev)  # places on the way the reader can read (0 is "off the way", never a place)
    readable[1:rungs + 1] = not (a.pool or a.reader_from)
    life, total = np.zeros((n, len(EVENTS))), np.zeros((n, len(EVENTS)))
    prev_pad, hist = np.tile(np.array([STILL] + [0] * NB, np.uint8), (n, 1)), np.zeros((n, EFF, NB), np.float32)
    acc, delays = collections.Counter(), collections.Counter()
    stop = lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60) or (run / "STOP").exists()

    def think(tok, pad, sc, first, ef, held):
        with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=half):
            h, m, was = mem_tick(net, step(net, cache, tok, pad, sc, first), mem, first)
        with torch.no_grad():
            hf = h.float()
            lg = net.act(hf, ef, held, pad[:, 0], cache.last_prop).float()
            if reader is not None:
                soft, off, sim, paused = reader.read(tok, return_paused=True)
                return lg, hf, m, was, torch.stack([soft, off, sim]).cpu().numpy(), paused.cpu().numpy()
            odds = net.where(tok).float().masked_fill(~(readable | (torch.arange(PLACES, device=dev) == 0)), -float("inf")).softmax(-1)
            way = odds * readable  # the expected place over places on the way only; with "off the way" (0) the main reading, progress holds
            soft = (way @ torch.arange(PLACES, device=dev, dtype=torch.float32)) / way.sum(-1).clamp(min=1e-9)
            return lg, hf, m, was, torch.stack([soft, odds[:, 0], torch.ones_like(soft)]).cpu().numpy(), np.zeros(n, bool)

    def pay(row, i, channel, amount):
        acc[EVENTS[channel]] += amount
        total[i, channel] += amount
        if row >= start[i]:
            life[i, channel] += amount
        if tape is not None:
            tape.pay(row, i, channel, amount)

    def end(i, why):
        jsonl(run / "lives.jsonl", {"body": int(i), "life": int(lid[i]), "start": int(start[i]), "end": int(t), "why": why} | {k: float(v) for k, v in zip(EVENTS, life[i], strict=True)})
        lid[i] += 1
        start[i], life[i] = t, 0

    if a.rt and a.frozen:
        tok = senses.warm(env.frame_hw)
        sample(think(tok, torch.as_tensor(prev_pad, device=dev), torch.zeros(n, NSC, device=dev), torch.ones(n, device=dev, dtype=torch.bool), torch.zeros(n, EFF * NB, device=dev),
                     torch.zeros(n, device=dev, dtype=torch.long))[0], gen, net.floor)
        cache = Cache(net, n, dev, torch.bfloat16 if half else torch.float32)
        if half:
            torch.cuda.synchronize(dev)
    t, t_wall = 0, time.time()
    t_log = t_load = t_save = t_wall
    pol_mt, goal_seen, home_ref = 0, None, 4.0
    frames = env.initial_frames()
    try:
        while not stop(t, time.time() - t_wall):
            first = env.dones()
            for i in np.flatnonzero(first if t > 0 else np.zeros(n, bool)):
                end(i, "restart")
            seen = senses.look(t, frames, first, start)
            tok, lit, sc = seen["tok"], seen["lit"], seen["sc"]
            if tape is not None:
                tape.open(t)
            hist = np.concatenate([hist[:, 1:], (prev_pad[:, None, 1:] > 0).astype(np.float32)], 1)
            blind = np.where(seen["unreadable"], blind + 1, 0)
            stuck = (a.stuck > 0) & (blind >= a.stuck) & ~np.asarray(first, bool)
            blind[stuck] = 0
            died = np.zeros(n, bool)
            for row, i in seen["deaths"]:
                if row < start[i]:
                    continue
                died[i] = True
                acc["deaths"] += 1
                if tape is not None and tape.end(row, t, i) and row < t:
                    acc["death_charge"] += tape.charge(row, start[i], i)  # before end() moves the life's start
                end(i, "death")
            for row, i, channel, amount in seen["events"]:
                pay(row, i, channel, amount)
            for row, i, level in seen["levels"]:
                jsonl(run / "events.jsonl", {"kind": "objective", "tick": int(t), "body": i, "at": row, "held": level, "life": int(lid[i])})
            if archive is not None:
                archive.counter(t, frames, *senses.objective)
            lg, h_now, mem, m_in, read, paused_np = think(tok, torch.as_tensor(prev_pad, device=dev), torch.as_tensor(sc, device=dev), torch.as_tensor(first, device=dev),
                                                          torch.as_tensor(hist.reshape(n, -1), device=dev), torch.as_tensor(np.minimum(since, 255), device=dev))
            moved = np.ones(n, bool) if prev_tok is None else ((tok.float() - prev_tok.float()).abs().mean((1, 2, 3)) >= STILL_PICTURE).cpu().numpy()
            prev_tok = tok
            off_known = lit & ~paused_np & (read[1] >= 0.5) & (read[2] >= OFF_SIM) if reader is not None else None
            went = ladder.step(read[0], lit & (read[1] < 0.5) & moved & ~paused_np, first, died, off_known=off_known, home=home_ref if reader is not None else None)  # the place is read only off a moving unpaused picture
            # a frame read on the way takes ten ticks back and does not clear the count: in the water the reader calls one frame in fifty to a hundred on the way,
            # so the longest unbroken run of 25 lake bodies was 174-927 ticks and a count that restarted at every such frame never reached three minutes (11-26)
            away = np.where(np.asarray(first, bool), 0, np.where(lit & (read[1] < 0.5) & ~paused_np, np.maximum(away - 10, 0), away + 1))
            lost = (a.lost > 0) & (away >= a.lost) & ~np.asarray(first, bool) & ~stuck
            stuck, away[lost] = stuck | lost, 0
            if a.wm_escape > 0:
                blk_wm = (cache.blk_streak >= 10).cpu().numpy() & lit & ~paused_np & ~np.asarray(first, bool)
                if blk_wm.any():
                    idx_w = torch.as_tensor(np.flatnonzero(blk_wm), device=dev, dtype=torch.long)
                    mot, haz = net.affordance(h_now[idx_w], H=8)
                    sc_w = mot - 0.5 * haz
                    non_s = torch.arange(STICK, device=dev) != STILL
                    mu_w = sc_w[:, non_s].mean(1, keepdim=True)
                    sd_w = sc_w[:, non_s].std(1, keepdim=True).clamp(min=0.05)
                    adv_w = ((sc_w - mu_w) / sd_w).clamp(-2.0, 2.0)
                    adv_w[:, STILL] = -1.0
                    lg = lg.clone()
                    lg[idx_w, :STICK] += a.wm_escape * adv_w
                    # Trigger a decisive escape redraw on blockage onset and every 0.8s thereafter, letting the chosen escape direction hold smoothly
                    redraw_w = ((cache.blk_streak[idx_w] - 10) % 8 == 0)
                    if redraw_w.any():
                        lg[idx_w[redraw_w], NA] += 2.0
                    acc["wm_escape"] += int(blk_wm.sum())
            if hot is not None:
                lg = tempered(lg, torch.as_tensor(hot[ladder.at], device=dev, dtype=lg.dtype), mask=action_mask)
            if hints is not None:
                h_bias, h_hit = hints.guide(tok, hint_mask & lit & ~paused_np)
                lg = lg + h_bias.to(lg.dtype)
                acc["hint_hits"] += int(h_hit.sum())
            if emb_ring is not None:
                with torch.no_grad():
                    emb_now = Reader.see(tok).to(emb_ring.dtype)
                    slot = t % 16
                    emb_ring[slot] = emb_now
                    reset_m = np.asarray(first, bool) | died | ~lit | paused_np
                    emb_len = np.where(reset_m, 0, emb_len + 1)
                    push_run = np.where(reset_m | (prev_pad[:, 0] == STILL), 0, push_run + 1)
                    esc_t = np.where(reset_m, 0, esc_t)
                    cand = (push_run >= 15) & (emb_len >= 16) & (esc_t == 0)
                    if cand.any():
                        c15 = (emb_now.float() * emb_ring[(slot - 15) % 16].float()).sum(-1).cpu().numpy()
                        c5 = (emb_now.float() * emb_ring[(slot - 5) % 16].float()).sum(-1).cpu().numpy()
                        trig = cand & (c15 > 0.95) & (c5 > 0.96)
                        if trig.any():
                            esc_t[trig] = 10
                            esc_cell[trig] = prev_pad[trig, 0]
                            push_run[trig] = 0
                    active_esc = esc_t > 0
                    if active_esc.any():
                        idx_e = np.flatnonzero(active_esc)
                        lg = lg.clone()
                        for bi in idx_e:
                            cone = _STICK_CONE[int(esc_cell[bi])]
                            lg[bi, :STICK][torch.as_tensor(cone, device=dev)] -= 3.5
                            if esc_t[bi] == 10:
                                lg[bi, NA] += 1.5
                        acc["anti_stuck"] += int(active_esc.sum())
                        esc_t[active_esc] -= 1
            acc["went"] += float(went.sum())
            acc["paused"] += int(paused_np.sum())
            pa, sw = sample(lg, gen, net.floor)
            fresh, pa = sw.cpu().numpy(), pa.cpu().numpy()
            mu = None
            held, since = np.minimum(since, 255).astype(np.uint8), np.where(fresh, 1, since + 1)
            hp = np.where(fresh[:, None], pa, prev_pad).astype(np.uint8)
            if stuck.any():
                env.restart(stuck)
                for i in np.flatnonzero(stuck):
                    jsonl(run / "events.jsonl", {"kind": "reset", "body": int(i), "tick": int(t), "why": "off the way" if lost[i] else "lives unreadable"})
            shown = frames.copy() if archive is not None and t % archive.stride == 0 else None
            env.send(hp)
            for row, i, channel, amount in senses.late(t):
                pay(row, i, channel, amount)
            sent = env.submitted_sequences() if a.rt and tape is not None else None
            frames = env.recv()
            applied = hp
            if a.rt:
                applied = env.executed_actions().astype(np.uint8)
            received = ~env.dones() & ~stuck
            if a.rt:
                received &= env.live() & ~env.late_actions()
                lat = env.latency_ms()
                delays.update(np.rint(lat[np.isfinite(lat)] * 10).astype(np.int64))
            if tape is not None:
                if sent is not None:
                    received &= (sent >= 0) & (env.applied_sequences() == sent) & (applied == hp).all(1)
                tape.fill(t, tok.cpu().numpy(), applied, probs(lg, net.floor).cpu().numpy().astype(np.float16) if mu is None else mu, m_in.half().cpu().numpy(), sc, np.asarray(first, bool), lit, fresh & received,
                          lid.astype(np.int32), held, received, senses.settled(t, tape.oldest, start), went, ladder.at.astype(np.int8), ladder.top.astype(np.int8))
            if shown is not None:
                archive.add(t, shown, applied, first)
            judge.add(t, env.telem())
            prev_pad = applied
            acc["ticks"] += n
            acc["fresh"] += int(fresh.sum())
            t += 1
            now = time.time()
            source = pool if pool is not None else Path(a.reader_from) if a.reader_from else None
            if source is not None and now - t_load >= a.pub_every:
                t_load = now
                if reader is not None and reader.scan():
                    ladder.reset()
                    jsonl(run / "events.jsonl", {"kind": "ladder", "tick": int(t), "goal": reader.goal[0] if reader.goal else None, "places": len(reader.goal[1]) if reader.goal else 0, "by": "the store"})
                if hints is not None:
                    hints.scan(goal=reader.goal[0] if reader is not None and reader.goal else None)
                f = source / "policy.pt"
                if f.exists() and f.stat().st_mtime_ns != pol_mt:
                    try:
                        modified = f.stat().st_mtime_ns
                        got = torch.load(f, map_location=dev, weights_only=False)
                        if pool is not None:
                            net.load_state_dict(got["net"])
                            pol_up = got["updates"]
                        else:  # a frozen actor takes the published place reader only: it reads progress as the learners do, and plays its own policy
                            net.load_state_dict({k: v for k, v in got["net"].items() if k.startswith("where.")}, strict=False)
                        pol_mt = modified
                        if got.get("readable"):
                            readable[:] = False
                            readable[[k for k in got["readable"] if 0 < k < PLACES]] = True
                        if got.get("home") is not None:
                            home_ref = float(got["home"])
                        if a.bold > 1 and got.get("seen") is not None:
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
                       "deaths": acc["deaths"], "decisions": acc["fresh"], "went": acc["went"], "paused": acc["paused"], "hint_hits": acc["hint_hits"], "anti_stuck": acc["anti_stuck"],
                       "wm_escape": acc["wm_escape"], "furthest": np.bincount(ladder.top, minlength=1).tolist()} | {k: round(acc[k], 2) for k in EVENTS}

                if a.rt and delays:
                    ms = np.array(sorted(delays), np.int64)
                    cum = np.cumsum([delays[k] for k in ms])
                    row["frame_to_pad_ms"] = {q: float(ms[np.searchsorted(cum, p * cum[-1])] / 10) for q, p in (("p50", .5), ("p95", .95))}
                jsonl(run / "log.jsonl", row)
                print(json.dumps(row), flush=True)
                acc, t_log = collections.Counter(), now
    finally:
        judge.flush()
        if archive is not None:
            archive.close()
        if a.lineage:
            try:
                print(json.dumps({"lineage_objectives": saves.merge()}), flush=True)
            except Exception as error:
                print(json.dumps({"save_failed": repr(error)}), flush=True)
        out = {"ticks": t, "body_hours": round(t * n / 36000, 4), "wall_seconds": round(time.time() - t_wall, 2), "events": {k: total[:, j].tolist() for j, k in enumerate(EVENTS)},
               "weights": weights, "senses": senses.identity, "checkpoint": str(Path(a.ckpt).resolve()) if a.ckpt else None, "frozen": bool(a.frozen), "starting_saves": starts}
        if senses.pending():
            out["unconfirmed_objectives"] = senses.pending()
        if tape is not None:
            out["tape"] = tape.path
            tape.meta["closed"] = True
            tape.write_meta()
        if a.rt:
            out["latency_samples"] = sum(delays.values())
            out["rt"] = env.deadline_stats()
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
        k, f = min(len(self.kept), B // 8), min(len(fronts), B // 8)
        r = min(int(round(B * self.share)), B - k - f - 1) if self.replay else 0
        picks = self.pick(live, B - k - f - r) if live else None
        old = self.pick(self.replay, r) if r > 0 else []
        if picks is None or old is None:
            return None
        odds = None
        if f and self.rare > 0 and self.seen is not None and self.seen.sum() > 0:  # place-balanced rarity draw: each place gets weight by play rarity, split evenly across its clips (prevents 188 clips at one place drowning rare summit clips)
            pls = np.clip([self.front.place(x) for x in fronts], 0, len(self.seen) - 1)
            cnts = np.bincount(pls, minlength=len(self.seen)).astype(np.float64)
            w = ((self.seen / self.seen.sum() + 0.002) ** -self.rare)[pls] / np.maximum(cnts[pls], 1.0)
            odds = w / w.sum()
        wins = list(self.pool.map(lambda p: read_window(*p, T, P), picks)) + [self.kept.window(self.rng, T, P) for _ in range(k)] + [self.front.window(self.rng, T, P, fronts, odds) for _ in range(f)]
        olds = list(self.pool.map(lambda p: read_window(*p, T, P), old))
        return stack_windows([w | {"rp": np.bool_(False), "clip": np.bool_(i >= len(picks))} for i, w in enumerate(wins)] +  # clip: a rehearsed window (a kept objective, a frontier clip)
                             [w | {"rp": np.bool_(True), "clip": np.bool_(False)} for w in olds])

    def pick(self, tapes, n):
        """n windows; with rare > 0, drawn from `choices` x n uniform candidates with odds that grow as their ladder places are rarer in play (a window weighs the
        mean over its trained ticks of (share of play at that place + 0.002) ** -rare), so the frontier is trained many times its share of play"""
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
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.device)
    half = dev.type == "cuda"
    if half:
        torch.cuda.set_device(dev)
    torch.manual_seed(a.seed)
    run, pool = Path(a.run), Path(a.pool)
    run.mkdir(parents=True, exist_ok=True)
    pool.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    net, s0, fresh = start_net(a, dev)
    game = adapter.game(a.game)
    action_mask = getattr(game, "ACTION_MASK", None)
    prices = prices_of(a)
    net.mem.train()
    named = dict(net.named_parameters())
    groups = [[p for name, p in named.items() if name.startswith(pre)] for pre in GROUPS]
    if sum(map(len, groups)) != len(named):
        raise SystemExit("a weight of the network belongs to no learning group")
    rates = (a.lr, a.pi_lr, a.v_lr, a.v_lr)
    opt = torch.optim.Adam([{"params": g, "lr": lr} for g, lr in zip(groups, rates, strict=True)], eps=1e-6)
    resumed = False
    compat_fresh = all(k.startswith(("prev_s.", "inp_p.", "prop_pi.", "roll_h.", "roll_m.", "roll_c.", "spatial motion", "place reader widened")) for k in fresh)
    if "opt" in s0 and fresh and not compat_fresh and not a.fresh_opt:
        raise SystemExit(f"newly initialised {fresh}: the optimizer would start cold (say --fresh-opt 1 to allow it)")
    if "opt" in s0 and (not fresh or compat_fresh):
        try:
            resumed = carry_opt(s0["opt"], opt, net=net if fresh else None, old_keys=set(s0["net"]) if fresh else None)
        except ValueError as why:
            if not a.fresh_opt:
                raise SystemExit(f"{why}: the optimizer would start cold (say --fresh-opt 1 to allow it)") from why
    adv_sd = float(s0.get("adv_sd", 0.0)) or None
    th, rng = TwoHot().to(dev), np.random.default_rng([a.seed, 29])
    P, T, B = a.burn, a.T, a.bs
    loaded = (load_net(a.ref, dev)[0] if a.ref else copy.deepcopy(net)).eval()  # the reference: the anchor's base, and the odds of play taped without this network's (a tape from before the unification)
    loaded.mem.flatten_parameters()
    ema = copy.deepcopy(net).eval() if a.rl == "direct" else None
    if ema is not None:
        ema.mem.flatten_parameters()
    kept, places, front = Kept(pool / "kept"), Places(pool / "places"), Kept(pool / "front", sure=True)
    reader = Reader(pool / "places", dev) if a.lookup else None
    stepped, fronts = np.asarray(s0.get("stepped", np.zeros(256)), np.int64).copy(), np.zeros(256, np.int64)
    seen = np.asarray(s0.get("seen", np.zeros(PLACES)), np.float64).copy()  # ticks of play at each ladder place, for --rare
    if len(seen) < PLACES:
        seen = np.pad(seen, (0, PLACES - len(seen)))
    tapes, cursors = {}, ({} if a.clear_cursors else {k: np.asarray(v) for k, v in s0.get("cursors", {}).items()})
    replay = [Tape(p) for p in a.replay]
    for tp in replay:
        if not tp.native or tp.tok.shape[2:] != (*GRID, K) or tp.pad.shape[2:] != (1 + NB,) or tp.c < P + T + 130:
            raise SystemExit(f"{tp.path}: not a tape of this network's play that a window fits in")
    rows, budget, updates, base = int(s0.get("rows", 0)), float(s0.get("budget", 0.0)), 0, int(s0.get("updates", s0.get("rl_updates", 0)))
    home = s0.get("home")
    json.dump(vars(a) | {"prices": prices, "resumed_optimizer": resumed, "newly_initialised": fresh, "weights": weights_hash({k: v for k, v in net.state_dict().items() if k not in fresh})[:12]}, open(run / "config.json", "w"), indent=1)

    def scan():
        nonlocal rows, budget, home
        before = places.goal
        places.scan()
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
                    if tp.tok.shape[2:] != (*GRID, K) or tp.pad.shape[2:] != (1 + NB,) or tp.c < P + T + 130:
                        raise ValueError(f"{m.parent}: other frame tokens or pad, or a ring too short for a window")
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
                for at in r[np.diff(both) > 0]:  # a step on: the place the potential rounds to rises
                    k = int(rung[at - r[0]])
                    stepped[k] += 1
                    if a.front and time.time() - t0 >= a.front_wait * 60 and fronts[k] < a.front_cap and stepped[k] * a.front <= stepped.max() and front.offer(tp, int(b), int(at), P + 4 * T):
                        fronts[k] += 1
                        jsonl(run / "learn.jsonl", {"kept_front": name, "body": int(b), "at": int(at), "place": k, "file": f"{tp.key}-{int(b)}-{int(at)}.npz"})
            cursors[tp.key] = np.maximum(hi, cursors[tp.key])

    def state():
        return {"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": base + updates, "opt": opt.state_dict(), "adv_sd": adv_sd or 0.0, "prices": prices, "rows": rows,
                "budget": budget, "cursors": cursors, "learner_wall_seconds": s0.get("learner_wall_seconds", 0.0) + time.time() - t0, "stepped": stepped, "seen": seen, "ladder": places.goal, "home": home}

    def pub():
        publish({"net": {k: v.detach().cpu() for k, v in net.state_dict().items()}, "updates": base + updates, "cfg": net.cfg, "ladder": places.goal,
                 "readable": [int(k) for k in np.flatnonzero(places.files >= NAMED)], "seen": seen.tolist(), "home": home}, pool / "policy.pt")

    t0 = t_pub = t_log = t_keep = time.time()
    if s0.get("ladder") is not None:
        places.goal = (s0["ladder"][0], tuple(s0["ladder"][1]))  # the ladder the checkpoint's place reading is on: the first scan carries it over if the store's differs
    pub()
    scan()
    t_scan = time.time()
    loader = Loader(tapes, kept, front, rng, B, T, P, replay=replay, share=a.replay_share, seen=seen, rare=a.rare)  # with one reference, replayed play is leaned and credited like the rest
    acc, cnt = collections.Counter(), 0
    try:
        while not (run / "STOP").exists() and not (a.minutes and time.time() - t0 >= a.minutes * 60) and not (a.updates and updates >= a.updates):
            if time.time() - t_scan >= 20:
                scan()
                t_scan = time.time()
            live = [tp for tp in tapes.values() if tp is not None]
            bt = loader.get() if budget >= B * T else None
            if bt is not None:
                bt = {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in bt.items()}
                with torch.autocast(dev.type, enabled=False):  # in full precision, as the actor reads
                    soft_r, off_r, sim_r, paused = reads(net, bt, torch.as_tensor(places.files >= NAMED), reader, return_paused=True, return_sim=True)
                with torch.autocast(dev.type, torch.bfloat16, enabled=half):
                    ref_lg = own_logits(loaded, bt, P)
                    ref_odds = probs(ref_lg, loaded.floor)
                    ema_lg = own_logits(ema, bt, P) if ema is not None else None
                    plain = None
                    if bool((bt["bold"] > 1).any()) and seen.sum() > 0:  # a tape drawn boldly: the policy's own odds are taken back out of the taped ones, tick by tick, by the heat of its place
                        with torch.no_grad():
                            warm = torch.as_tensor(heat(seen, 2.0) - 1.0, device=dev, dtype=torch.float32)[bt["rung"][:, P:P + T].long().clamp(0, PLACES - 1)]
                            plain = cooled(bt["mu"][:, P:P + T], 1.0 + (bt["bold"].float()[:, None] - 1.0).clamp(min=0.0) * warm, net.floor, mask=action_mask)
                    with torch.no_grad():  # old replay windows far from ref are neither leaned nor credited; confirmed frontier/star clips are never dropped so rare breakthroughs distill via uncut AWR
                        m = bt["mu"][:, P:P + T].float() if plain is None else plain
                        tick = torch.isfinite(m).all(-1) & (m[..., :STICK].sum(-1) > 0) & bt["fresh"][:, P:P + T]
                        kl_w_win = (kl_pp(m.nan_to_num(0.5), ref_odds.float()) * tick).sum(1) / tick.sum(1).clamp(min=1)
                        cap_win = torch.where(bt["rp"], torch.full_like(kl_w_win, a.far_kl), torch.full_like(kl_w_win, max(a.far_kl, 4.0)))
                        far = (kl_w_win > cap_win) & ~bt["clip"]
                        bt["pg"], bt["rp"] = bt["pg"] & ~far, bt["rp"] | far
                        acc["far_windows"] += float(far.sum())
                    if not bt["pg"].all():
                        odds = bt["mu"][:, P:P + T].clone()
                        odds[~bt["pg"]] = ref_odds[~bt["pg"]].to(odds.dtype)
                        bt["mu"][:, P:P + T] = torch.where((bt["pg"] | bt["rp"])[:, None, None], bt["mu"][:, P:P + T], odds)  # a replayed window keeps its taped odds
                    h, views, prop = unroll(net, bt, P, views=True, return_prop=True)
                    taped = bt["went"][:, P + 1:].float()  # on the CPU while the unroll runs: the taped went gives way to the place pay as the reader reads the window now
                    bt["went"], born = repaid(bt, soft_r, off_r, home, paused=paused, sim=sim_r if reader is not None else None)
                    home = float(np.mean(born)) if born and home is None else home if not born else home + 0.02 * len(born) * (float(np.mean(born)) - home)
                    acc["went_taped"] += float(taped.mean()) * 600
                    steps = ~bt["cut"][:, P + 1:] & (taped.abs() <= 0.0501)  # the ticks of ordinary steps: a death row's charge would swamp the agreement
                    acc["went_same"] += float(torch.corrcoef(torch.stack([taped[steps], bt["went"][:, P + 1:][steps]]))[0, 1].nan_to_num(0.0)) if int(steps.sum()) > 2 else 0.0
                    acc["home"] += home or 0.0
                    if a.rl == "direct":
                        l_rl, st_rl, q_out = rl_loss_direct(net, th, bt, h, P, prices, a.gamma, a.lam, a.ent, a.pg_w, a.awr_w, a.kl_ema, a.kl_ref, adv_sd or 1.0,
                                                            a.alive, a.alive_stick, a.h_v, a.h_pi, paused=paused, prop=prop, ema_lg=ema_lg, ref_lg=ref_lg, return_q=True)
                        q_ret = (q_out["r"].detach(), q_out["v"].detach(), q_out["disc"].detach(), adv_sd or 1.0)
                    else:
                        q_out = parts(net, th, bt, h, P, prices, a.gamma, paused=paused, prop=prop)
                        l_rl, st_rl = rl_loss(net, th, bt, h, P, prices, a.gamma, a.lam, a.ent, a.kl, adv_sd or 1.0, a.tilt, q=q_out, base=ref_odds, step=a.step, cap=a.lean_cap, alive_w=a.alive, stick_w=a.alive_stick, plain=plain)
                        q_ret = (q_out["r"].detach(), q_out["v"].detach(), q_out["disc"].detach(), adv_sd or 1.0)
                    l_f, st = forecast_loss(net, h, bt, P, views=views, paused=paused, prop=prop, q_ret=q_ret)
                    lb = places.batch(rng, a.place_bs)
                    l_w, st_w = where_loss(net, {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in lb.items()}) if lb is not None else (0.0, {})
                loss = a.forecast * l_f + l_rl + l_w
                for group, lr in zip(opt.param_groups, rates, strict=True):
                    group["lr"] = lr * min(1.0, (updates + 1) / 200)
                opt.zero_grad(set_to_none=True)
                if not torch.isfinite(loss):
                    acc["skipped"] += 1
                else:
                    loss.backward()
                    norms = [float(torch.nn.utils.clip_grad_norm_(g, 1.0)) for g in groups]
                    opt.step()
                    if ema is not None:
                        with torch.no_grad():
                            for pe, pn in zip(ema.parameters(), net.parameters(), strict=True):
                                pe.lerp_(pn, a.ema_tau)
                    if st_rl["adv_sd_batch"] > 0:
                        adv_sd = st_rl["adv_sd_batch"] if adv_sd is None else 0.99 * adv_sd + 0.01 * st_rl["adv_sd_batch"]
                    updates, cnt, budget = updates + 1, cnt + 1, budget - B * T
                    for k, v in (st | st_rl | st_w | {"g_body": norms[0], "g_pi": norms[1], "g_v": norms[2], "g_d": norms[3]}).items():
                        acc[k] += v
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
                row = {"minutes": round((now - t0) / 60, 2), "updates": base + updates, "updates_per_s": round(cnt / (now - t_log), 2), "adv_sd": round(adv_sd or 0.0, 5), "tapes": len(live), "rows": rows,
                       "budget": round(budget), "kept": len(kept), "front": len(front), "places": len(places), "stepped": stepped[:20].tolist()} | {k: round(v / max(cnt, 1), 5) for k, v in acc.items()}
                jsonl(run / "learn.jsonl", row)
                print(json.dumps(row), flush=True)
                acc, cnt, t_log = collections.Counter(), 0, now
    finally:
        loader.close()
    pub()
    publish(state(), run / "net.pt")


def args(argv=None):
    ap = argparse.ArgumentParser(description="One: frozen eyes, and a network that plays and learns, every weight of it, from its own recorded play")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="", help="the network to resume; empty starts a new one of --size")
    ap.add_argument("--size", default="S", choices=("S", "M", "L"))
    ap.add_argument("--game", default="sm64")
    ap.add_argument("--learn", type=int, default=0, help="1: the learner, which reads the actors' tapes in --pool and publishes the network there")
    ap.add_argument("--pool", default="", help="folder of actor tapes, kept objectives and the published network; on disk, not in /dev/shm: a tape holds 19 KB a tick")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--pub-every", type=float, default=30.0)
    g = ap.add_argument_group("actor")
    g.add_argument("--envs", type=int, default=32)
    g.add_argument("--gpus", default="0")
    g.add_argument("--shards", type=int, default=8, help="processes that step the lock-step games")
    g.add_argument("--body-hours", "--hours", dest="hours", type=float, default=0.0, help="simulated experience summed across bodies; 12 body-hours at 24 bodies is 30 real-time minutes")
    g.add_argument("--frozen", type=int, default=0, help="1: an exam with fixed weights from the checkpoint")
    g.add_argument("--rt", type=int, default=0, help="1: the real-time fleet at 10 Hz")
    g.add_argument("--record-tape", action="store_true", help="a run without a pool keeps its play in its own tapes folder")
    g.add_argument("--reader-from", default="", help="a frozen actor (a control) reads progress with the place reader and readable places published in this pool, so it and the learners read the same way and a gate on progress compares play, not readers")
    g.add_argument("--bold", type=float, default=1.0, help="learning actors, and the hour's frozen control with --reader-from (never an exam): the pad is drawn at a temperature that rises from 1 where the fleet plays most to this where it has played least (by the learner's count of play at each ladder place, weighed as --rare weighs it); the tape keeps the odds drawn from")
    g.add_argument("--lookup", type=int, default=0, help="1: the place is read by looking a frame up among the frames the teacher has placed (pool/places): its 15 nearest by the cosine of the frame tokens pooled to 5x5 patches, their places weighed by similarity^8; nothing is fitted, a new placement reads from the next scan, and an actor with no pool (an exam) reads no place. For actors and the learner (its place pay is read at learn time). 11-25: on a held-out tenth of the store's files it places 0.77 exactly and 0.86 within one (the trained reader 0.76 and 0.85); on a tape whose own files were left out its pay followed height gained at 0.45 (the trained readers 0.37-0.41), and it read a warp from other bodies' visits where the trained reader, taught the ledge from one visit, read the next as places 11-17; the trained reader's features also died on the King's speech close-up (loss 435)")
    g.add_argument("--stuck", type=int, default=0, help="restart a game after this many ticks without a readable lives count (0: never)")
    g.add_argument("--lost", type=int, default=0, help="restart a game when its count of ticks off the way reaches this (0: never): one up for each tick the place reader calls off the way or the screen is dark, ten down for each tick it calls on the way, never below 0 (in the water the reader calls one frame in fifty to a hundred on the way, and a count cleared by each never finished), as a person resets a console when stuck somewhere that leads nowhere. 11-26: 19-28%% of the fleet's bodies trod water in the lake on the castle grounds for the whole hour (the reader says off the way there, the potential is held, nothing is paid or charged and no skill gets them out); a power-on puts a body back on the lawn in a minute")
    g.add_argument("--restart-every", type=float, default=0.0, help="minutes between scheduled game restarts (0: none)")
    g.add_argument("--lineage", default="", help="save file every game starts from; what the bodies save is merged back")
    g.add_argument("--tape-cap", type=int, default=13500, help="ticks a tape's ring holds")
    g.add_argument("--hints", type=int, default=0, help="1: load teacher exploration hints from pool/hints on learning actors only (refused on frozen/rt)")
    g.add_argument("--hint-half", type=int, default=0, help="1: apply hints only to even-indexed bodies so unhinted bodies provide an in-run control")
    g.add_argument("--anti-stuck", type=int, default=0, help="1: pixel-only wall-stuck exploration escape on learning actors only (refused on frozen/rt)")
    g.add_argument("--wm-escape", type=float, default=0.0, help="weight of frozen-compatible world-model affordance escape when proprioceptively blocked (pure network weights, H1/H5/H6/H7)")
    g.add_argument("--archive", type=int, default=10, help="ticks between archived frames (0: none)")
    g.add_argument("--archive-size", type=int, default=96, help="width of an archived frame; a teacher is shown 320")
    g = ap.add_argument_group("learner")
    g.add_argument("--rl", default="direct", choices=("direct", "legacy"), help="direct: PPO + positive-advantage AWR on pure policy logits with hybrid EMA+Ref KL and gentle critic/policy grad into h; legacy: credit head u + forward KL")
    g.add_argument("--pg-w", type=float, default=1.0, help="direct RL: weight of PPO+AWR policy gradient loss")
    g.add_argument("--awr-w", type=float, default=0.15, help="direct RL: weight of symmetric AWR boost on frontier clips and top breakthroughs")
    g.add_argument("--kl-ema", type=float, default=0.4, help="direct RL: pure-logit KL tether to EMA policy")
    g.add_argument("--kl-ref", type=float, default=0.4, help="direct RL: pure-logit KL tether to starting reference checkpoint")
    g.add_argument("--ema-tau", type=float, default=0.005, help="direct RL: EMA update rate per learner step")
    g.add_argument("--h-v", type=float, default=0.05, help="direct RL: critic gradient scale into brain h")
    g.add_argument("--h-pi", type=float, default=0.05, help="direct RL: policy gradient scale into brain h")
    g.add_argument("--objective-pay", type=float, default=50.0, help="price of a rise of the game's objective counter")
    g.add_argument("--progress-pay", type=float, default=0.0, help="price of a unit of the game's progress counter")
    g.add_argument("--death-cost", type=float, default=0.0)
    g.add_argument("--hurt-cost", type=float, default=0.0, help="cost of a unit of health lost; with no positive pay beside it, a cost teaches waiting where nothing hurts")
    g.add_argument("--place-pay", type=float, default=0.5, help="price of new ground on the goal's ladder (the teacher's own list of places from where a life begins to the star): the network reads, from each frame, where on that ladder the body is (net.where, fitted in the learner on the frames the teacher has placed, pool/places); the actor tracks each body one place at a time in the ladder's order, and every step pays both ways: a step on pays the price, a step back costs it (within a life going back and forth nets nothing; a fall costs the places lost). 11-25: paying only new ground (once per power-on, then once a life) left the known way unpaid; the policy's entropy drifted up and learning bodies fell behind their frozen start")
    g.add_argument("--repay", type=int, default=2, help="accepts 2 only: the place pay is read at learn time: every window's frames go through the place reader as it is now and through Progress, begun at the place the tape holds at the window's first tick and warmed over the burn-in, and that replaces the went the actor taped (the taped rung stays: the rarity draw reads it); a sustained step of the reading further than 2.5 places (what the rate limit pays in 5 s: a warp, a scene change, a fall) is paid on the tick it happens, known from the readings 1 s either side within the same life; a death is charged the fall from where the body died to where lives begin again (a running mean of the first reading after a death, none until one has been seen). 11-25: the day's first warps were all paid wrong on tape (-5.0, unread, -2.7), because the reader was taught the ledge after the play, and a replayed tape kept the pay of the reader of its hour")
    g.add_argument("--front", type=float, default=20.0, help="rehearse the play that first reached a rare place on the ladder: a step on to a place that has been stepped on at most 1/FRONT as often as the most stepped-on place keeps the 2 minutes before it (pool/front); once the teacher has confirmed where the clip ends (scripts/coach.py confirm writes NAME.ok), a batch replays up to an eighth of such clips, paid what the step paid (0: none)")
    g.add_argument("--replay", nargs="*", default=[], help="tapes of earlier runs (folders with frame tokens) replayed beside the run's own in every batch: inside the trust region (--far-kl) their play is leaned and credited as the run's own is, and the critic (corrected by the taped odds) and the world model learn from them as from any tape. 11-25: every leg began with an empty pool, so its first ten minutes trained on the castle walk alone, and in leg 19 the policy moved 0.5-0.66 nats a tick on mountain states within 14 minutes, nearly all of it through the brain, while the learning fleet fell to a third of its frozen start's climbs")
    g.add_argument("--replay-share", type=float, default=0.33, help="share of each batch drawn from --replay")
    g.add_argument("--rare", type=float, default=0.5, help="draw windows by the rarity of their ladder places: odds (share of play at the place + 0.002) ** -RARE, averaged over a window's trained ticks (0.5: a place with 1%% of play is trained ~3-4x its share; 0: uniform)")
    g.add_argument("--front-wait", type=float, default=15.0, help="minutes of a learner's run before it keeps any clip for --front (a new run's first steps are not rare)")
    g.add_argument("--front-cap", type=int, default=20, help="most clips --front keeps a place in one run")
    g.add_argument("--place-bs", type=int, default=256, help="placed frames a batch fits the place reading on, drawn evenly over the places the teacher has named")
    g.add_argument("--wonder-pay", type=float, default=0.0, help="accepts 0 only: the curiosity pay (a tick paid what the network's own model could not agree on, at the body's frontier on the ladder) is gone (11-25: at the top it was ~90%% of all pay, a rent for staying within 3 places of the furthest reached, paid as much with START down: what it taught was camping)")
    g.add_argument("--T", type=int, default=192, help="trained ticks of a window")
    g.add_argument("--burn", type=int, default=448, help="ticks of a window before the trained ones; with fewer than 384 the learner does not see what the actor saw")
    g.add_argument("--bs", type=int, default=12)
    g.add_argument("--ratio", type=float, default=8.0, help="trained ticks per settled tick of play")
    g.add_argument("--updates", type=int, default=0, help="stop after this many updates (0: no limit)")
    g.add_argument("--lr", type=float, default=3e-5, help="eyes and brain; at 1e-4 the lineage head's policy moved four times as far for the same forecast")
    g.add_argument("--pi-lr", type=float, default=5e-5, help="policy and credit head; at the critic's rate the credit head fits a short tape's noise as fast as its signal")
    g.add_argument("--v-lr", type=float, default=3e-4, help="critic and world model")
    g.add_argument("--forecast", type=float, default=1.0, help="weight of the forecast loss")
    g.add_argument("--fresh-opt", type=int, default=0, help="1: allow the optimizer to start cold when the saved state does not fit")
    g.add_argument("--clear-cursors", type=int, default=0, help="1: count every tape row as new (a dry run of the learner on tapes it has read before)")
    g.add_argument("--gamma", type=float, default=0.995)
    g.add_argument("--lam", type=float, default=0.95)
    g.add_argument("--ent", type=float, default=1e-3)
    g.add_argument("--alive", type=float, default=3e-4, help="weight of keeping every button learnable: the policy's own odds of a button are held from sinking more than 2 logits under the floor it is drawn with anyway (the squared shortfall, on the policy head only). 11-25: under the press cost the raw odds of unused buttons sank about a logit an hour (B -7.3 -> -10.2, Z -11.4 -> -14.8, the floor at -6.2); that far down a sampling temperature lifts nothing and a later pay can hardly raise them. Under Adam the rate the sunk rows climb back is set by --pi-lr, not by this weight, which only has to stay small beside the anchor: at 3e-4 B and Z reach the margin within 1-3k updates, the played odds move about 0.01 nats and the bulk overshoots the margin by about a logit; at 1e-3 the term was 0.82 of the policy group's gradient against the anchor's 0.44 and updates clipped")
    g.add_argument("--alive-stick", type=float, default=1e-4, help="the same for the stick's cells. The stick's part does most of the flattening (at 1e-3 the centre came 2-4x over the anchor's target): at most 1e-4")
    g.add_argument("--reach", type=int, default=2, help="accepts 2 only: on a window inside the trust region (played within --far-kl of the reference), the run's own play and a window replayed from the last hour alike, the credit head's advantage is the plain lambda-return: no importance weight cuts its trace (a rehearsed clip and a forced draw keep V-trace's weights); the critic's target stays V-trace's. 11-25: V-trace's trace, lam x min(1, rho) with rho the ratio of the joint odds of a 51-way pad, kept 0.51 of a pay 10 ticks after a decision and 0.30 at 20 on ordinary play (medians 0.47, 0.17), and the crouch that fired a warp, paid over the 7 s after it, was credited 0.10, -0.28, -0.29, -1.15 and 0.26 sd on five warps (uncut: 3.40, 1.81, 2.55, -0.05, 1.29), so the credit head held Z worth -0.27 on the warp point; on 32 saved warps the replayed third of every batch, still under V-trace's trace, credited the crouch +0.04..+0.22 against +0.73..+0.88 uncut")
    g.add_argument("--kl", type=float, default=1.0, help="cost of leaving the anchor's target: the reference network's odds leaned by the credit head (--step); it is what keeps the brain readable to the policy")
    g.add_argument("--effort", type=float, default=0.0005, help="cost of a new stick draw (a person's play costs effort; general: stamina, attention)")
    g.add_argument("--press-cost", type=float, default=0.001, help="cost of each button newly pressed (11-25 hour 1: learning bodies pressed START 87 times a body-minute, their frozen start 50)")
    g.add_argument("--still-cost", type=float, default=0.007, help="cost of a tick on a frozen picture (a pause screen): time is not free (11-25: the pause screen took 43%% of mountain game time; pausing deferred a fall's charge)")
    g.add_argument("--stuck-cost", type=float, default=0.0, help="cost of a tick actively pushing stick into a solid obstacle with zero 1.5s visual scene translation (pure pixels+pad, 0 on menus/still/paused/moving)")
    g.add_argument("--step", type=float, default=0.1, help="the anchor's target is the reference network's odds leaned by the credit head, scaled down where it would sit further than this many nats a decision from them; above 0 (11-25: the rule at 0, the odds just played re-leaned by --tilt, compounded each step on the last; it is gone)")
    g.add_argument("--far-kl", type=float, default=1.0, help="a window whose taped odds sit further than this from the reference's (nats a decision) is neither leaned nor credited (11-25: old rehearsal clips sat 5-7 nats away and drew half of the anchor's pull)")
    g.add_argument("--lean-cap", type=float, default=3.0, help="the most the lean moves any part of the pad, in logits")
    g.add_argument("--fill", type=int, default=0, help="accepts 0 only: the lean is scaled down to the --step budget and never up to it, so a part of the pad moves in proportion to the credit head's worth of it (11-25: filled to the budget, 1, the lean was the sign of the worth times --lean-cap, the same step for strong evidence and weak; it is gone)")
    g.add_argument("--ref", default="", help="the reference network, the anchor's base (default: the checkpoint the run starts from)")
    g.add_argument("--tilt", type=float, default=10.0, help="how far the credit head leans that target, in logits per sd of advantage; the head is fitted on what was drawn less the played odds, so one tick's noise moves nothing")
    g.add_argument("--keep-min", type=float, default=30.0, help="minutes between checkpoints")
    a = ap.parse_args(argv)
    for bad, why in ((a.step <= 0, "--step must be above 0: it is the anchor's budget in nats a decision from the reference (the rule at 0, the odds just played re-leaned by --tilt, is gone)"),
                     (a.fill != 0, "--fill accepts 0 only: the lean is scaled down to the --step budget, never up to it (the filled lean, 1, is gone)"),
                     (a.reach != 2, "--reach accepts 2 only: inside the trust region the credit head's advantage is the uncut lambda-return on the run's own and replayed play alike (V-trace's trace there, 0, and the uncut return on fresh play only, 1, are gone)"),
                     (a.wonder_pay != 0, "--wonder-pay accepts 0 only: the curiosity pay is gone"),
                     (a.repay != 2, "--repay accepts 2 only: the place pay is read at learn time with a sustained step paid at once (the taped went, 0, and the re-read without the step, 1, are gone; the life's record, 3, was never merged into this line: branch fast, 718e91f3)")):
        if bad:
            ap.error(why)
    return a


if __name__ == "__main__":
    a = args()
    learn(a) if a.learn else play(a)
