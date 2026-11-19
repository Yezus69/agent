import argparse
import collections
import copy
import fcntl
import hashlib
import io
import json
import os
import signal
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import (EFF, GRID, HEADS, K, NA, NB, NMEM, NSC, POLICY, SCREEN_FIELDS, STICK, TAPE, Cache, Health, Pain, Reach, Tape, TwoHot, bootstrap_panel, fit_bootstrap, flow_loss, flow_pairs, goal_decisions, goal_gain, goal_loss, goal_pairs, goal_rl_loss, goal_windows,
                             mem_tick, Vault, episode_history, expand_buttons, load_adam, load_net, probs, publish, reach_loss, returns, rl_loss, sample, sil_loss, step, tape_windows, trunk_hash, view, weights_hash)

CORE = Path("/home/yezus/agent/runs/core")
BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START", "R")
NOPAD = np.array([12] + [0] * NB, np.uint8)
PERIOD = 3600.0


def jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def recipe(a, pain_weights=None):
    reward = {"coin": a.coin_pay, "star": a.star_pay, "death": a.death_cost, "pain": a.pain_cost, "reach": a.reach_pay, "tau": a.reach_tau, "rare": a.reach_rare, "sub": a.reach_sub, "gap": a.reach_gap} | ({"deep": a.deep_pay} if a.deep_pay else {}) | ({"cell_view": 1} if a.reach_tau > 0 else {})
    if a.pain_reader:
        reward["pain_reader"] = hashlib.sha256(Path(a.pain_reader).read_bytes() if pain_weights is None else pain_weights).hexdigest()
    return reward


class Senses:
    def __init__(self, n, dev, reader):
        from couch.agent.climb import Sense
        from couch.agent.hud import Reader
        from couch.agent.replay import Tokens
        from couch.perception.encoder import Eyes
        self.n = n
        self.eyes = Eyes(dev, batch_size=n)
        self.tokens = Tokens().to(dev)
        self.tokens.load_state_dict({k[7:]: v for k, v in torch.load(CORE / "senses" / "tokens_start.pt", map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        self.lives = Reader(str(CORE / "senses" / "lives_head.pt"), dev)
        self.counters = Reader(reader, dev)
        encoder = self.eyes.encoder.model.config
        self.identity = [encoder.name_or_path, getattr(encoder, "_commit_hash", None),
                         *[weights_hash(m.state_dict(), ("",)) for m in (self.tokens, self.lives.head, self.counters.head)]]
        self.sense = Sense(n, 0.1252)
        self.read = None

    @torch.no_grad()
    def observe(self, frames):
        tok = self.tokens.encode(self.eyes(frames)[0])
        lum = frames[:, ::4, ::4].reshape(self.n, -1).mean(1)
        dark = (lum < 24) | (lum > 250)
        lives = np.where(dark, -1, self.lives(frames)["lives"])
        return tok, lives, dark, self.counters(frames)

    def __call__(self, t, frames, first):
        tok, lives, dark, self.read = self.observe(frames)
        return tok, lives, dark, self.sense.step(t, dark, lives, tok.float().mean((1, 2)).cpu().numpy(), first)


@torch.no_grad()
def warm_player(net, senses, health, frame_hw, dev):
    n = senses.n
    tok, _, dark, _ = senses.observe(np.full((n, *frame_hw, 3), 127, np.uint8))
    health.read(tok)
    pad = torch.as_tensor(np.tile(NOPAD, (n, 1)), device=dev)
    with torch.autocast("cuda", torch.bfloat16):
        h = step(net, Cache(net, n, dev), tok, pad, torch.zeros(n, NSC, device=dev, dtype=torch.float16), torch.ones(n, device=dev, dtype=torch.bool))
        h, _ = mem_tick(net, h, torch.zeros(n, NMEM, device=dev))
        logits = net.act(h, torch.zeros(n, EFF * NB, device=dev), torch.zeros(n, 2, device=dev, dtype=torch.float16))
    sample(logits.float(), torch.Generator(device=dev))
    Reach(n, dev, cap=0).step(net, h, ~dark)
    torch.cuda.synchronize(dev)


class Scalars:
    def __init__(self, n):
        self.n = n
        self.health, self.lives, self.t_restart, self.life0 = np.full(n, -1.0), np.full(n, -1.0), np.zeros(n), np.full(n, -1)

    def step(self, t, first, dark, sensed, lives, counters, start):
        first, dark = np.asarray(first, bool), np.asarray(dark, bool)
        self.t_restart[first] = t
        new = first | (np.asarray(start) != self.life0)
        self.health[new], self.life0 = -1.0, np.asarray(start).copy()
        s = np.asarray(sensed, float)
        self.health = np.where((s >= 0) & ~dark, s, self.health)
        lv = np.asarray(lives, float)
        self.lives = np.where((lv >= 0) & ~dark, lv, self.lives)
        sc = np.zeros((self.n, NSC), np.float32)
        sc[:, 0], sc[:, 1] = np.clip(self.health, 0, 8) / 8.0, self.health >= 0
        sc[:, 2], sc[:, 3] = np.clip(self.lives, 0, 8) / 8.0, self.lives >= 0
        sc[:, 4], sc[:, 5] = np.clip(counters.coin_ref, 0, 100) / 100.0, np.clip(counters.star_ref, 0, 120) / 120.0
        sc[:, 6] = np.clip(t - self.t_restart, 0, PERIOD) / PERIOD
        sc[:, 7] = np.clip(t - np.asarray(start), 0, PERIOD) / PERIOD
        return sc


class Telem:
    def __init__(self, run):
        self.dir, self.rows, self.k0 = Path(run) / "telem", [], 0
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, tel, reach=None, deep=None):
        if not self.rows:
            self.k0 = t
        row = dict(level=tel["level"].astype(np.int16), pos=np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32), health=tel["health"].astype(np.int16),
                   action=tel["action"].astype(np.uint32), stars=tel["stars"].astype(np.int16))
        if "cam_yaw" in (tel.keys() if isinstance(tel, dict) else tel.dtype.names):
            row["cam_yaw"] = tel["cam_yaw"].astype(np.int16)
        if reach is not None:
            row["reach"] = reach.astype(np.float16)
        if deep is not None:
            row["deep"] = deep.astype(np.float32)
        self.rows.append(row)
        if len(self.rows) >= 600:
            self.flush()

    def flush(self):
        if self.rows:
            np.savez(self.dir / f"t{self.k0:08d}.npz", **{k: np.stack([r[k] for r in self.rows]) for k in self.rows[0] if all(k in r for r in self.rows)})
            self.rows = []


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


class Keep:
    def __init__(self, run, n, L):
        self.dir, self.n, self.L = Path(run) / "kept", n, L
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tok = np.zeros((L, n, *GRID, K), np.int8)
        self.pad, self.sc = np.zeros((L, n, 1 + NB), np.uint8), np.zeros((L, n, NSC), np.float16)
        self.first, self.lit, self.rew = np.zeros((L, n), bool), np.zeros((L, n), bool), np.zeros((L, n), np.float32)
        self.lid = np.zeros((L, n), np.int32)
        self.t, self.record = 0, 0.0
        self.writer = RecordingWriter()

    def add(self, t, tok, pad, sc, first, lit, lid):
        k = t % self.L
        self.tok[k], self.pad[k], self.sc[k], self.first[k], self.lit[k], self.rew[k] = tok, pad, sc, first, lit, 0.0
        self.lid[k] = lid
        self.t = t + 1

    def pay(self, row, i, v, objective=False):
        lo = max(0, self.t - self.L)
        if lo <= row < self.t:
            self.rew[row % self.L, i] += v
            if objective:
                return self.save(i, self.lid[row % self.L, i], award=row)

    def save(self, i, life, start=None, reach=np.nan, award=-1):
        if award < 0 and (reach <= self.record or self.t - start < 50):
            return None
        ticks = np.arange(max(0, self.t - self.L), self.t)
        ticks = ticks[self.lid[ticks % self.L, i] == life]
        if not len(ticks):
            return None
        if award < 0:
            self.record = reach
        rows, end = ticks % self.L, ticks[-1] + 1
        suffix = "" if award < 0 else f"_award{award}"
        data = {key: getattr(self, key)[rows, i] for key in ("tok", "pad", "sc", "first", "lit", "rew")}
        data.update(start=ticks[0] if start is None else start, end=end, reach=reach, star=award >= 0, award=award)
        self.writer.submit(self.write, self.dir / f"b{i}_l{life}_t{end}{suffix}.npz", data)
        return int(life)

    def write(self, path, data):
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **data)
        tmp.replace(path)

    def close(self):
        self.writer.close()


class Archive:
    def __init__(self, run, size=96, stride=10, every=None):
        self.dir, self.size, self.stride, self.every = Path(run) / "archive", size, stride, max(1, 600 // stride) if every is None else every
        self.buf, self.t0 = [], 0
        self.writer = RecordingWriter()
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, frames, act, lives, first):
        import cv2
        if t % self.stride:
            return
        if not self.buf:
            self.t0 = t
        self.buf.append(([cv2.resize(f, (self.size, self.size * 3 // 4), interpolation=cv2.INTER_AREA) for f in frames], act, lives, first))
        if len(self.buf) >= self.every:
            self.flush()

    def flush(self):
        if self.buf:
            buf, t0, self.buf = self.buf, self.t0, []
            self.writer.submit(self._write, buf, t0)

    def counter(self, tick, frames, before, after):
        from PIL import Image
        for body in np.flatnonzero((after >= 0) & (after != before)):
            frame = Image.fromarray(frames[body].copy())
            self.writer.submit(frame.save, self.dir / f"counter_b{body}_t{tick}_{before[body]}_to_{after[body]}.png")

    def _write(self, buf, t0):
        import cv2
        jp = [cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1] for row in buf for f in row[0]]
        np.savez(self.dir / f"a{t0:08d}.npz", jpg=np.concatenate(jp), off=np.cumsum([0] + [len(j) for j in jp]), act=np.stack([r[1] for r in buf]),
                 lives=np.stack([r[2] for r in buf]), first=np.stack([r[3] for r in buf]), n=len(buf[0][0]), stride=self.stride)

    def close(self):
        self.flush()
        self.writer.close()


def record_pay(tape, keep, row, i, value, objective=False, progress=0, lost=0):
    taped = tape.pay(row, i, value, objective, progress, lost) if tape is not None else None
    clip_life = keep.pay(row, i, value, objective) if keep is not None else None
    if objective:
        return {"clip_queued": clip_life is not None, "taped": taped,
                "source_life": int(tape.lid[row % tape.c, i]) if taped else clip_life}


def load_reach(net, path):
    z = torch.load(path, map_location="cpu", weights_only=False)
    net.reach.load_state_dict(z["reach"])
    return float(z.get("lam", 1.0))


def play(a):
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
    from couch.adapter.fleet import SAVE, merge_saves
    from couch.agent.hud import Ledger, MeterReader
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run, n, dev = Path(a.run), a.envs, torch.device(a.device)
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    rng, gen = np.random.default_rng(a.seed), torch.Generator(device=dev).manual_seed(a.seed)
    net, s0, missing = load_net(a.ckpt, "cpu")
    start_updates = int(s0.get("rl_updates", 0))
    theta = a.goal_theta or float(s0.get("theta", 0.85))
    old_pad = a.frozen and a.legacy_boot and s0["net"]["pi.2.bias"].numel() == STICK + 7
    del s0
    if any(k.startswith("reach.") for k in missing):
        if not a.reach_init:
            raise SystemExit(f"{a.ckpt} has no reach head; pass --reach-init")
        load_reach(net, a.reach_init)
    signature = trunk_hash(net)
    return_policy = weights_hash(net.state_dict(), POLICY + ("reach.",)) if not a.pool else None
    net.to(dev)
    tape, pool = None, Path(a.pool) if a.pool else None
    if a.frozen and pool is not None:
        raise SystemExit("a frozen exam cannot subscribe to policy updates; use --record-tape to keep its play")
    pain_weights = Path(a.pain_reader).read_bytes() if a.pain_reader else None
    pain_reader = MeterReader(io.BytesIO(pain_weights)) if pain_weights is not None else None
    reward = recipe(a, pain_weights)
    fields = SCREEN_FIELDS + ("pain_level",) if pain_reader is not None else SCREEN_FIELDS
    tape_root = pool if pool is not None else run / "tapes" if a.record_tape else None
    if tape_root is not None:
        tape = Tape(str(tape_root / f"{run.name}-{os.urandom(4).hex()}"), n, net.d, a.tape_cap, create=True,
                    meta={"trunk": signature, "reward": reward, "session_counters": True, "fixed_weights": pool is None, "screen_fields": fields}, ct=a.tok_cap)
    trial_id = tape.key if tape is not None else os.urandom(16).hex()
    json.dump(vars(a) | {"trunk": signature, "start_rl_updates": start_updates, "reward": reward, "trial_id": trial_id}, open(run / "config.json", "w"), indent=1)
    sims = run / "sims"
    prefix = (30, 100) if a.legacy_boot else None
    buttons, drawn_buttons = (BUTTONS[:8], 7) if old_pad else (BUTTONS, NB)
    if a.lineage:
        print(json.dumps({"lineage_stars": [merge_saves([a.lineage, sims / f"sim{i}" / SAVE], sims / f"sim{i}" / SAVE) for i in range(n)]}), flush=True)
    if a.rt:
        from couch.adapter.sm64_rt import RtFleet
        env = RtFleet(n, sims, a.seed, gpus=tuple(int(g) for g in a.gpus.split(",")), buttons=buttons, prefix=prefix)
    else:
        from couch.adapter.fleet import make
        env = make(n, sims, a.seed, shards=min(8, n), buttons=buttons, prefix=prefix, gpus=tuple(int(g) for g in a.gpus.split(",")), restart_every=round(a.restart_every * 600))
    senses = Senses(n, dev, a.reader)
    health = Health().to(dev).eval()
    health.load_state_dict({"gate": torch.zeros(())} | dict(torch.load(CORE / "senses" / "health.pt", map_location=dev, weights_only=False)["health"]))
    return_sensors = senses.identity + [weights_hash(health.state_dict(), ("",))] if return_policy else None
    if a.rt and a.frozen and a.goal_p == 0:
        warm_player(net, senses, health, env.frame_hw, dev)
    pain, counters, scal, reach = Pain(n), Ledger(n), Scalars(n), Reach(n, dev, cap=36000 if pool is not None and not a.reach_tau else 0, gap=a.reach_gap, rare=a.reach_rare, tau=a.reach_tau, sub=a.reach_sub)
    telem, archive = Telem(run), Archive(run, stride=a.archive_stride) if a.archive else None
    keep = Keep(run, n, a.keep_ticks) if a.keep_ticks else None
    cache = Cache(net, n, dev)
    mem = torch.zeros(n, NMEM, device=dev)
    lid, start = np.arange(n, dtype=np.int64) * 0, np.zeros(n, np.int64)
    paid, coins, best = np.zeros(n), np.zeros(n, np.int64), np.zeros(n)
    prev_pad, hist, blind = np.tile(NOPAD, (n, 1)), np.zeros((n, EFF, NB), np.float32), np.zeros(n, np.int64)
    acc = collections.Counter()
    total_pay = collections.Counter()
    screen_returns = np.zeros((n, 2), np.int64)
    if a.goal_p > 0 and tape is not None and (not a.tok_cap or a.rt):
        raise SystemExit("goal practice on a tape needs --tok-cap and lock-step play")
    RL = a.goal_ring if a.goal_p > 0 else 1
    gen2 = torch.Generator(device=dev).manual_seed(a.seed + 1)
    proposer = None
    if a.goal_propose:
        from couch.agent.propose import Continuation, Proposer
        proposer = Proposer.load(a.goal_propose, dev)
    lag_lo, lag_hi = (int(v) for v in a.goal_lag.split(","))
    arms = np.array([float(v) for v in a.goal_arms.split(",")]) / sum(float(v) for v in a.goal_arms.split(","))
    fw_lo, fw_hi = (int(v) for v in a.goal_ahead.split(","))
    ring_tok, ring_vw = torch.zeros(RL, n, *GRID, K, dtype=torch.int8, device=dev), torch.zeros(RL, n, 12 * K, device=dev, dtype=torch.float16)
    ring_lid, ring_ok = np.full((RL, n), -1, np.int64), torch.zeros(RL, n, dtype=torch.bool, device=dev)
    g_on, g_cmd, g_id, g_dead, g_lid = np.zeros(n, bool), np.zeros(n, bool), np.full(n, -1, np.int64), np.zeros(n, np.int64), np.full(n, -1, np.int64)
    g_hit, g_don, g_gt, g_depth, chain = np.full(n, -1, np.int64), np.full(n, -1, np.int64), np.full(n, -1, np.int64), np.zeros(n, np.int64), {}
    g_hold, on, g_best, g_first = np.zeros(n, np.int64), np.zeros(0, np.int64), np.zeros(n), np.zeros(n)
    ring_new, recent, cols = np.zeros((RL, n), bool), torch.arange(min(300, RL), device=dev), torch.arange(n, device=dev)
    ring_deep, deep = torch.full((RL, n), 1e9, device=dev), np.zeros(n, np.float32)
    ring_fut, deep_ok, deep_lid, behind = torch.full((RL, n), -1.0, device=dev), np.ones(n, bool), np.full(n, -1, np.int64), torch.arange(1, min(a.goal_far, RL - 1) + 1, device=dev)
    ring_pad, g_did = torch.zeros(RL, n, 1 + NB, dtype=torch.long, device=dev), np.full((n, 1 + NB), 255, np.uint8)
    g_tok, g_vw = torch.zeros(n, *GRID, K, dtype=torch.int8, device=dev), torch.zeros(n, 12 * K, device=dev)
    g_info, g_seq = [None] * n, 0
    atlas = None
    if a.atlas:
        from couch.agent.atlas import Atlas
        atlas = Atlas(str(Path(a.pool or run) / "atlas"), dev, cap=a.atlas_cap, area=a.goal_area)
    at_ds, at_ok, at_firm, at_best = np.zeros(n, np.float32), np.ones(n, bool), np.zeros(n, np.int64), np.full(n, np.nan, np.float32)
    at_was, at_lid, at_deep = np.zeros(n, bool), np.full(n, -1, np.int64), np.full(n, -1.0, np.float32)
    stop = lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60) or (run / "STOP").exists()
    t, t_wall = 0, time.time()
    t_log = t_load = t_save = t_wall
    pol_mt, pol_up, delays = 0, start_updates, collections.Counter()

    def pay(row, i, v, kind, objective=False, progress=0, lost=0):
        acc[kind] += v
        total_pay[kind] += v
        if progress or objective:
            screen_returns[i] += (progress, bool(objective))
        if row >= start[i]:
            paid[i] += v
        return record_pay(tape, keep, row, i, v, objective, progress, lost)

    def charge(t, level, first, dark):
        lost, back = pain.step(level, first, dark)
        for i in np.flatnonzero(lost):
            acc["pain"] += int(lost[i])
            pay(t - int(back[i]), i, -a.pain_cost * float(lost[i]), "pain_pay", lost=lost[i])
        return lost, back

    def end(i, why):
        jsonl(run / "lives.jsonl", {"body": int(i), "life": int(lid[i]), "start": int(start[i]), "end": int(t), "why": why, "paid": round(float(paid[i]), 4),
                                    "coins": int(coins[i]), "reach": round(float(reach.best[i]), 2)})
        best[i] = max(best[i], reach.best[i])
        if keep is not None and keep.save(i, lid[i], start[i], reach.best[i]) is not None:
            jsonl(run / "events.jsonl", {"kind": "kept", "tick": int(t), "body": int(i), "life": int(lid[i]), "reach": round(float(reach.best[i]), 2), "why": why})
        lid[i] += 1
        start[i], paid[i], coins[i] = t, 0.0, 0
        reach.reset(i)

    frames = env.step(prev_pad[:, :1 + len(buttons)]) if a.legacy_boot else env.initial_frames()
    try:
        while not stop(t, time.time() - t_wall):
            first = env.dones()
            tok, lives_seen, dark, events = senses(t, frames, first)
            lit = ~np.asarray(dark, bool)
            for i in np.flatnonzero(first if t > 0 else np.zeros(n, bool)):
                end(i, "restart")
            counters.reset(first)
            sensed = health.read(tok).cpu().numpy()
            sc = scal.step(t, first, dark, sensed, lives_seen, counters, start).astype(np.float16)
            if tape is not None:
                tape.open(t)
            hist = np.concatenate([hist[:, 1:], (prev_pad[:, None, 1:1 + NB] > 0).astype(np.float32)], 1)
            blind = np.where(np.asarray(lives_seen) < 0, blind + 1, 0)
            stuck = (a.stuck > 0) & (blind >= a.stuck) & ~np.asarray(first, bool)
            blind[stuck] = 0
            for e in events:
                if e.get("gameover") or e.get("a", t) < start[e["body"]]:
                    continue
                if e["kind"] == "death":
                    acc["deaths"] += 1
                    pay(e["a"], e["body"], -a.death_cost, "death_pay")
                    if tape is not None:
                        tape.end(int(e["a"]), t, int(e["body"]))
                    end(e["body"], "death")
            rd = senses.read
            before = counters.star_ref.copy() if archive is not None else None
            for i, tick, kind, c in counters.step(t, rd["coins"], rd["stars"], rd["shown"][:, 1] & lit, dark, with_levels=True):
                if kind == "coin":
                    if tick >= start[i]:
                        coins[i] += c
                    acc["coins"] += c
                    pay(tick, i, a.coin_pay * c, "coin_pay", progress=c)
                else:
                    acc["stars"] += 1
                    receipt = pay(tick, i, a.star_pay, "star_pay", objective=int(c))
                    jsonl(run / "events.jsonl", {"kind": "star", "tick": int(t), "body": int(i), "at": int(tick), "held": int(c),
                                                 **receipt})
            if archive is not None:
                archive.counter(t, frames, before, counters.star_ref)
            pain_level = None
            if pain_reader is None:
                lost, back = charge(t, sensed, first, dark)
            ef = torch.as_tensor(hist.reshape(n, -1), device=dev)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                h = step(net, cache, tok.to(torch.int8), torch.as_tensor(prev_pad, device=dev), torch.as_tensor(sc, device=dev), torch.as_tensor(first, device=dev))
                h, mem = mem_tick(net, h, mem)
                rs_np = np.stack([reach.d, reach.best], 1).astype(np.float16)
                rs = torch.as_tensor(rs_np, device=dev)
                res = None
                g_did[:] = 255
                solid = np.zeros(n, bool)
                vw = view(tok) if a.goal_p > 0 or a.tok_cap or atlas is not None else None
                if atlas is not None:
                    born = np.asarray(first, bool) | (t == 0)
                    at_ds[born], at_ok[born] = 0.0, True
                    died = (lid != at_lid) & ~born & (at_lid >= 0)
                    at_ok[died] = False
                    at_best[born | died] = np.nan                                       # every life is paid from where it starts: its first read sets the record
                    seen_now = lit & ~born
                    free = seen_now & (~at_was | died)
                    d_now = atlas.step(vw.float(), ((a.seed & 0xFFFF) << 40) + (np.arange(n, dtype=np.int64) << 24) + lid, seen_now, free, at_ds, at_ok, at_firm)
                    has = np.isfinite(d_now)
                    won = np.where(has & np.isfinite(at_best) & ~free, np.maximum(d_now - at_best, 0.0), 0.0)   # a depth read after darkness sets the record, it is never paid
                    at_best = np.where(has, np.fmax(at_best, d_now), at_best)
                    at_was, at_lid, at_deep = seen_now | born, lid.copy(), np.where(has, d_now, -1.0).astype(np.float32)
                    acc["at_depth"] += float(d_now[has].sum())
                    acc["at_n"] += int(has.sum())
                    acc["at_lit"] += int(seen_now.sum())
                    acc["at_deepest"] = max(acc["at_deepest"], float(d_now[has].max()) if has.any() else 0.0)
                    acc["at_views"], acc["at_refused"], acc["at_lost"] = atlas.n, atlas.full, atlas.lost
                    if a.deep_pay:
                        for i in np.flatnonzero(won > 0):
                            pay(t, i, a.deep_pay * float(won[i]), "deep_pay")
                if a.goal_p > 0:
                    near = (vw * g_vw).sum(-1).float().cpu().numpy()
                    g_best = np.where(g_on & lit, np.maximum(g_best, near), g_best)
                    for i in np.flatnonzero(g_on):
                        why = "restart" if first[i] else "death" if lid[i] != g_lid[i] else "dark" if not lit[i] else None
                        if why is None and near[i] >= theta and g_hit[i] < 0:
                            g_hit[i] = t
                            if g_cmd[i] and tape is not None:
                                tape.arrive(t - 1, int(i), 1.0)
                        if why is None and (t >= g_dead[i] or (g_hit[i] >= 0 and not a.goal_exam)):
                            why = "arrived" if g_hit[i] >= 0 else "timeout"
                        if why is None:
                            continue
                        acc["g_" + why] += 1
                        acc[f"g_{g_info[i]['source']}_{'on' if g_cmd[i] else 'off'}_{'hit' if g_hit[i] >= 0 else 'miss'}"] += 1
                        jsonl(run / "events.jsonl", g_info[i] | {"end": int(t), "why": why, "hit": int(g_hit[i]), "first": round(float(g_first[i]), 3), "best": round(float(g_best[i]), 3)})
                        acc[f"g_{g_info[i]['source']}_{'on' if g_cmd[i] else 'off'}_gain"] += float(g_best[i] - g_first[i])
                        if why == "arrived" and g_cmd[i] and a.goal_chain and not a.goal_exam and g_info[i]["source"] != "past":
                            chain[int(i)] = (int(g_don[i]), int(g_gt[i]), int(g_depth[i]) + 1, g_info[i]["arm"])
                        elif why == "timeout" and g_cmd[i] and a.goal_recover and not a.goal_exam and g_info[i]["source"] != "past":
                            j = int(g_don[i])
                            around = np.arange(max(g_gt[i] - a.goal_recover, t - RL + 1), min(g_gt[i] + a.goal_recover, t - 1))
                            around = around[ring_lid[around % RL, j] == ring_lid[g_gt[i] % RL, j]]
                            if len(around):
                                cs = (ring_vw[torch.as_tensor(around % RL, device=dev), j].float() @ vw[i].float()).float()
                                if float(cs.max()) >= a.goal_overlap:
                                    chain[int(i)] = (j, int(around[int(cs.argmax())]), int(g_depth[i]) + 1, g_info[i]["arm"])
                                    acc["g_recover"] += 1
                        g_on[i], g_cmd[i], g_id[i] = False, False, -1
                    k = t % RL
                    stored = lit & ~np.asarray(first, bool)
                    ring_tok[k], ring_vw[k], ring_lid[k], ring_ok[k] = tok, vw.half(), np.where(stored, lid, -1), torch.as_tensor(stored, device=dev)
                    draw, match = np.flatnonzero(~g_on & stored & (rng.random(n) < a.goal_p)), None
                    if a.goal_exam != 1 and (len(draw) or not a.goal_exam):
                        match = (vw.half() @ ring_vw.view(RL * n, -1).T).float().masked_fill(~ring_ok.view(-1), -1.0)
                        if not a.goal_exam:
                            match.view(n, RL, n)[cols[:, None], ((t - recent) % RL)[None, :], cols[:, None]] = -1.0
                            ring_new[k] = stored & ((match >= a.goal_place).sum(-1).cpu().numpy() < a.goal_new)
                            acc["g_new"] += int(ring_new[k].sum())
                            ring_deep[k], ring_fut[k], dflat = 1e9, -1.0, ring_deep.view(-1)
                            others = match.view(n, RL, n).clone()
                            others[cols, :, cols] = -1.0
                            top = others.view(n, -1).topk(8, dim=1)
                            seen, td = top.values >= a.goal_area, dflat[top.indices]
                            exact = torch.where(match >= theta, dflat[None], torch.full_like(match, 1e9)).min(-1).values.cpu().numpy()
                            mid = torch.where(seen & (td < 1e8), td, torch.full_like(td, float("nan"))).nanmedian(dim=1).values.nan_to_num(1e9).cpu().numpy()
                            deep_ok = np.where(np.asarray(first, bool), True, np.where(lid != deep_lid, False, deep_ok))
                            deep, deep_lid = np.where(np.asarray(first, bool), 0.0, deep), lid.copy()
                            cand = np.minimum(np.where(deep_ok, deep + 1.0, 1e9), np.minimum(exact, mid))
                            solid = stored & seen[:, 0].cpu().numpy() & (cand < 1e8)
                            deep = np.where(solid, cand, deep).astype(np.float32)
                            deep_ok |= solid
                            ring_deep[k] = torch.as_tensor(np.where(solid, deep, 1e9), device=dev)
                            for i in np.flatnonzero(solid):
                                late = top.indices[i][seen[i]]
                                dflat[late[dflat[late] >= 1e8]] = float(deep[i])
                            rows = ((t - behind) % RL)[:, None].expand(-1, n)
                            mine = torch.as_tensor(ring_lid[((t - behind.cpu().numpy()) % RL)] == lid[None, :], device=dev) & torch.as_tensor(solid, device=dev)[None]
                            ring_fut[rows[mine], cols[None].expand_as(rows)[mine]] = torch.maximum(ring_fut[rows[mine], cols[None].expand_as(rows)[mine]], torch.as_tensor(deep, device=dev)[None].expand_as(rows)[mine])
                            acc["g_deep"] += float(deep[solid].sum())
                            acc["g_deep_n"] += int(solid.sum())
                            acc["g_lit_n"] += int(stored.sum())
                            acc["g_deepest"] = max(acc["g_deepest"], float(deep[solid].max()) if solid.any() else 0.0)

                    def carrot(i, j, s_):
                        span = np.arange(s_ + fw_lo, min(s_ + fw_hi, t - 1) + 1)
                        if not len(span):
                            return 0
                        cs = (ring_vw[torch.as_tensor(span % RL, device=dev), j].float() @ vw[i].float()).float().cpu().numpy()
                        seen_ = np.flatnonzero((cs < theta - 0.1) & (cs >= a.goal_overlap))
                        far = np.flatnonzero(cs < theta - 0.1)
                        acc["g_carrot_none"] += not len(far)
                        return int(span[seen_[-1]] - s_) if len(seen_) else int(span[far[0]] - s_) if len(far) else 0

                    def ahead(i, hits):
                        found, led = [], bool(a.goal_deep) and not a.goal_exam and rng.random() < a.goal_lead
                        some = hits[ring_fut.view(-1)[hits].topk(min(16, len(hits))).indices] if led and len(hits) else hits[torch.randperm(len(hits), device=dev, generator=gen2)[:16]]
                        for c in some.tolist():
                            ks, j = divmod(c, n)
                            s_ = t - ((t - ks) % RL)
                            fw = carrot(i, j, s_) if a.goal_carrot else min(int(rng.integers(fw_lo, fw_hi + 1)), t - 1 - s_)
                            kg = (s_ + fw) % RL
                            if fw < fw_lo or (j == i and ring_lid[ks, j] == lid[i]) or (ring_lid[np.arange(s_, s_ + fw + 1) % RL, j] != ring_lid[ks, j]).any() or float((vw[i] * ring_vw[kg, j]).sum()) >= theta - 0.1:
                                continue
                            on_ = np.arange(s_ + 1, min(s_ + a.goal_far, t)) % RL
                            if a.goal_deep:
                                later = ring_deep[torch.as_tensor(on_[ring_lid[on_, j] == ring_lid[ks, j]], device=dev), j]
                                found.append((float(later[later < 1e8].max()) - float(deep[i]) if bool((later < 1e8).any()) else -1e9, s_ + fw, j, kg))
                            else:
                                found.append((bool((ring_new[on_, j] & (ring_lid[on_, j] == ring_lid[ks, j])).any()), s_ + fw, j, kg))
                        if led and found:
                            acc["g_lead"] += 1
                            found = [max(found, key=lambda f: f[0])] + found
                            return [f[1:] for f in found]
                        lead = [f for f in found if f[0]]
                        if proposer is not None and found and not a.goal_exam and rng.random() < a.goal_lead:
                            best = proposer.choose(t, vw[i], [Continuation.from_ring(t, f[2], f[1], ring_tok, ring_vw, ring_lid, ring_new) for f in found])
                            acc["g_proposed"] += 1
                            found = [f for f in found if (f[1], f[2]) == (best.tick, best.body)] + found
                        elif lead and not a.goal_exam and rng.random() < a.goal_lead:
                            acc["g_lead"] += 1
                            found = [lead[int(rng.integers(len(lead)))]] + found
                        return [f[1:] for f in found]

                    def assign(i, picks, source, depth=0, arm0=None):
                        nonlocal g_seq
                        arm, pick = arm0 or "a", 0
                        info = {"kind": "reach", "body": i, "tick": int(t), "source": source, "goal_ticks": [int(q[0]) for q in picks] + [-1] * (2 - len(picks)), "goal_bodies": [int(q[1]) for q in picks] + [-1] * (2 - len(picks)),
                                "deadline": int(t + a.goal_dead), "id": int(g_seq), "depth": depth}
                        subs = [np.flatnonzero((ring_lid[q[2]] >= 0) & (np.arange(n) != q[1])) for q in picks] if a.goal_exam else []
                        if a.goal_exam:
                            if n > 1 and any(len(u) == 0 for u in subs):
                                return
                            arm = ("a", "b", "off", "swap")[int(rng.choice(4, p=(0.35, 0.35, 0.15, 0.15) if n > 1 else (0.4, 0.4, 0.2, 0.0)))]
                            info["assigned"] = arm if arm in ("a", "b") else ("a", "b")[int(rng.integers(2))]
                            pick = int(info["assigned"] == "b")
                        elif not depth and rng.random() < a.goal_off:
                            arm = "off"
                        elif not depth and source != "past":
                            arm = ("a", "d", "m")[int(rng.choice(3, p=arms))]
                        g_t, j, kg = picks[pick]
                        src = int(rng.choice(subs[pick])) if arm == "swap" else j
                        g_on[i], g_cmd[i], g_id[i], g_dead[i], g_lid[i], g_hit[i], g_don[i], g_gt[i], g_depth[i], g_hold[i] = True, arm != "off", g_seq, t + a.goal_dead, lid[i], -1, j, g_t, depth, 0
                        g_tok[i], g_vw[i] = ring_tok[kg, src], ring_vw[kg, j].float()
                        g_first[i] = g_best[i] = float((vw[i] * g_vw[i]).sum())
                        g_info[i] = info | {"arm": arm}
                        if tape is not None and g_cmd[i]:
                            tape.assign(int(g_seq), g_tok[i].cpu().numpy())
                        g_seq += 1
                        acc["g_start"] += 1

                    for i, (j, g0, depth, arm0) in list(chain.items()):
                        del chain[i]
                        g1 = g0 + carrot(i, j, g0) if a.goal_carrot else min(g0 + int(rng.integers(fw_lo, fw_hi + 1)), t - 1)
                        if g_on[i] or not stored[i] or g1 - g0 < fw_lo or g0 <= t - RL or (ring_lid[np.arange(g0, g1 + 1) % RL, j] != ring_lid[g0 % RL, j]).any() or ring_lid[g0 % RL, j] < 0:
                            continue
                        if float((vw[i] * ring_vw[g1 % RL, j]).sum()) < theta - 0.1:
                            assign(i, [(g1, j, g1 % RL)], "chain", depth, arm0)
                    for i in draw:
                        i, picks, source = int(i), [], "fork"
                        if g_on[i]:
                            continue
                        if match is not None:
                            for g_t, j, kg in ahead(i, torch.nonzero(match[i] >= (a.goal_match or theta)).flatten()):
                                if not picks or ((j, int(ring_lid[kg, j])) != (picks[0][1], int(ring_lid[picks[0][2], picks[0][1]])) and float((ring_vw[kg, j].float() * ring_vw[picks[0][2], picks[0][1]].float()).sum()) < (a.goal_apart or theta - 0.1)):
                                    picks.append((g_t, j, kg))
                                if len(picks) == (2 if a.goal_exam == 2 else 1):
                                    break
                        if not picks and a.goal_exam != 2 and (a.goal_exam == 1 or rng.random() < a.goal_past):
                            source = "past"
                            for la in rng.integers(lag_lo, lag_hi + 1, 2).tolist():
                                kg = (t - la) % RL
                                if (ring_lid[np.arange(t - la, t + 1) % RL, i] == lid[i]).all() and float((vw[i] * ring_vw[kg, i]).sum()) < theta - 0.1 and (not picks or (abs(t - la - picks[0][0]) >= 20 and float((ring_vw[kg, i].float() * ring_vw[picks[0][2], i].float()).sum()) < (a.goal_apart or theta - 0.1))):
                                    picks.append((t - la, i, kg))
                                if not a.goal_exam:
                                    break
                        if len(picks) == (2 if a.goal_exam else 1):
                            assign(i, picks, source)
                    on = np.flatnonzero(g_on & g_cmd)
                    if len(on):
                        idx = torch.as_tensor(on, device=dev)
                        z = net.goal.encode(tok[idx], g_tok[idx], h[idx])
                        res = torch.zeros(n, NA + 1, device=dev)
                        res[idx] = a.goal_gain * net.goal.pad(z).float()
                        if a.goal_steer:
                            res[idx, :STICK] += a.goal_steer * net.goal.steer(z, net.act(h[idx], ef[idx], rs[idx]))
                        if a.goal_plan:
                            res[idx, :STICK] += a.goal_plan * net.flow.plan(tok[idx], g_tok[idx], h[idx], net.act(h[idx], ef[idx], rs[idx])).float()
                        for i in on:
                            if g_info[i]["arm"] == "d":
                                res[i] = 0.0
                        if a.goal_donor:
                            for q, i in enumerate(on):
                                if g_info[i]["source"] == "past" or g_info[i]["arm"] == "m":
                                    continue
                                j, back = int(g_don[i]), np.arange(max(g_gt[i] - fw_hi, t - RL + 1), g_gt[i])
                                back = back[ring_lid[back % RL, j] == ring_lid[g_gt[i] % RL, j]]
                                if not len(back):
                                    continue
                                rows_ = torch.as_tensor(back % RL, device=dev)
                                u = rows_[int((ring_vw[rows_, j].float() @ vw[i].float()).float().argmax())]
                                did = ring_pad[u, j]
                                res[i, did[0]] += a.goal_donor
                                res[i, STICK:NA] += a.goal_donor * (2.0 * (did[1:] > 0).float() - 1.0)
                                g_did[i] = did.cpu().numpy().astype(np.uint8)
                lg = net.act(h, ef, rs, res).float()
            pa, sw = sample(lg, gen, buttons=drawn_buttons)
            fresh = sw.cpu().numpy()
            clock = np.flatnonzero(g_on) if a.goal_hold and a.goal_p > 0 else on[:0]
            if len(clock):
                fresh[clock] = g_hold[clock] <= 0
                g_hold[clock] = np.where(fresh[clock], a.goal_hold - 1, g_hold[clock] - 1)
            hp = np.where(fresh[:, None], pa.cpu().numpy(), prev_pad).astype(np.uint8)
            if stuck.any():
                env.restart(stuck)
                for i in np.flatnonzero(stuck):
                    jsonl(run / "events.jsonl", {"kind": "reset", "body": int(i), "tick": int(t), "why": "lives unreadable"})
            shown = frames.copy() if pain_reader is not None or (archive is not None and t % archive.stride == 0) else None
            env.send(hp[:, :1 + len(buttons)])
            if pain_reader is not None:
                pain_level = pain_reader(shown)
                lost, back = charge(t, pain_level, first, dark)
            sent = env.submitted_sequences() if a.rt and tape is not None else None
            tokens = tok.cpu().numpy() if keep is not None or a.reach_tau > 0 or (tape is not None and a.tok_cap) else None
            if keep is not None:
                keep.add(t, tokens, prev_pad, sc, first, lit, lid)
            gain = reach.step(net, h, lit, tokens)
            for i in np.flatnonzero(gain > 0):
                pay(t, i, a.reach_pay * float(gain[i]), "reach_pay")
            frames = env.recv()
            applied = hp
            if a.rt:
                applied = np.zeros_like(hp)
                applied[:, :1 + len(buttons)] = env.executed_actions()
            received = ~env.dones() & ~stuck
            if a.rt:
                received &= env.live() & ~env.late_actions()
                lat = env.latency_ms()
                delays.update(np.rint(lat[np.isfinite(lat)] * 10).astype(np.int64))
            if tape is not None:
                mu = probs(lg).cpu().numpy().astype(np.float16)
                if sent is not None:
                    received &= (sent >= 0) & (env.applied_sequences() == sent) & (applied == hp).all(1)
                if drawn_buttons < NB:
                    mu[:, STICK + drawn_buttons:NA] = 0
                mu[clock, NA] = fresh[clock]
                oldest = max(0, t - tape.c + 1)
                settled = [min(u, max(0, t + 2 - pain.hold), senses.sense.sure(i, t, max(oldest, start[i])))
                           for i, u in enumerate(counters.settled(t, oldest))]
                tape.fill(t, h.detach().half().cpu().numpy(), applied, mu, fresh & received, lit, lid.astype(np.int32), received, rs_np,
                          tok=tokens if a.tok_cap else None, vw=vw.half().cpu().numpy() if a.tok_cap else None, ga=np.where(g_on & g_cmd, g_id, -1).astype(np.int32), gd=g_did,
                          settled=settled, readings=np.stack((sensed, rd["health"], rd["health_visible"], first), axis=-1), pain_level=pain_level)
            if archive is not None and shown is not None:
                archive.add(t, shown, applied, lives_seen, first)
            telem.add(t, env.telem(), a.reach_pay * gain, at_deep if atlas is not None else np.where(solid, deep, -1.0))
            prev_pad = applied
            if a.goal_p > 0:
                ring_pad[t % RL] = torch.as_tensor(applied.astype(np.int64), device=dev)
            acc["ticks"] += n
            acc["fresh"] += int(fresh.sum())
            t += 1
            now = time.time()
            if pool is not None and now - t_load >= a.pub_every:
                t_load = now
                f = pool / "policy.pt"
                if f.exists() and f.stat().st_mtime_ns != pol_mt:
                    try:
                        modified = f.stat().st_mtime_ns
                        got = torch.load(f, map_location=dev, weights_only=False)
                        if got["trunk"] != signature:
                            raise ValueError("published heads belong to another trunk")
                        own = net.state_dict()
                        heads = {k: expand_buttons(k, v, own[k].shape, weight=True) for k, v in got["heads"].items() if k in own and k.startswith(HEADS)}
                        if any(v.shape != own[k].shape for k, v in heads.items()):
                            raise ValueError("published head shapes differ from the actor")
                        refit = any(k.startswith("reach.") and not torch.equal(own[k], v) for k, v in heads.items())
                        net.load_state_dict(heads, strict=False)
                        if refit:
                            reach.refit(net)
                        pol_mt, pol_up = modified, got["updates"]
                    except Exception as e_:
                        print(json.dumps({"policy_load_failed": repr(e_)}), flush=True)
            if a.lineage and now - t_save >= a.save_every * 60:
                t_save = now
                print(json.dumps({"t": t, "lineage_stars": merge_saves([a.lineage] + sorted(sims.glob(f"sim*/{SAVE}")), a.lineage)}), flush=True)
            if now - t_log >= a.log_every:
                row = {"tick": t, "minutes": round((now - t_wall) / 60, 2), "body_hours": round(t * n / 36000, 3), "steps_per_s": round(acc["ticks"] / (now - t_log), 1),
                       "updates": pol_up, "deaths": acc["deaths"], "coins": acc["coins"], "stars": acc["stars"], "pain": acc["pain"],
                       "pay": {k: round(acc[k], 3) for k in ("reach_pay", "deep_pay", "coin_pay", "star_pay", "death_pay", "pain_pay")},
                       "atlas": {k[3:]: round(acc[k], 1) for k in sorted(acc) if k.startswith("at_")},
                       "reach_now": round(float(reach.best.mean()), 2), "reach_life_best": round(float(np.maximum(best, reach.best).max()), 2),
                       "goals": {k[2:]: acc[k] for k in sorted(acc) if k.startswith("g_")}}
                if a.rt and delays:
                    ms = np.array(sorted(delays), np.int64)
                    cum = np.cumsum([delays[k] for k in ms])
                    row["frame_to_pad_ms"] = {q: float(ms[np.searchsorted(cum, p * cum[-1])] / 10) for q, p in (("p50", .5), ("p95", .95))}
                jsonl(run / "log.jsonl", row)
                print(json.dumps(row), flush=True)
                acc, t_log = collections.Counter(), now
    finally:
        for i in np.flatnonzero(g_on):
            jsonl(run / "events.jsonl", g_info[i] | {"end": int(min(t - 1, g_dead[i])), "why": "shutdown", "hit": int(g_hit[i])})
        telem.flush()
        if archive is not None:
            archive.close()
        if a.lineage:
            try:
                print(json.dumps({"lineage_stars": merge_saves([a.lineage] + sorted(sims.glob(f"sim*/{SAVE}")), a.lineage)}), flush=True)
            except Exception as e_:
                print(json.dumps({"save_failed": repr(e_)}), flush=True)
        out = {"ticks": t, "body_hours": round(t * n / 36000, 4), "wall_seconds": round(time.time() - t_wall, 2), "pay": dict(total_pay),
               "screen_returns": {"id": trial_id, "progress": screen_returns[:, 0].tolist(), "objectives": screen_returns[:, 1].tolist(), "policy": return_policy, "sensors": return_sensors, "checkpoint": str(Path(a.ckpt).resolve())}}
        if any(counters.pending):
            out["unconfirmed_objectives"] = [{"body": i, "at": int(at), "count": int(v)} for i, pending in enumerate(counters.pending) for v, at in pending]
        if tape is not None:
            out["tape"] = tape.path
        if a.rt:
            out["latency_samples"] = sum(delays.values())
            out["rt"] = env.deadline_stats()
        if delays:
            ms = np.array(sorted(delays), np.int64)
            cum = np.cumsum([delays[k] for k in ms])
            out["frame_to_pad_ms"] = {q: float(ms[np.searchsorted(cum, p * cum[-1])] / 10) for q, p in (("p50", .5), ("p95", .95), ("p99", .99))}
        env.close()
        if keep is not None:
            keep.close()
        json.dump(out, open(run / "meta.json", "w"), indent=1)


def learn(a):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    torch.manual_seed(a.seed)
    run, pool = Path(a.run), Path(a.pool)
    run.mkdir(parents=True, exist_ok=True)
    pool.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    net, s0, missing = load_net(a.ckpt, dev)
    lam = float(s0.get("reach_lam", 1.0))
    if a.executed_credit is None:
        a.executed_credit = s0.get("executed_credit", False)
    if any(k.startswith("reach.") for k in missing) or a.reach_reset:
        lam = load_reach(net, a.reach_init)
    trunk = trunk_hash(net)
    prior = copy.deepcopy(net).eval().requires_grad_(False)
    anchor = {k: v for k, v in prior.state_dict().items() if k.startswith(POLICY)}
    reward = recipe(a)
    same_reward = s0.get("recipe") == reward
    saved_bootstrap = s0.get("policy_bootstrap")
    if a.adaptive_bootstrap is None:
        a.adaptive_bootstrap = saved_bootstrap is not None
    bootstrap, panel, panel_rows = None, None, -1
    if a.adaptive_bootstrap:
        bootstrap = dict(method="settled_affine_v1", gamma=a.gamma, slope=1.0, intercept=0.0, ordinary_updates=0)
        if saved_bootstrap is not None:
            if saved_bootstrap["method"] != bootstrap["method"]:
                raise ValueError("unknown saved policy bootstrap")
            if same_reward and saved_bootstrap["gamma"] == a.gamma and np.isfinite([saved_bootstrap["slope"], saved_bootstrap["intercept"]]).all():
                bootstrap.update(saved_bootstrap)
    if same_reward and "policy_prior" in s0:
        if anchor.keys() != s0["policy_prior"].keys():
            raise ValueError("incomplete saved policy prior")
        prior.load_state_dict({k: expand_buttons(k, v, anchor[k].shape, weight=True) for k, v in s0["policy_prior"].items()}, strict=False)
    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(HEADS))
    groups = [[p for name, p in net.named_parameters() if name.startswith(pre)] for pre in (POLICY, ("v.", "rs_v."), ("reach.",))]
    opt = torch.optim.Adam([{"params": groups[0], "lr": a.lr}, {"params": groups[1], "lr": a.vlr}, {"params": groups[2], "lr": a.reach_lr}], eps=1e-6)
    resumed = "learn_opt" in s0 and same_reward
    if resumed:
        try:
            load_adam(opt, s0["learn_opt"], net)
        except ValueError as e_:
            resumed = False
            jsonl(run / "learn.jsonl", {"fresh_optimizer": repr(e_)})
        for group, lr in zip(opt.param_groups, (a.lr, a.vlr, a.reach_lr), strict=True):
            group["lr"] = lr
    if a.fresh_v and not same_reward:
        with torch.no_grad():
            for p in net.v[-1].parameters():
                p.zero_()
    scale = float(s0.get("scale", 1.0)) if "learn_opt" in s0 else 1.0
    adv_sd = float(s0.get("adv_sd", 0.0)) or None
    th, rng = TwoHot().to(dev), np.random.default_rng([a.seed, 29])
    P, T, B = EFF, a.T, a.bs
    vault = Vault(a.vault)
    source_vault = Path(s0["vault"]) if s0.get("vault") else None
    if source_vault is not None and not source_vault.is_file():
        source_vault = Path(a.ckpt).parent / source_vault.name
        if not source_vault.is_file():
            jsonl(run / "learn.jsonl", {"missing_vault": s0["vault"]})
    if source_vault is not None and source_vault.is_file():
        for score, life in torch.load(source_vault, weights_only=False):
            if not same_reward:
                if "event" not in life or not life["won"][-1]:
                    continue
                life["rew"] = (life["won"] != 0).astype(np.float32) * a.star_pay
                life["ret"] = returns(life["rew"], life["cut"], life["lid"], a.gamma, life["ok"])
                score = float(life["ret"].max()) + 100.0
            if "won" not in life:
                life["won"] = (a.star_pay > 0) & (life["rew"] >= 0.5 * a.star_pay)
            for k in TAPE.keys() - life.keys():
                shape, dtype = TAPE[k]
                life[k] = np.full((len(life["h"]),) + shape, {"ga": -1, "gd": 255, "mu": np.nan}.get(k, 0), dtype)
            if "event" not in life and life["won"].any():
                for at in np.flatnonzero(life["won"]):
                    clip = {k: v[:at + 1] for k, v in life.items()}
                    clip["ok"] = clip["ok"].copy()
                    clip["ok"][:EFF] = False
                    clip["ret"] = returns(clip["rew"], clip["cut"], clip["lid"], a.gamma, clip["ok"])
                    vault.offer(float(clip["ret"].max()) + 100.0, clip | {"event": None}, at)
            else:
                vault.offer(score, life, int(np.argmax(life["ret"])))
    tapes = {}
    progress = s0.get("tape_progress", {}) if same_reward else {}
    credit = float(s0.get("replay_credit", 0.0)) if same_reward else 0.0
    settled_rows = int(s0.get("settled_rows", 0))
    episode_credit = episode_history(s0)
    updates, base = 0, int(s0.get("rl_updates", 0))
    theta = a.goal_theta or float(s0.get("theta", 0.85))
    if a.flow_init:
        flow = torch.load(a.flow_init, map_location=dev, weights_only=False)["net"]
        net.flow.load_state_dict({k: expand_buttons("flow." + k, v, net.flow.state_dict()[k].shape) for k, v in flow.items()})
    gparams = [p for name, p in net.named_parameters() if name.startswith(("goal.", "flow."))]
    gopt = torch.optim.Adam(gparams, lr=a.goal_lr, eps=1e-6)
    if "goal_opt" in s0:
        try:
            load_adam(gopt, s0["goal_opt"], net)
        except ValueError as e_:
            jsonl(run / "learn.jsonl", {"fresh_goal_optimizer": repr(e_)})
        gopt.param_groups[0]["lr"] = a.goal_lr
    gacc, gcnt, gupdates, gsd = collections.Counter(), 0, int(s0.get("goal_updates", 0)), 0.0
    if a.goal_fresh_v:
        with torch.no_grad():
            for p_ in net.goal.value[-1].parameters():
                p_.zero_()

    def goal_step(live):
        nonlocal gcnt, gupdates, gsd
        gb = goal_pairs(live, rng, a.goal_bs, theta, a.lag)
        if gb is None:
            return False
        gb = {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in gb.items()}
        with torch.autocast("cuda", torch.bfloat16):
            loss, st = goal_loss(net, gb, a.goal_beta)
        gw = (goal_decisions(live, rng, a.goal_rl, a.goal_T, a.goal_hold, a.lag, a.goal_gamma) if a.goal_hold else goal_windows(live, rng, a.goal_rl, a.goal_T, a.lag)) if a.goal_rl else None
        if gw is not None:
            gw = {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in gw.items()}
            with torch.autocast("cuda", torch.bfloat16):
                l2, st2 = goal_rl_loss(net, gw, a.goal_gamma ** max(a.goal_hold, 1), gain=a.goal_gain, steer=a.goal_steer, shrink=a.goal_shrink, shape=a.goal_shape, adv_sd=gsd, plan=a.goal_plan, donor=a.goal_donor)
            loss, st = loss + a.goal_rl_w * l2, st | st2
            gsd = st2["gr_adv"] if not gsd else 0.99 * gsd + 0.01 * st2["gr_adv"]
        fb = flow_pairs(live, rng, 192, a.goal_hold) if a.goal_hold else None
        if fb is not None:
            fb = {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in fb.items()}
            with torch.autocast("cuda", torch.bfloat16):
                l3, st3 = flow_loss(net, fb)
            loss, st = loss + l3, st | st3
        if not torch.isfinite(loss):
            gopt.zero_grad(set_to_none=True)
            return False
        gopt.zero_grad(set_to_none=True)
        loss.backward()
        st["g_goal"] = float(torch.nn.utils.clip_grad_norm_(gparams, 1.0))
        gopt.step()
        for k, v in st.items():
            gacc[k] += v
        gacc["rl_batches"] += gw is not None
        gcnt, gupdates = gcnt + 1, gupdates + 1
        return True
    json.dump(vars(a) | {"trunk": trunk, "resumed": resumed, "reward": reward}, open(run / "config.json", "w"), indent=1)

    def pub():
        if a.no_pub:
            return
        publish({"heads": {k: v.detach().cpu() for k, v in net.state_dict().items() if k.startswith(HEADS)}, "updates": base + updates, "trunk": trunk}, pool / "policy.pt")

    drained = False

    def save(final=False):
        k = base + updates
        vf = run / f"vault_u{k}.pt"
        publish(vault.lives, vf)
        publish({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "rl_updates": k, "learn_opt": opt.state_dict(), "scale": scale, "adv_sd": adv_sd or 0.0, "reach_lam": lam,
                 "tape_progress": progress, "replay_credit": credit, "settled_rows": settled_rows, "learner_wall_seconds": s0.get("learner_wall_seconds", 0.0) + time.time() - t0,
                 "recipe": reward, "policy_prior": anchor, "vault": str(vf.resolve()), "theta": theta, "goal_opt": gopt.state_dict(), "goal_updates": gupdates, "executed_credit": a.executed_credit, "shuffle_credit": a.shuffle_credit,
                 **({"policy_bootstrap": bootstrap} if bootstrap is not None else {}), **({"episode_credit": episode_credit} if episode_credit else {}),
                 **({"drained": drained} if final and a.drain else {})}, run / ("net.pt" if final else f"net_u{k}_g{gupdates}.pt"))

    pub()
    t0 = t_pub = t_log = t_keep = time.time()
    t_scan = t0 - 20
    acc, cnt = collections.Counter(), 0
    while not (run / "STOP").exists() and not (a.minutes and time.time() - t0 >= a.minutes * 60):
        recent = []
        if time.time() - t_scan >= 20:
            t_scan = time.time()
            for m in sorted(pool.glob("*/meta.json")):
                name = m.parent.name
                if name in tapes:
                    continue
                tp = Tape(str(m.parent))
                if tp.meta.get("trunk") != trunk or tp.meta.get("reward") != reward or (not a.legacy_boot and not tp.meta.get("session_counters")):
                    jsonl(run / "learn.jsonl", {"skipped_tape": name, "meta": tp.meta})
                    tapes[name] = None
                    continue
                tapes[name] = tp
                if tp.key not in progress:
                    oldest = np.full(tp.n, max(0, tp.t - tp.c + 1), np.int64)
                    progress[tp.key] = [oldest.copy(), np.full(tp.n, -1, np.int64), np.full(tp.n, -1, np.int64), oldest]
            for name, tp in tapes.items():
                if tp is None:
                    continue
                s_, st_, lid0, seen = progress[tp.key]
                hi = tp.ready(0 if len(tp.head) > 1 else a.lag)
                oldest = max(0, tp.t - tp.c + 1)
                stale = s_ < oldest
                s_[stale], st_[stale], lid0[stale] = oldest, -1, -1
                for b in np.flatnonzero(hi > s_):
                    rows = np.arange(s_[b], hi[b])
                    L = tp.lid[rows % tp.c, b]
                    for at in rows[tp.awards(rows, b, a.star_pay)]:
                        event = vault.record(tp, b, oldest, at, a.gamma, a.star_pay, award=True)
                        if event:
                            recent.append(event)
                            jsonl(run / "vault.jsonl", {"tape": name, "body": int(b), "objective": int(at)})
                    for c_ in np.flatnonzero(np.diff(np.r_[lid0[b], L]) != 0):
                        lo, end_row = max(st_[b], tp.t - tp.c + 1), rows[c_] - 1
                        if st_[b] >= 0 and end_row - lo >= P + T:
                            if vault.record(tp, b, lo, end_row, a.gamma, a.star_pay):
                                jsonl(run / "vault.jsonl", {"tape": name, "body": int(b), "start": int(lo), "end": int(end_row)})
                        st_[b] = rows[c_]
                    s_[b], lid0[b] = hi[b], L[-1]
                hi = tp.ready(a.lag)
                added = int(np.maximum(0, hi - np.maximum(oldest, seen)).sum())
                settled_rows += added
                credit += added * a.ratio
                np.maximum(hi, seen, out=seen)
        live = [tp for tp in tapes.values() if tp is not None]
        gdid = goal_step(live) if a.goal_bs and live else False
        bt = tape_windows(live, rng, B, T, P, a.lag) if live and credit >= B * T and (a.lr > 0 or a.vlr > 0) else None
        rehearse = bt is not None or recent and (a.lr > 0 or a.vlr > 0)
        vb = vault.windows(rng, max(1, B // 4, min(len(recent), vault.k)), T, P, recent) if a.sil > 0 and rehearse else None
        if bt is not None or vb is not None:
            total, st = 0.0, {}
            if bt is not None:
                if bootstrap is not None and bootstrap["ordinary_updates"] % 32 == 0:
                    if panel_rows != settled_rows:
                        panel, panel_rows = bootstrap_panel(live, a.gamma, a.lag), settled_rows
                    if panel is not None:
                        fit = fit_bootstrap(net, th, panel)
                        if fit is not None:
                            bootstrap["slope"], bootstrap["intercept"] = fit
                            jsonl(run / "learn.jsonl", {"policy_bootstrap": bootstrap, "samples": len(panel[2])})
                bt = {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in bt.items()}
                loss, st, vs, valid = rl_loss(net, prior, th, bt, P, a.gamma, a.lam, scale, a.ent, a.kl, adv_sd or 1.0, executed_credit=a.executed_credit, shuffle=a.shuffle_credit, bootstrap=bootstrap)
                b_sd = st["adv_sd_batch"]
                if b_sd > 0:
                    adv_sd = b_sd if adv_sd is None else 0.99 * adv_sd + 0.01 * b_sd
                total = loss
                if a.reach_lr:
                    r_loss, viol, st_r = reach_loss(net, bt, lam)
                    total, st = total + r_loss, st | st_r
            if vb is not None:
                vb = {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in vb.items()}
                l_sil, s_sil = sil_loss(net, th, vb, P, scale, executed_credit=a.executed_credit, shuffle=a.shuffle_credit)
                total = total + a.sil * l_sil
                if a.reach_lr and bt is not None and vb["lit"].any():
                    total = total + 0.25 * reach_loss(net, vb, lam)[0]
                st |= s_sil
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(total):
                acc["skipped"] += 1
            else:
                total.backward()
                g = [float(torch.nn.utils.clip_grad_norm_(grp, c)) for grp, c in zip(groups, (a.clip, a.clip, 10.0))]
                opt.step()
                if bt is not None:
                    if a.reach_lr:
                        lam = max(0.0, lam + a.reach_eta * (viol - 0.01))
                    credit -= B * T
                    if bootstrap is not None:
                        bootstrap["ordinary_updates"] += 1
                updates += 1
                cnt += 1
                if bt is not None and valid.any():
                    q = torch.quantile(vs[valid].float(), torch.tensor([0.05, 0.95], device=dev))
                    scale = max(1.0, 0.99 * scale + 0.01 * float(q[1] - q[0]))
                for k, v in (st | {"g_pi": g[0], "g_v": g[1], "g_reach": g[2]}).items():
                    acc[k] += v
        elif a.drain:
            drained = True
            break
        elif not gdid:
            time.sleep(0.2)
        now = time.time()
        if now - t_pub >= a.pub_every:
            pub()
            t_pub = now
        if now - t_keep >= a.keep_min * 60:
            save()
            t_keep = now
        if now - t_log >= a.log_every:
            row = {"minutes": round((now - t0) / 60, 2), "updates": base + updates, "updates_per_s": round(cnt / (now - t_log), 2), "goal_updates": gupdates, "goal_per_s": round(gcnt / (now - t_log), 2),
                   "scale": round(scale, 3), "adv_sd": round(adv_sd or 0.0, 5), "lam": round(lam, 2), "tapes": len(live), "settled_rows": settled_rows, "replay_credit": credit, "vault": len(vault.lives),
                   "vault_top": [round(s, 2) for s, _ in vault.lives[:5]]} | {k: round(v / max(cnt, 1), 5) for k, v in acc.items()} | {k: round(v / max(gcnt, 1), 5) for k, v in gacc.items()}
            if a.goal_bs and live:
                gb = goal_pairs(live, rng, a.goal_bs, theta, a.lag)
                if gb is not None:
                    with torch.autocast("cuda", torch.bfloat16):
                        row["goal_check"] = {k: round(v, 4) for k, v in goal_gain(net, {k: torch.as_tensor(v).to(dev) for k, v in gb.items()}).items()}
            jsonl(run / "learn.jsonl", row)
            print(json.dumps(row), flush=True)
            acc, cnt, t_log, gacc, gcnt = collections.Counter(), 0, now, collections.Counter(), 0
    pub()
    save(final=True)


def args(argv=None):
    ap = argparse.ArgumentParser(description="One: a frozen DINO trunk, a policy and critic learned online from the agent's own play, paid by game outcomes and by reach (getting further, in learned steps, than before in this life)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--learn", type=int, default=0, help="1: the learner process that reads the actors' tapes in --pool and publishes heads there")
    ap.add_argument("--drain", action="store_true", help="finish once the available settled replay has no further ordinary or rehearsal update")
    ap.add_argument("--pool", default="", help="folder of actor tapes and the published heads (put it in /dev/shm)")
    ap.add_argument("--reach-init", default="", help="reach weights for a checkpoint that has none (runs/lab/One-explore/20261118/psi_init.pt)")
    ap.add_argument("--reach-reset", type=int, default=0, help="learner: replace the checkpoint's reach head with --reach-init")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--pub-every", type=float, default=30.0)
    ap.add_argument("--coin-pay", type=float, default=0.1)
    ap.add_argument("--star-pay", type=float, default=50.0)
    ap.add_argument("--death-cost", type=float, default=1.0)
    ap.add_argument("--pain-cost", type=float, default=0.2)
    ap.add_argument("--deep-pay", type=float, default=0.0, help="pay per hop of depth on the place memory beyond the deepest this life has been, counted from its first read (needs --atlas 1)")
    ap.add_argument("--atlas", type=int, default=0, help="1: keep the fleet's memory of places in the pool and read every body's depth on it")
    ap.add_argument("--atlas-cap", type=int, default=1 << 20, help="views the place memory holds")
    ap.add_argument("--reach-pay", type=float, default=0.02, help="pay per learned step of reach beyond the life's best so far")
    ap.add_argument("--goal-theta", type=float, default=0.0, help="view cosine that counts as having reached a goal view (0: the checkpoint's, else 0.85)")
    ap.add_argument("--goal-gain", type=float, default=1.0, help="how many times the goal's residual is added to the plain pad logits")
    ap.add_argument("--goal-plan", type=float, default=0.0, help="weight on the stick logits of the plan: how well each held stick's predicted shift of the view closes the gap to the goal view")
    ap.add_argument("--goal-steer", type=float, default=0.0, help="weight on the stick logits of how much sooner the goal is reached holding each stick (log2 of ticks, against the plain policy's average)")
    g = ap.add_argument_group("actor")
    g.add_argument("--envs", type=int, default=32)
    g.add_argument("--gpus", default="0")
    g.add_argument("--hours", type=float, default=0.0, help="body-hours")
    g.add_argument("--frozen", type=int, default=0, help="1: an exam with fixed weights from the checkpoint")
    g.add_argument("--record-tape", action="store_true", help="retain the observed states, applied controls and outcomes in the run's tapes directory with fixed weights")
    g.add_argument("--rt", type=int, default=0, help="1: real-time fleet at 10 Hz")
    g.add_argument("--legacy-boot", action="store_true", help="reproduce the historical scripted start and random prefix")
    g.add_argument("--stuck", type=int, help="restart after this many unreadable lives counts (default: 0 from power-on, 250 with legacy boot)")
    g.add_argument("--restart-every", type=float, default=0.0, help="minutes between scheduled game restarts (0: none)")
    g.add_argument("--lineage", default="", help="save file whose stars every game starts with; new stars are merged back")
    g.add_argument("--save-every", type=float, default=15.0)
    g.add_argument("--reader", default=str(CORE / "senses" / "reader.pt"))
    g.add_argument("--pain-reader", default="", help="learned screen meter weights for the damage reward")
    g.add_argument("--tape-cap", type=int, default=16384)
    g.add_argument("--archive", type=int, default=1)
    g.add_argument("--archive-stride", type=int, default=10)
    g.add_argument("--reach-gap", type=int, default=0, help="dark ticks that start a new reach segment (0: one segment per life)")
    g.add_argument("--reach-tau", type=float, default=0.0, help="pay a new place, one more than tau reach steps from every place of this life, instead of distance from the life's start")
    g.add_argument("--reach-sub", type=float, default=0.0, help="subtract this from the rarity scale (1: places no rarer than typical pay nothing)")
    g.add_argument("--reach-rare", type=int, default=0, help="size of the lifelong archive of reach states that scales pay by rarity (0: off)")
    g.add_argument("--keep-ticks", type=int, default=3000, help="frame tokens kept per body; a life that sets a reach record or takes a star is written to kept/")
    g.add_argument("--tok-cap", type=int, default=0, help="ticks of frame tokens per body on the tape, for the goal learner (0: none)")
    g.add_argument("--goal-p", type=float, default=0.0, help="chance per tick that a body with no goal is handed one of its own earlier views to get back to")
    g.add_argument("--goal-lag", default="30,100", help="how many ticks back the goal view is taken from")
    g.add_argument("--goal-dead", type=int, default=100, help="ticks a body has to reach its goal")
    g.add_argument("--goal-exam", type=int, default=0, help="two goals are drawn and one is commanded at random (arms a, b, off, swap): 1 two of the body's own earlier views, 2 two stored continuations from a matching start")
    g.add_argument("--goal-ring", type=int, default=3000, help="ticks of every body's frames an actor keeps to draw goals from")
    g.add_argument("--goal-ahead", default="20,60", help="how many ticks after a matching stored frame the goal view is taken from")
    g.add_argument("--goal-past", type=float, default=0.3, help="chance of an own earlier view as the goal when no stored frame matches")
    g.add_argument("--goal-arms", default="1,0,0", help="shares of commanded forks that get everything (a), only the stored life's own pads (d), only the goal module and the plan (m); a chain keeps its fork's arm")
    g.add_argument("--goal-off", type=float, default=0.2, help="share of practice goals that are drawn and watched but not commanded (the uncommanded arrival rate)")
    g.add_argument("--goal-hold", type=int, default=0, help="a commanded body draws a pad every this many ticks and holds it between (0: the policy's own switch)")
    g.add_argument("--goal-deep", type=int, default=0, help="1: a stored frame that another body's frame resembles carries its depth, the count of such frames on the shortest stored way from power-on, and the stored life that goes deepest is preferred")
    g.add_argument("--goal-area", type=float, default=0.80, help="view cosine at which a stored frame of another body counts as the same area (it recognises a second visit within about 1,000 units)")
    g.add_argument("--goal-recover", type=int, default=0, help="after a missed goal, look this many ticks either side of it on the same stored life for the frame most like the body's view and carry on from there (0: drop the life)")
    g.add_argument("--goal-donor", type=float, default=0.0, help="weight on the pad logits of the pad the stored life used at its frame most like the body's view")
    g.add_argument("--goal-overlap", type=float, default=0.55, help="with --goal-carrot, the goal is the furthest view ahead that is still at least this alike")
    g.add_argument("--goal-carrot", type=int, default=0, help="1: the goal on a stored life is its nearest view ahead (within --goal-ahead) that does not yet look like the body's own")
    g.add_argument("--goal-chain", type=int, default=1, help="1: a body that reaches a stored life's view is handed that life's next view")
    g.add_argument("--goal-new", type=int, default=3, help="a stored frame is a new place when fewer than this many stored frames of other lives match it")
    g.add_argument("--goal-lead", type=float, default=0.7, help="chance of preferring a stored life that goes on to a new place")
    g.add_argument("--goal-propose", default="", help="a fitted proposer (couch/agent/propose.py) that picks which stored continuation to command")
    g.add_argument("--goal-far", type=int, default=600, help="how many ticks ahead on a stored life a new place is looked for")
    g.add_argument("--goal-apart", type=float, default=0.0, help="in an exam, the two goal views must be less alike than this (0: the arrival threshold less 0.1)")
    g.add_argument("--goal-match", type=float, default=0.0, help="view cosine at which a stored frame counts as a matching start (0: the arrival threshold)")
    g.add_argument("--goal-place", type=float, default=0.75, help="view cosine at which two frames count as the same place when new places are counted")
    g = ap.add_argument_group("learner")
    g.add_argument("--T", type=int, default=80)
    g.add_argument("--bs", type=int, default=96)
    g.add_argument("--lag", type=int, default=400)
    g.add_argument("--ratio", type=float, default=4.0)
    g.add_argument("--lr", type=float, default=5e-5)
    g.add_argument("--vlr", type=float, default=3e-4)
    g.add_argument("--reach-lr", type=float, default=1e-4)
    g.add_argument("--reach-eta", type=float, default=1.0)
    g.add_argument("--gamma", type=float, default=0.995)
    g.add_argument("--lam", type=float, default=0.95)
    g.add_argument("--ent", type=float, default=3e-3)
    g.add_argument("--kl", type=float, default=0.02)
    g.add_argument("--sil", type=float, default=0.5)
    g.add_argument("--executed-credit", type=int, choices=(0, 1), help="use the total probability of a repeated executed pad for policy credit (default: checkpoint setting)")
    g.add_argument("--adaptive-bootstrap", type=int, choices=(0, 1), help="calibrate the ordinary actor's value bootstrap on settled returns (default: checkpoint setting)")
    g.add_argument("--shuffle-credit", action="store_true", help="control that permutes credit across valid policy decisions in each training batch")
    g.add_argument("--vault", type=int, default=32)
    g.add_argument("--clip", type=float, default=1.0)
    g.add_argument("--fresh-v", type=int, default=0)
    g.add_argument("--keep-min", type=float, default=30.0)
    g.add_argument("--goal-lr", type=float, default=3e-4)
    g.add_argument("--goal-bs", type=int, default=0, help="hindsight pairs per goal update (0: the goal module does not learn)")
    g.add_argument("--goal-beta", type=float, default=1.0)
    g.add_argument("--goal-shape", type=float, default=0.0, help="weight of the drop in the time head's forecast as potential-based shaping of the arrival pay")
    g.add_argument("--goal-shrink", type=float, default=0.2, help="pull of every stick's advantage toward zero, so sticks that were not tried do not steer")
    g.add_argument("--goal-rl", type=int, default=32, help="windows of assigned-goal attempts per goal update (0: none)")
    g.add_argument("--goal-rl-w", type=float, default=1.0)
    g.add_argument("--goal-T", type=int, default=24)
    g.add_argument("--goal-gamma", type=float, default=0.98)
    g.add_argument("--goal-fresh-v", type=int, default=0, help="1: the goal value head starts from zero (after a change of its readout or of the shaping)")
    g.add_argument("--flow-init", default="", help="weights of the view-shift model fitted offline")
    g.add_argument("--no-pub", type=int, default=0, help="1: a learner that reads the pool's tapes and publishes nothing to its actors")
    a = ap.parse_args(argv)
    if a.stuck is None:
        a.stuck = 250 if a.legacy_boot else 0
    return a


if __name__ == "__main__":
    a = args()
    learn(a) if a.learn else play(a)
