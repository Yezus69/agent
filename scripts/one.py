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
from couch.agent.goals import GoalState
from couch.agent.cue import CueState
from couch.agent.one import (BRAIN, EFF, EYES, GRID, HEADS, K, NA, NB, NMEM, NSC, OBJECTIVE_SC, POLICY, SCREEN_FIELDS, STICK, TAPE, Cache, Health, Pain, Reach, Tape, TwoHot, bootstrap_panel, brain, first_windows, fit_bootstrap,
                             mem_tick, wm_feat, wm_input, wm_loss, Vault, episode_history, expand_buttons, load_adam, load_net, probs, publish, reach_loss, returns, rl_loss, sample, sil_loss, step, tape_windows, trunk_hash, weights_hash)

CORE = Path("/home/yezus/agent/runs/core")
BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START", "R")
NOPAD = np.array([12] + [0] * NB, np.uint8)
PERIOD = 3600.0


def jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def recipe(a, pain_weights=None):
    reward = {"coin": a.coin_pay, "star": a.star_pay, "death": a.death_cost, "pain": a.pain_cost, "reach": a.reach_pay, "tau": a.reach_tau, "rare": a.reach_rare, "sub": a.reach_sub, "gap": a.reach_gap} | ({"cell_view": 1} if a.reach_tau > 0 else {}) | ({"visual_surprise_v2": a.cur_pay} if a.cur_pay else {})
    if a.pain_reader:
        reward["pain_reader"] = hashlib.sha256(Path(a.pain_reader).read_bytes() if pain_weights is None else pain_weights).hexdigest()
    return reward


def task_rewards(net, a):
    if a.objective_first:
        net.set_objective_prices((a.star_pay, a.coin_pay))
    if net.objective_first:
        a.objective_first = True
        a.star_pay, a.coin_pay = net.objective_prices
        a.death_cost = a.pain_cost = a.cur_pay = a.reach_pay = 0.0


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
        h, e = step(net, Cache(net, n, dev), tok, pad, torch.zeros(n, NSC, device=dev, dtype=torch.float16), torch.ones(n, device=dev, dtype=torch.bool))
        h, _ = mem_tick(net, h, torch.zeros(n, NMEM, device=dev))
        logits = net.act(h, torch.zeros(n, EFF * NB, device=dev), torch.zeros(n, 2, device=dev, dtype=torch.float16))
    gen = torch.Generator(device=dev)
    task = None
    if net.cfg.get("cue"):
        task = CueState(n, dev).tick(net.goals.cue, e, np.ones(n, bool))
        h = net.with_task(h, task)
        logits = net.act(h.float(), torch.zeros(n, EFF * NB, device=dev), torch.zeros(n, 2, device=dev))
    if net.goals is not None:
        logits = logits + GoalState(net.goals, n, dev).tick(h, e, np.ones(n, bool), gen, base=logits,
                                                           previous_pad=pad, lit=~dark, tokens=tok, frame_hw=frame_hw)
    if task is not None:
        logits = net.goals.cue.tilt(logits, pad, task[:, 16:18], e)
    sample(logits.float(), gen)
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
        sc[:, 4], sc[:, OBJECTIVE_SC] = np.clip(counters.coin_ref, 0, 100) / 100.0, np.clip(counters.star_ref, 0, 120) / 120.0
        sc[:, 6] = np.clip(t - self.t_restart, 0, PERIOD) / PERIOD
        sc[:, 7] = np.clip(t - np.asarray(start), 0, PERIOD) / PERIOD
        return sc


class Telem:
    def __init__(self, run):
        self.dir, self.rows, self.k0 = Path(run) / "telem", [], 0
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, tel, reach=None):
        if not self.rows:
            self.k0 = t
        row = dict(level=tel["level"].astype(np.int16), pos=np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32), health=tel["health"].astype(np.int16),
                   action=tel["action"].astype(np.uint32), stars=tel["stars"].astype(np.int16))
        if "cam_yaw" in (tel.keys() if isinstance(tel, dict) else tel.dtype.names):
            row["cam_yaw"] = tel["cam_yaw"].astype(np.int16)
        if reach is not None:
            row["reach"] = reach.astype(np.float16)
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
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    net, s0, missing = load_net(a.ckpt, "cpu")
    coach = None
    if a.coach or a.coach_proposal:
        if a.frozen or not a.pool or not net.cfg.get("patch_query"):
            raise ValueError("a visual coach is only supported in a training fleet with learned task-conditioned patch queries")
        from couch.agent.coach import VisualCoach
        model, support = a.coach_proposal if a.coach_proposal else (None, None)
        coach = VisualCoach(a.coach, dev, model, support)
    task_rewards(net, a)
    start_updates = int(s0.get("rl_updates", 0))
    old_pad = a.frozen and a.legacy_boot and s0["net"]["pi.2.bias"].numel() == STICK + 7
    del s0
    if any(k.startswith("reach.") for k in missing):
        if not a.reach_init:
            raise SystemExit(f"{a.ckpt} has no reach head; pass --reach-init")
        load_reach(net, a.reach_init)
    signature, eyes = trunk_hash(net), weights_hash(net.state_dict(), EYES)[:12]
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
                    meta={"trunk": signature, "eyes": eyes, "brain": True, "goals": net.goals is not None, "aim": bool(net.cfg.get("aim")), "cue": bool(net.cfg.get("cue")), "patch_query": bool(net.cfg.get("patch_query")), "reward": reward, "session_counters": True, "record_high_objectives": True, "fixed_weights": pool is None, "screen_fields": fields})
    trial_id = tape.key if tape is not None else os.urandom(16).hex()
    sims = run / "sims"
    prefix = (30, 100) if a.legacy_boot else None
    buttons, drawn_buttons = (BUTTONS[:8], 7) if old_pad else (BUTTONS, NB)
    if a.lineage:
        print(json.dumps({"lineage_stars": [merge_saves([a.lineage, sims / f"sim{i}" / SAVE], sims / f"sim{i}" / SAVE) for i in range(n)]}), flush=True)
    saves = (sims / f"sim{i}" / SAVE for i in range(n))
    starts = [hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None for path in saves]
    json.dump(vars(a) | {"trunk": signature, "start_rl_updates": start_updates, "reward": reward, "record_high_objectives": True,
                        "trial_id": trial_id, "starting_saves": starts}, open(run / "config.json", "w"), indent=1)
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
    if a.rt and a.frozen:
        warm_player(net, senses, health, env.frame_hw, dev)
    pain, counters, scal, reach = Pain(n), Ledger(n), Scalars(n), Reach(n, dev, cap=36000 if pool is not None and not a.reach_tau else 0, gap=a.reach_gap, rare=a.reach_rare, tau=a.reach_tau, sub=a.reach_sub)
    telem, archive = Telem(run), Archive(run, size=a.archive_width, stride=a.archive_stride) if a.archive else None
    keep = Keep(run, n, a.keep_ticks) if a.keep_ticks else None
    cache = Cache(net, n, dev)
    mem = torch.zeros(n, NMEM, device=dev)
    lid, start = np.arange(n, dtype=np.int64) * 0, np.zeros(n, np.int64)
    paid, coins, best = np.zeros(n), np.zeros(n, np.int64), np.zeros(n)
    prev_pad, hist, blind = np.tile(NOPAD, (n, 1)), np.zeros((n, EFF, NB), np.float32), np.zeros(n, np.int64)
    acc = collections.Counter()
    total_pay = collections.Counter()
    screen_returns = np.zeros((n, 2), np.int64)
    stop = lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60) or (run / "STOP").exists()
    t, t_wall = 0, time.time()
    t_log = t_load = t_save = t_wall
    pol_mt, pol_up, delays = 0, start_updates, collections.Counter()
    recent_e = collections.deque(maxlen=3)
    lit_hist, ema = np.zeros((n, 3), bool), None
    goal = GoalState(net.goals, n, dev, explore=not a.frozen, coach=coach) if net.goals is not None else None
    task_memory = CueState(n, dev) if net.cfg.get("cue") else None
    goal_reset = False
    received = np.zeros(n, bool)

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
            awarded_now = np.zeros(n, bool)
            before = counters.star_ref.copy() if archive is not None else None
            for i, tick, kind, c in counters.step(t, rd["coins"], rd["stars"], rd["shown"][:, 1] & lit, dark, with_levels=True):
                if kind == "coin":
                    if tick >= start[i]:
                        coins[i] += c
                    acc["coins"] += c
                    pay(tick, i, a.coin_pay * c, "coin_pay", progress=c)
                else:
                    acc["stars"] += 1
                    awarded_now[i] = True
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
                h, e_now = step(net, cache, tok.to(torch.int8), torch.as_tensor(prev_pad, device=dev), torch.as_tensor(sc, device=dev), torch.as_tensor(first, device=dev))
                m_in = mem
                if a.cur_pay and pool is not None:
                    current = wm_feat(e_now)
                    if len(recent_e) == 3 and pol_up >= start_updates + 200:
                        x = wm_input(h_prev, torch.as_tensor(prev_pad, device=dev), *reversed(recent_e))
                        err = (net.wm(x).float() - (current - recent_e[-1])).square().mean(-1).cpu().numpy()
                        calm = lit & lit_hist.all(1) & (t - start >= 3) & received
                        if calm.any():
                            ema = float(err[calm].mean()) if ema is None else 0.999 * ema + 0.001 * float(err[calm].mean())
                            for i in np.flatnonzero(calm & (err > ema)):
                                pay(t, i, a.cur_pay * min(4.0, float(err[i]) / max(ema, 1e-6) - 1.0), "surprise_pay")
                    recent_e.append(current)
                h, mem = mem_tick(net, h, mem)
                h_prev = h
                lit_hist = np.concatenate([lit_hist[:, 1:], lit[:, None]], 1)
                rs_np = np.stack([reach.d, reach.best], 1).astype(np.float16)
                rs = torch.as_tensor(rs_np, device=dev)
                task = task_memory.tick(net.goals.cue, e_now, np.asarray(first, bool) | awarded_now) if task_memory is not None else None
                controller_h = net.with_task(h, task)
                lg = net.act(controller_h, ef, rs).float()
            if goal is not None:
                lg = lg + goal.tick(controller_h, e_now, (t == start) | ~received | goal_reset, gen, record=tape is not None, base=lg, new_life=(t == start),
                                    previous_pad=torch.as_tensor(prev_pad, device=dev), lit=lit, tokens=tok, frame_hw=env.frame_hw, task=task)
                goal_reset = False
            if task is not None:
                with torch.no_grad():
                    lg = net.goals.cue.tilt(lg, torch.as_tensor(prev_pad, device=dev), task[:, 16:18], e_now)
            pa, sw = sample(lg, gen, buttons=drawn_buttons)
            fresh = sw.cpu().numpy()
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
            tokens = tok.cpu().numpy() if keep is not None or a.reach_tau > 0 else None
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
                oldest = max(0, t - tape.c + 1)
                settled = [min(u, max(0, t + 2 - pain.hold), senses.sense.sure(i, t, max(oldest, start[i])))
                           for i, u in enumerate(counters.settled(t, oldest))]
                tape.fill(t, h.detach().half().cpu().numpy(), applied, mu, fresh & received, lit, lid.astype(np.int32), received, rs_np, e=e_now.half().cpu().numpy(), m=m_in.half().cpu().numpy(), sc=sc, first=np.asarray(first, bool),
                          settled=settled, readings=np.stack((sensed, rd["health"], rd["health_visible"], first), axis=-1), pain_level=pain_level,
                          intent=0 if goal is None else goal.intent.cpu().numpy(), age=0 if goal is None else goal.age, intent_lp=0 if goal is None else goal.logp.cpu().numpy(),
                          goal_trace=None if goal is None or goal.trace is None else goal.trace.cpu().numpy(),
                          task=None if task is None else task.half().cpu().numpy(),
                          comparison=None if goal is None or goal.comparison is None else goal.comparison.cpu().numpy())
            if archive is not None and shown is not None:
                archive.add(t, shown, applied, lives_seen, first)
            telem.add(t, env.telem(), a.reach_pay * gain)
            prev_pad = applied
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
                        if got.get("eyes", got["trunk"]) not in (eyes, signature):
                            raise ValueError("published weights belong to other eyes")
                        if net.goals is None and any(k.startswith("goals.") for k in got["heads"]):
                            net.enable_goals()
                        if net.goals is not None and net.goals.far is None and "goals.far.weight" in got["heads"]:
                            net.extend_goals()
                        if "goals.skills.codes" in got["heads"] and net.goals.skills is None:
                            net.enable_skills()
                        if "goals.dynamics.gate" in got["heads"] and net.goals.dynamics is None:
                            net.enable_planning()
                        if "goals.aim.weight" in got["heads"] and net.goals.aim is None:
                            net.enable_aim()
                            tape.meta["aim"] = True
                            tape.write_meta()
                        if "goals.revision.score.weight" in got["heads"] and net.goals.revision is None:
                            net.enable_revision()
                        if "goals.revision.detour_score.weight" in got["heads"] and not net.cfg.get("detour"):
                            net.enable_detour()
                        if "goals.cue.transition" in got["heads"] and net.goals.cue is None:
                            net.enable_cue()
                            task_memory = CueState(n, dev)
                            tape.meta["cue"] = True
                            tape.write_meta()
                        if "goals.cue.access.transition" in got["heads"] and net.goals.cue.access is None:
                            net.enable_access()
                        if any(k.startswith("goals.patch_query.") for k in got["heads"]) and net.goals.patch_query is None:
                            net.enable_patch_query()
                            tape.meta["patch_query"] = True
                            tape.write_meta()
                        if got.get("best_proposal") and net.goals.patch_query is not None:
                            net.cfg["best_proposal"] = net.goals.best_proposal = True
                        if any(k.startswith("goals.affordance.") for k in got["heads"]) and net.goals.affordance is None:
                            net.enable_affordance()
                        own = net.state_dict()
                        heads = {k: expand_buttons(k, v, own[k].shape, weight=True) for k, v in got["heads"].items() if k in own and k.startswith(HEADS + BRAIN)}
                        if any(v.shape != own[k].shape for k, v in heads.items()):
                            raise ValueError("published head shapes differ from the actor")
                        refit = any(k.startswith("reach.") and not torch.equal(own[k], v) for k, v in heads.items())
                        net.load_state_dict(heads, strict=False)
                        goal_reset = True
                        if net.goals is not None and goal is None:
                            goal = GoalState(net.goals, n, dev, explore=not a.frozen, coach=coach)
                            tape.meta["goals"] = True
                            tape.write_meta()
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
                       "pay": {k: round(acc[k], 3) for k in ("reach_pay", "surprise_pay", "coin_pay", "star_pay", "death_pay", "pain_pay")},
                       "reach_now": round(float(reach.best.mean()), 2), "reach_life_best": round(float(np.maximum(best, reach.best).max()), 2)}
                if a.rt and delays:
                    ms = np.array(sorted(delays), np.int64)
                    cum = np.cumsum([delays[k] for k in ms])
                    row["frame_to_pad_ms"] = {q: float(ms[np.searchsorted(cum, p * cum[-1])] / 10) for q, p in (("p50", .5), ("p95", .95))}
                jsonl(run / "log.jsonl", row)
                print(json.dumps(row), flush=True)
                acc, t_log = collections.Counter(), now
    finally:
        telem.flush()
        if archive is not None:
            archive.close()
        if a.lineage:
            try:
                print(json.dumps({"lineage_stars": merge_saves([a.lineage] + sorted(sims.glob(f"sim*/{SAVE}")), a.lineage)}), flush=True)
            except Exception as e_:
                print(json.dumps({"save_failed": repr(e_)}), flush=True)
        out = {"ticks": t, "body_hours": round(t * n / 36000, 4), "wall_seconds": round(time.time() - t_wall, 2), "pay": dict(total_pay),
               "screen_returns": {"id": trial_id, "progress": screen_returns[:, 0].tolist(), "objectives": screen_returns[:, 1].tolist(), "policy": return_policy, "sensors": return_sensors, "checkpoint": str(Path(a.ckpt).resolve()),
                                  "frozen": bool(a.frozen), "starting_saves": starts}}
        if any(counters.pending):
            out["unconfirmed_objectives"] = [{"body": i, "at": int(at), "count": int(v)} for i, pending in enumerate(counters.pending) for v, at in pending]
        if tape is not None:
            out["tape"] = tape.path
            tape.meta["closed"] = True
            tape.write_meta()
        if a.rt:
            out["latency_samples"] = sum(delays.values())
            out["rt"] = env.deadline_stats()
        if coach is not None:
            out["training_proposals"] = {"eligible_batches_rows": coach.considered, "nominated": coach.nominated, "hints": coach.count}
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
    task_rewards(net, a)
    if a.long_outcomes is None:
        a.long_outcomes = s0.get("long_outcomes", False)
    new_long_outcomes = a.long_outcomes and not s0.get("long_outcomes", False)
    progress_clock = s0.get("progress_clock", {"decisions": 0, "events": 0, "seen": {}})
    lam = float(s0.get("reach_lam", 1.0))
    if a.executed_credit is None:
        a.executed_credit = s0.get("executed_credit", False)
    if any(k.startswith("reach.") for k in missing) or a.reach_reset:
        lam = load_reach(net, a.reach_init)
    trunk = trunk_hash(net)
    prior = copy.deepcopy(net).eval().requires_grad_(False)
    anchor = {k: v for k, v in prior.state_dict().items() if k.startswith(POLICY) and not k.startswith("goals.")}
    if a.goals:
        if net.goals is not None:
            if a.goals != "learn":
                raise ValueError("a resumed controller already has its learned goals")
        else:
            net.enable_goals()
            if a.goals != "learn":
                net.goals.load_state_dict(torch.load(a.goals, map_location=dev, weights_only=True))
    if a.long_goals:
        if net.goals is None:
            net.enable_goals()
        if net.goals.far is None:
            net.extend_goals()
            if a.long_goals != "learn":
                net.goals.far.load_state_dict(torch.load(a.long_goals, map_location=dev, weights_only=True))
        elif a.long_goals != "learn":
            raise ValueError("a resumed controller already has its longer goals")
    if a.skills:
        if net.cfg.get("skills"):
            raise ValueError("a resumed controller already has its learned skills")
        net.enable_skills()
        net.goals.skills.load_state_dict(torch.load(a.skills, map_location=dev, weights_only=True))
    if a.long_outcomes and (not net.objective_first or net.goals is None or net.goals.skills is None):
        raise ValueError("long option outcomes require temporal skills and native event prices")
    if a.skill_value:
        if net.goals is None or net.goals.skills is None:
            raise ValueError("option values require learned skills")
        net.goals.skill_value.load_state_dict(torch.load(a.skill_value, map_location=dev, weights_only=True))
    if a.planning:
        if net.cfg.get("planning"):
            raise ValueError("a resumed controller already has its learned dynamics")
        if not net.cfg.get("skills"):
            raise ValueError("planning requires trained motor skills")
        net.enable_planning()
        weights = torch.load(a.planning, map_location=dev, weights_only=True)
        missing, extra = net.goals.dynamics.load_state_dict(weights, strict=False)
        if set(missing) - {"objective_price", "readout.weight", "readout.bias"} or extra:
            raise ValueError("incomplete visual dynamics weights")
    if a.aim:
        if not net.cfg.get("skills") or net.cfg.get("aim"):
            raise ValueError("visual aiming requires a continuing motor controller without an existing aim")
        net.load_aim(a.aim)
    if a.revision:
        net.enable_revision()
    if a.detour:
        net.enable_detour()
    if a.cue:
        if net.cfg.get("cue"):
            raise ValueError("a resumed controller already has its learned task reader")
        net.enable_cue()
        net.goals.cue.load_state_dict(torch.load(a.cue, map_location=dev, weights_only=True))
    if a.access:
        if net.cfg.get("access"):
            raise ValueError("a resumed controller already has its learned native control transitions")
        net.enable_access()
        net.goals.cue.access.load_state_dict(torch.load(a.access, map_location=dev, weights_only=True))
    if a.patch_query:
        net.enable_patch_query()
        if a.patch_query != "learn":
            if any(p.detach().count_nonzero() for p in net.goals.patch_query.parameters()):
                raise ValueError("an existing learned task query must be resumed")
            net.goals.patch_query.load_state_dict(torch.load(a.patch_query, map_location=dev, weights_only=True))
    if a.affordance:
        if net.cfg.get("affordance"):
            raise ValueError("a resumed controller already has a learned reachability estimate for its patches")
        net.enable_affordance()
        net.goals.affordance.load_state_dict(torch.load(a.affordance, map_location=dev, weights_only=True))
    if a.best_proposal:
        net.enable_patch_query()
        net.cfg["best_proposal"] = net.goals.best_proposal = True
    reward = recipe(a)
    same_reward = s0.get("recipe") == reward
    same_targets = same_reward and s0["cfg"].get("objective_prices") == net.cfg.get("objective_prices")
    previous_reward = dict(s0.get("recipe") or {})
    if "surprise" in previous_reward:
        previous_reward["visual_surprise_v2"] = previous_reward.pop("surprise")
    saved_bootstrap = s0.get("policy_bootstrap")
    if a.adaptive_bootstrap is None:
        a.adaptive_bootstrap = saved_bootstrap is not None
    if net.objective_first:
        a.adaptive_bootstrap = False
    bootstrap, panel, panel_rows = None, None, -1
    if a.adaptive_bootstrap:
        bootstrap = dict(method="settled_affine_v1", gamma=a.gamma, slope=1.0, intercept=0.0, ordinary_updates=0)
        if saved_bootstrap is not None:
            if saved_bootstrap["method"] != bootstrap["method"]:
                raise ValueError("unknown saved policy bootstrap")
            if same_reward and saved_bootstrap["gamma"] == a.gamma and np.isfinite([saved_bootstrap["slope"], saved_bootstrap["intercept"]]).all():
                bootstrap.update(saved_bootstrap)
    if "policy_prior" in s0 and (same_reward or s0.get("brain_anchor")):
        if anchor.keys() != s0["policy_prior"].keys():
            raise ValueError("incomplete saved policy prior")
        stored = s0["policy_prior"] | s0.get("brain_anchor", {})
        own = prior.state_dict()
        if s0.get("brain_anchor") and s0["brain_anchor"].keys() != {k for k in own if k.startswith(BRAIN)}:
            raise ValueError("incomplete saved brain anchor")
        prior.load_state_dict({k: expand_buttons(k, v, own[k].shape, weight=True) for k, v in stored.items()}, strict=False)
    keel = {k: v for k, v in prior.state_dict().items() if k.startswith(BRAIN)}
    parent_kl = a.kl and not net.cfg.get("skills")
    replay_brain = a.brain_lr > 0 or bool(parent_kl and trunk_hash(prior) != trunk)
    learning = HEADS + (BRAIN if a.brain_lr > 0 else ())
    net.mem.train()
    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(learning))
    eyes = weights_hash(net.state_dict(), EYES)[:12]
    rates = (a.lr, a.vlr, a.reach_lr, a.brain_lr, a.novelty_lr if a.novelty else 0.0)
    groups = [[p for name, p in net.named_parameters() if name.startswith(pre)] for pre in (POLICY, ("v.", "rs_v.", "wm."), ("reach.",), BRAIN, ("nv.", "nov."))]
    for group, lr in zip(groups, rates, strict=True):
        if lr == 0:
            for p in group:
                p.requires_grad_(False)
    named = dict(net.named_parameters())
    names = {id(p): name for name, p in named.items()}
    opt = torch.optim.Adam([{"params": g_, "param_names": [names[id(p)] for p in g_], "lr": lr} for g_, lr in zip(groups, rates)], eps=1e-6)
    resumed = "learn_opt" in s0 and (same_reward or not a.fresh_v and (previous_reward == reward or not (a.cur_pay or a.reach_pay)))
    if resumed:
        try:
            load_adam(opt, s0["learn_opt"], net)
        except ValueError as e_:
            resumed = False
            jsonl(run / "learn.jsonl", {"fresh_optimizer": repr(e_)})
        for group, lr in zip(opt.param_groups, rates, strict=True):
            group["lr"] = lr
            group["param_names"] = [names[id(p)] for p in group["params"]]
    if a.fresh_v and not same_reward:
        with torch.no_grad():
            for p in net.v[-1].parameters():
                p.zero_()
    scale = float(s0.get("scale", 1.0)) if "learn_opt" in s0 else 1.0
    adv_sd = float(s0.get("adv_sd", 0.0)) or None
    cur = {"w": a.novelty, "gamma": a.novelty_gamma, "mean": None, "sd": None} | {k: v for k, v in s0.get("novelty", {}).items() if k in ("mean", "sd")}
    th, rng = TwoHot().to(dev), np.random.default_rng([a.seed, 29])
    P, T, B = (max(EFF, a.burn) if replay_brain else EFF), a.T, a.bs
    if net.goals is not None and net.goals.far is not None:
        P = max(P, net.goals.far_span)
    prices = net.objective_prices
    vault = Vault(a.vault, prices=prices, directory=run / "awards")
    source_vault = Path(s0["vault"]) if s0.get("vault") else None
    if source_vault is not None and not source_vault.is_file():
        source_vault = Path(a.ckpt).parent / source_vault.name
        if not source_vault.is_file():
            raise FileNotFoundError(f"missing inherited vault {s0['vault']}")
    if source_vault is not None and source_vault.is_file():
        for score, life in vault.restore(source_vault.resolve(), same_targets and same_reward):
            if "won" not in life:
                if life.get("event") is not None:
                    life["won"] = np.zeros(len(life["h"]), np.int32)
                    life["won"][-1] = life.get("objective_count") or -1
                elif net.objective_first:
                    continue
                else:
                    old_price = s0.get("recipe", {}).get("star", a.star_pay)
                    life["won"] = (old_price > 0) & (life["rew"] >= 0.5 * old_price)
            old_ret = life.get("ret")
            unknown_progress = net.objective_first and life["won"].any() and (
                not same_reward or old_ret is not None and old_ret.ndim == 2 and not np.isfinite(old_ret[:, 1]).any()
                or old_ret is not None and old_ret.ndim == 1 and not np.any((life["rew"] > 0) & (life["won"] == 0)))
            if not same_reward:
                if not life["won"].any():
                    continue
                life["rew"] = (life["won"] != 0).astype(np.float32) * a.star_pay
            if not same_targets:
                life["ret"] = returns(life["rew"], life["cut"], life["lid"], a.gamma, life["ok"], won=life["won"], prices=prices, closed=False)
                if unknown_progress:
                    life["ret"][:, 1] = np.nan
                value = np.nansum(life["ret"], axis=-1) if net.objective_first else life["ret"]
                score = float(value.max()) + 100.0 * bool(life["won"].any())
            for k in TAPE.keys() - life.keys():
                shape, dtype = TAPE[k] or ((net.d,), np.float16)
                life[k] = np.full((len(life["h"]),) + shape, {"ga": -1, "gd": 255, "mu": np.nan}.get(k, 0), dtype)
            if "event" not in life and life["won"].any():
                for at in np.flatnonzero(life["won"]):
                    clip = {k: v[:at + 1] for k, v in life.items() if k in TAPE or k in ("ret", "goal_trace")}
                    clip["ok"] = clip["ok"].copy()
                    clip["ok"][:EFF] = False
                    clip["ret"] = returns(clip["rew"], clip["cut"], clip["lid"], a.gamma, clip["ok"], won=clip["won"], prices=prices)
                    if unknown_progress:
                        clip["ret"][:, 1] = np.nan
                    value = np.nansum(clip["ret"], axis=-1) if net.objective_first else clip["ret"]
                    vault.offer(float(value.max()) + 100.0, clip | {"event": None}, at)
            else:
                value = np.nansum(life["ret"], axis=-1) if net.objective_first else life["ret"]
                at = int(np.flatnonzero(life["won"])[-1]) if life["won"].any() else int(value.argmax())
                vault.offer(score, life, at)
    tapes = {}
    a.first_pass = a.first_pass or s0.get("first_pass", False)
    covered = {} if new_long_outcomes else s0.get("coverage_cursors", {})
    covered_rows = int(s0.get("coverage_rows", 0))
    coverage_inputs = int(s0.get("coverage_inputs", 0))
    coverage_decisions = int(s0.get("coverage_decisions", 0))
    coverage_unavailable = int(s0.get("coverage_unavailable", 0))
    progress = s0.get("tape_progress", {})
    if not same_targets or (a.first_pass and not s0.get("first_pass")):
        progress = {key: [None, None, None, cursor[3]] for key, cursor in progress.items()}
    credit = float(s0.get("replay_credit", 0.0)) if same_reward or not (a.cur_pay or a.reach_pay) else 0.0
    settled_rows = int(s0.get("settled_rows", 0))
    episode_credit = episode_history(s0)
    updates, base = 0, int(s0.get("rl_updates", 0))
    shuffle = torch.Generator(device=dev).manual_seed(a.seed + base + 17) if a.shuffle_credit else False
    json.dump(vars(a) | {"trunk": trunk, "resumed": resumed, "reward": reward}, open(run / "config.json", "w"), indent=1)

    def pub():
        if a.no_pub:
            return
        publish({"heads": {k: v.detach().cpu() for k, v in net.state_dict().items() if k.startswith(learning)}, "updates": base + updates, "trunk": trunk, "eyes": eyes,
                 "best_proposal": bool(net.cfg.get("best_proposal"))}, pool / "policy.pt")

    drained = False

    def save(final=False):
        k = base + updates
        vf = run / f"vault_u{k}.pt"
        award_index = vault.save(vf)
        publish({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "rl_updates": k, "learn_opt": opt.state_dict(), "scale": scale, "adv_sd": adv_sd or 0.0, "reach_lam": lam,
                 "tape_progress": progress, "replay_credit": credit, "settled_rows": settled_rows, "learner_wall_seconds": s0.get("learner_wall_seconds", 0.0) + time.time() - t0,
                 **({"first_pass": True, "coverage_cursors": covered, "coverage_rows": covered_rows,
                     "coverage_inputs": coverage_inputs, "coverage_decisions": coverage_decisions, "coverage_unavailable": coverage_unavailable} if a.first_pass else {}),
                 "recipe": reward, "policy_prior": anchor, "brain_anchor": {k: v.cpu() for k, v in keel.items()}, "vault": str(vf.resolve()), "award_index": award_index, "executed_credit": a.executed_credit, "shuffle_credit": a.shuffle_credit,
                 "novelty": {k: cur[k] for k in ("w", "gamma", "mean", "sd")},
                 **({"long_outcomes": a.long_outcomes, "progress_clock": progress_clock} if a.long_outcomes or progress_clock["seen"] else {}),
                 **({"policy_bootstrap": bootstrap} if bootstrap is not None else {}), **({"episode_credit": episode_credit} if episode_credit else {}),
                 **({"drained": drained} if final and a.drain else {})}, run / ("net.pt" if final else f"net_u{k}.pt"))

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
                    if a.first_pass and tapes[name] is not None and not tapes[name].meta.get("closed"):
                        with m.open() as stream:
                            tapes[name].meta["closed"] = json.load(stream)["meta"].get("closed", False)
                    continue
                tp = Tape(str(m.parent))
                if (tp.meta.get("eyes") != eyes or not tp.meta.get("brain") if replay_brain else tp.meta.get("trunk") != trunk) or not tp.use_reward(reward, events=net.objective_first) or (not a.legacy_boot and not tp.meta.get("session_counters")):
                    jsonl(run / "learn.jsonl", {"skipped_tape": name, "meta": tp.meta})
                    tapes[name] = None
                    continue
                tapes[name] = tp
                tp.long_outcomes = a.long_outcomes
                cursor = progress.get(tp.key)
                rescan = cursor is None or cursor[0] is None
                if rescan or new_long_outcomes and not a.first_pass:
                    oldest = np.full(tp.n, max(0, tp.t - tp.c + 1), np.int64)
                    seen = oldest.copy() if cursor is None else cursor[3]
                    if cursor is not None and (not same_targets or (tp.native_prices is not None or new_long_outcomes) and not a.first_pass):
                        relabelled = int(np.maximum(0, np.minimum(seen, tp.ready(a.lag)) - oldest).sum())
                        credit += relabelled * a.ratio
                        jsonl(run / "learn.jsonl", {"tape": name, "relabelled_rows": relabelled})
                    if rescan:
                        progress[tp.key] = [oldest, np.full(tp.n, -1, np.int64), np.full(tp.n, -1, np.int64), seen]
            for name, tp in tapes.items():
                if tp is None:
                    continue
                if a.long_outcomes:
                    tp.count_progress(progress_clock)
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
                hi = tp.ready(0 if a.first_pass and len(tp.head) > 1 else a.lag)
                added = int(np.maximum(0, hi - np.maximum(oldest, seen)).sum())
                settled_rows += added
                credit += added * a.ratio
                np.maximum(hi, seen, out=seen)
        live = [tp for tp in tapes.values() if tp is not None]
        training = bool(live) and (a.lr > 0 or a.vlr > 0)
        can_replay = training and credit >= B * T
        replay_turn = a.first_pass and not a.drain and updates % 2 == 1 and can_replay
        bt = tape_windows(live, rng, B, T, P, a.lag) if replay_turn else None
        first_batch = first_windows(live, covered, rng, B, T, P, a.lag, a.drain) if bt is None and training and a.first_pass else None
        batch_P, native_left, acknowledgements = P, None, ()
        if first_batch is not None:
            bt, batch_P, native_left, acknowledgements = first_batch
        elif bt is None and can_replay and not replay_turn:
            bt = tape_windows(live, rng, B, T, P, a.lag)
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
                bt["teach_once"] = bool(acknowledgements)
                if a.long_outcomes and progress_clock["events"]:
                    bt["progress_scale"] = progress_clock["decisions"] / progress_clock["events"]
                hp = None
                if replay_brain:
                    with torch.autocast("cuda", torch.bfloat16):
                        bt["h"] = brain(net, bt, native_left)
                        if parent_kl:
                            with torch.no_grad():
                                hp = brain(prior, bt, native_left)
                loss, st, vs, valid = rl_loss(net, prior, th, bt, batch_P, a.gamma, a.lam, scale, a.ent, a.kl, adv_sd or 1.0, executed_credit=a.executed_credit, shuffle=shuffle, bootstrap=bootstrap, hp=hp,
                                              practice_w=.1 if net.goals is not None else 0., cur=cur if a.novelty else None)
                b_sd = st["adv_sd_batch"]
                if b_sd > 0:
                    adv_sd = b_sd if adv_sd is None else 0.99 * adv_sd + 0.01 * b_sd
                for k, x in (("mean", st.get("cur_err", 0.0)), ("sd", st.get("cur_adv_sd_batch", 0.0))):
                    if x > 0:
                        cur[k] = x if cur[k] is None else 0.99 * cur[k] + 0.01 * x
                total = loss
                if a.brain_lr > 0 or a.cur_pay:
                    l_wm, st_wm = wm_loss(net, bt["h"], bt, batch_P)
                    total, st = total + a.wm * l_wm, st | st_wm
                if a.brain_lr > 0 and a.anchor:
                    drift = sum(((named[k] - v) ** 2).sum() for k, v in keel.items())
                    total, st = total + a.anchor * drift, st | {"brain_drift": float(drift.detach())}
                if a.reach_lr:
                    r_loss, viol, st_r = reach_loss(net, bt, lam)
                    total, st = total + r_loss, st | st_r
            if vb is not None:
                vb = {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in vb.items()}
                if replay_brain:
                    with torch.autocast("cuda", torch.bfloat16):
                        vb["h"] = torch.where((vb["e"].float().abs().sum(-1) > 0)[..., None], brain(net, vb).float(), vb["h"].float())
                l_sil, s_sil = sil_loss(net, th, vb, P, scale, executed_credit=a.executed_credit, shuffle=shuffle)
                total = total + a.sil * l_sil
                if a.reach_lr and bt is not None and vb["lit"].any():
                    total = total + 0.25 * reach_loss(net, vb, lam)[0]
                st |= s_sil
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(total):
                acc["skipped"] += 1
            else:
                total.backward()
                g = [float(torch.nn.utils.clip_grad_norm_(grp, c)) for grp, c in zip(groups, (a.clip, a.clip, 10.0, a.clip, a.clip), strict=True)]
                opt.step()
                if bt is not None:
                    if a.reach_lr:
                        lam = max(0.0, lam + a.reach_eta * (viol - 0.01))
                    if acknowledgements:
                        covered_rows += int(valid.numel())
                        coverage_decisions += int(st["decisions"])
                        coverage_inputs += bt["h"].shape[0] * bt["h"].shape[1]
                        for tape_id, body, start_row, stop in acknowledgements:
                            coverage_unavailable += max(0, start_row - covered[tape_id][body])
                            covered[tape_id][body] = stop
                    else:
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
        else:
            time.sleep(0.2)
        now = time.time()
        if now - t_pub >= a.pub_every:
            pub()
            t_pub = now
        if now - t_keep >= a.keep_min * 60:
            save()
            t_keep = now
        if now - t_log >= a.log_every:
            row = {"minutes": round((now - t0) / 60, 2), "updates": base + updates, "updates_per_s": round(cnt / (now - t_log), 2),
                   "scale": round(scale, 3), "adv_sd": round(adv_sd or 0.0, 5), "lam": round(lam, 2), "tapes": len(live), "settled_rows": settled_rows, "replay_credit": credit, "vault": len(vault),
                   "vault_top": [round(s, 2) for s in vault.top(5)]} | {k: round(v / max(cnt, 1), 5) for k, v in acc.items()}
            if a.first_pass:
                row.update(coverage_rows=covered_rows, coverage_inputs=coverage_inputs, coverage_decisions=coverage_decisions,
                           coverage_unavailable=int(coverage_unavailable))
            if a.long_outcomes:
                row.update(progress_exposure=progress_clock["decisions"], progress_events=progress_clock["events"])
            jsonl(run / "learn.jsonl", row)
            print(json.dumps(row), flush=True)
            acc, cnt, t_log = collections.Counter(), 0, now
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
    ap.add_argument("--objective-first", action="store_true", help="predict the next verified objective before death and the next positive progress event separately")
    ap.add_argument("--death-cost", type=float, default=1.0)
    ap.add_argument("--pain-cost", type=float, default=0.2)
    ap.add_argument("--reach-pay", type=float, default=0.02, help="pay per learned step of reach beyond the life's best so far")
    ap.add_argument("--cur-pay", type=float, default=0.0, help="pay when the observed outcome of the preceding pad is harder than usual to predict")
    g = ap.add_argument_group("actor")
    g.add_argument("--envs", type=int, default=32)
    g.add_argument("--gpus", default="0")
    g.add_argument("--body-hours", "--hours", dest="hours", type=float, default=0.0, help="simulated experience summed across bodies; 12 body-hours at 24 bodies is 30 real-time minutes")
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
    g.add_argument("--archive-width", type=int, default=96, help="width of the saved screen frames")
    g.add_argument("--coach", help="training-only visual proposals fitted to the agent's own task instructions and play")
    g.add_argument("--coach-proposal", nargs=2, metavar=("QUERY", "SUPPORT"), help="test one grounded instruction candidate in training, alongside an ordinary alternative")
    g.add_argument("--reach-gap", type=int, default=0, help="dark ticks that start a new reach segment (0: one segment per life)")
    g.add_argument("--reach-tau", type=float, default=0.0, help="pay a new place, one more than tau reach steps from every place of this life, instead of distance from the life's start")
    g.add_argument("--reach-sub", type=float, default=0.0, help="subtract this from the rarity scale (1: places no rarer than typical pay nothing)")
    g.add_argument("--reach-rare", type=int, default=0, help="size of the lifelong archive of reach states that scales pay by rarity (0: off)")
    g.add_argument("--keep-ticks", type=int, default=3000, help="frame tokens kept per body; a life that sets a reach record or takes a star is written to kept/")
    g = ap.add_argument_group("learner")
    g.add_argument("--T", type=int, default=80)
    g.add_argument("--bs", type=int, default=96)
    g.add_argument("--lag", type=int, default=400)
    g.add_argument("--ratio", type=float, default=4.0)
    g.add_argument("--first-pass", action="store_true", help="train on each settled replay transition in order within each body before spending random replay credit")
    g.add_argument("--lr", type=float, default=5e-5)
    g.add_argument("--vlr", type=float, default=3e-4)
    g.add_argument("--reach-lr", type=float, default=1e-4)
    g.add_argument("--reach-eta", type=float, default=1.0)
    g.add_argument("--gamma", type=float, default=0.995)
    g.add_argument("--lam", type=float, default=0.95)
    g.add_argument("--ent", type=float, default=3e-3)
    g.add_argument("--kl", type=float, default=0.02, help="policy drift cost against the logged behavior for motor skills, or the saved prior for legacy goals")
    g.add_argument("--sil", type=float, default=0.5)
    g.add_argument("--brain-lr", type=float, default=0.0, help="learning rate of the brain (trunk and memory); 0 keeps it fixed")
    g.add_argument("--goals", nargs="?", const="learn", help="learn short visual goals; optionally initialize from a fit to the agent's own replay")
    g.add_argument("--long-goals", nargs="?", const="learn", help="learn to choose between short and longer visual goals using the same controller")
    g.add_argument("--skills", help="initialize temporal skills fitted to this controller's own play")
    g.add_argument("--long-outcomes", action=argparse.BooleanOptionalAction, default=None, help="teach long choices from resolved native progress at the observed event timescale")
    g.add_argument("--skill-value", help="initialize option values fitted to the same temporal skills")
    g.add_argument("--planning", help="initialize visual dynamics learned from own play for lookahead over motor skills")
    g.add_argument("--aim", help="initialize a learned visual reaching worker, locator and target chooser")
    g.add_argument("--revision", action="store_true", help="learn when to change the movement while keeping its visual target")
    g.add_argument("--detour", action="store_true", help="learn when a temporary waypoint helps after returning to the intended goal")
    g.add_argument("--cue", help="initialize a native task reader and a control prior for committing to unfinished objectives")
    g.add_argument("--access", help="initialize learned physical control effects for native choice screens")
    g.add_argument("--patch-query", nargs="?", const="learn", help="learn which visual targets advance the retained task; optionally initialize from a fitted query")
    g.add_argument("--best-proposal", action="store_true", help="test the best predicted visible target for a pending task alongside a distinct alternative")
    g.add_argument("--affordance", help="initialize the probability of a measurable movement toward each candidate")
    g.add_argument("--novelty", type=float, default=0.0, help="weight of curiosity in the policy's credit: pay for frames its lifelong novelty predictor has not yet learned (0: off)")
    g.add_argument("--novelty-gamma", type=float, default=0.995, help="discount of the curiosity value, carried across deaths; only a game restart ends it")
    g.add_argument("--novelty-lr", type=float, default=1e-4)
    g.add_argument("--anchor", type=float, default=0.1, help="pull of the brain toward the weights it started from (keeps what it knew)")
    g.add_argument("--burn", type=int, default=512, help="ticks of replay the brain re-reads before the trained window")
    g.add_argument("--wm", type=float, default=1.0, help="weight of the world model's loss: predict what the eyes see next")
    g.add_argument("--executed-credit", type=int, choices=(0, 1), help="use the total probability of a repeated executed pad for policy credit (default: checkpoint setting)")
    g.add_argument("--adaptive-bootstrap", type=int, choices=(0, 1), help="calibrate the ordinary actor's value bootstrap on settled returns (default: checkpoint setting)")
    g.add_argument("--shuffle-credit", action="store_true", help="control that permutes credit across valid policy decisions in each training batch")
    g.add_argument("--vault", type=int, default=32)
    g.add_argument("--clip", type=float, default=1.0)
    g.add_argument("--fresh-v", type=int, default=0)
    g.add_argument("--keep-min", type=float, default=30.0)
    g.add_argument("--no-pub", type=int, default=0, help="1: a learner that reads the pool's tapes and publishes nothing to its actors")
    a = ap.parse_args(argv)
    if (a.coach or a.coach_proposal) and (a.learn or a.frozen or not a.pool):
        ap.error("--coach is restricted to actors collecting training experience in a pool")
    if a.stuck is None:
        a.stuck = 250 if a.legacy_boot else 0
    return a


if __name__ == "__main__":
    a = args()
    learn(a) if a.learn else play(a)
