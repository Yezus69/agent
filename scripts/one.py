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
from couch.agent.one import (BRAIN, CREDIT, CRITIC, DEPTH, EFF, EVENTS, EYES, GRID, HELD, K, NB, NMEM, NSC, POLICY, STICK, STILL, WORLD, Cache, Judged, Kept, Net, Seen, Tape, TwoHot, advised, depth_loss, forecast_loss,
                             load_net, look, mem_tick, own_policy, pick_windows, placed, plan_loss, priced, probs, publish, read_window, rl_loss, sample, stack_windows, step, unroll, weights_hash)

GROUPS = (EYES + BRAIN, POLICY + CREDIT, CRITIC + WORLD, DEPTH)


def jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def start_net(a, dev):
    if a.ckpt:
        return load_net(a.ckpt, dev)
    return Net(a.size).to(dev).eval(), {}, []


def prices_of(a):
    return dict(objective=a.objective_pay, progress=a.progress_pay, hurt=a.hurt_cost, death=a.death_cost, depth=a.depth_pay, taught=a.taught_pay, far=a.far_pay)


def taught_prices(state):
    if "prices" in state:
        return priced(state["prices"])
    r = state.get("recipe")
    return dict(objective=r.get("star", 0.0), progress=r.get("coin", 0.0), hurt=r.get("pain", 0.0), death=r.get("death", 0.0), depth=0.0, taught=0.0, far=0.0) if r else None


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
    net, s0, _ = start_net(a, "cpu")
    pol_up = int(s0.get("updates", s0.get("rl_updates", 0)))
    weights = weights_hash(net.state_dict())[:12]
    del s0
    net.to(dev)
    pool = Path(a.pool) if a.pool else None
    if a.frozen and pool is not None:
        raise SystemExit("a frozen exam cannot subscribe to policy updates; use --record-tape to keep its play")
    sims = run / "sims"
    saves = game.Saves(sims, n, a.lineage)
    starts = saves.start()
    json.dump(vars(a) | {"weights": weights, "start_updates": pol_up, "starting_saves": starts}, open(run / "config.json", "w"), indent=1)
    env = game.fleet(n, sims, a.seed, rt=bool(a.rt), gpus=tuple(int(g) for g in a.gpus.split(",")), shards=a.shards, restart_every=round(a.restart_every * 600))
    senses = game.Senses(n, dev)
    tape_root = pool if pool is not None else run / "tapes" if a.record_tape else None
    tape = Tape(tape_root / f"{run.name}-{os.urandom(4).hex()}", n, a.tape_cap, create=True,
                meta={"game": a.game, "buttons": list(game.BUTTONS), "senses": senses.identity, "fixed_weights": pool is None}) if tape_root is not None else None
    judge, archive = game.Judge(run), Archive(run, a.archive, a.archive_size) if a.archive else None
    cache, mem = Cache(net, n, dev, torch.bfloat16 if half else torch.float32), torch.zeros(n, NMEM, device=dev)
    planners = (torch.arange(n, device=dev) % 2 == 0).float() if a.plan_half else torch.ones(n, device=dev)
    past = Seen(n, dev) if a.seek > 0 else None
    lid, start, since, blind = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    best, here, stayed = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    life, total = np.zeros((n, len(EVENTS))), np.zeros((n, len(EVENTS)))
    prev_pad, hist = np.tile(np.array([STILL] + [0] * NB, np.uint8), (n, 1)), np.zeros((n, EFF, NB), np.float32)
    acc, delays = collections.Counter(), collections.Counter()
    stop = lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60) or (run / "STOP").exists()

    def think(tok, pad, sc, first, ef, held, lit, reborn):
        with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=half):
            h, m, was = mem_tick(net, step(net, cache, tok, pad, sc, first), mem, first)
        with torch.no_grad():
            lg = net.act(h.float(), ef, held).float()
            if a.plan > 0 or a.seek > 0:
                paid, new = look(net, h.float())
                stale = (1 - past.new(tok, lit, first | reborn, net.apart))[:, None] if past is not None else 0.0
                lg[:, :STICK] += (a.plan * paid + a.seek * new * stale) * planners[:, None]
            if a.advice > 0:
                lg[:, :STICK] += a.advice * advised(net, h.float()) * planners[:, None]
            return lg, m, was, placed(net, h.float()).cpu().numpy()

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
                     torch.zeros(n, device=dev, dtype=torch.long), torch.ones(n, device=dev, dtype=torch.bool), torch.zeros(n, device=dev, dtype=torch.bool))[0], gen, net.floor)
        cache, past = Cache(net, n, dev, torch.bfloat16 if half else torch.float32), Seen(n, dev) if a.seek > 0 else None
        if half:
            torch.cuda.synchronize(dev)
    t, t_wall = 0, time.time()
    t_log = t_load = t_save = t_wall
    pol_mt = 0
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
            reborn = np.zeros(n, bool)
            for row, i in seen["deaths"]:
                if row < start[i]:
                    continue
                reborn[i] = True
                acc["deaths"] += 1
                if tape is not None:
                    tape.end(row, t, i)
                end(i, "death")
            for row, i, channel, amount in seen["events"]:
                pay(row, i, channel, amount)
            for row, i, level in seen["levels"]:
                jsonl(run / "events.jsonl", {"kind": "objective", "tick": int(t), "body": i, "at": row, "held": level, "life": int(lid[i])})
            if archive is not None:
                archive.counter(t, frames, *senses.objective)
            lg, mem, m_in, at = think(tok, torch.as_tensor(prev_pad, device=dev), torch.as_tensor(sc, device=dev), torch.as_tensor(first, device=dev),
                                      torch.as_tensor(hist.reshape(n, -1), device=dev), torch.as_tensor(np.minimum(since, 255), device=dev), torch.as_tensor(lit, device=dev),
                                      torch.as_tensor(reborn, device=dev))
            best[np.asarray(first, bool)] = 0
            stayed = np.where((at == here) & lit, stayed + 1, 0)
            here = at
            further = np.where((stayed >= HELD) & (here > best), here - best, 0)
            best = np.maximum(best, np.where(stayed >= HELD, here, 0))
            acc["further"] += int(further.sum())
            pa, sw = sample(lg, gen, net.floor)
            fresh = sw.cpu().numpy()
            held, since = np.minimum(since, 255).astype(np.uint8), np.where(fresh, 1, since + 1)
            hp = np.where(fresh[:, None], pa.cpu().numpy(), prev_pad).astype(np.uint8)
            if stuck.any():
                env.restart(stuck)
                for i in np.flatnonzero(stuck):
                    jsonl(run / "events.jsonl", {"kind": "reset", "body": int(i), "tick": int(t), "why": "lives unreadable"})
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
                tape.fill(t, tok.cpu().numpy(), applied, probs(lg, net.floor).cpu().numpy().astype(np.float16), m_in.half().cpu().numpy(), sc, np.asarray(first, bool), lit, fresh & received,
                          lid.astype(np.int32), held, received, senses.settled(t, tape.oldest, start), further)
            if shown is not None:
                archive.add(t, shown, applied, first)
            judge.add(t, env.telem())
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
                        net.load_state_dict(got["net"])
                        pol_mt, pol_up = modified, got["updates"]
                    except Exception as error:
                        print(json.dumps({"policy_load_failed": repr(error)}), flush=True)
            if a.lineage and now - t_save >= 900:
                t_save = now
                print(json.dumps({"t": t, "lineage_objectives": saves.merge()}), flush=True)
            if now - t_log >= a.log_every:
                row = {"tick": t, "minutes": round((now - t_wall) / 60, 2), "body_hours": round(t * n / 36000, 3), "steps_per_s": round(acc["ticks"] / (now - t_log), 1), "updates": pol_up,
                       "deaths": acc["deaths"], "decisions": acc["fresh"], "further": acc["further"], "furthest": [int(v) for v in np.bincount(best, minlength=1)]} | {k: round(acc[k], 2) for k in EVENTS}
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
    def __init__(self, tapes, kept, judged, rehearse, rng, B, T, P, workers=16):
        self.tapes, self.kept, self.judged, self.rehearse, self.rng, self.size, self.stop = tapes, kept, judged, rehearse, rng, (B, T, P), False
        self.pool, self.q = ThreadPoolExecutor(workers), queue.Queue(2)
        threading.Thread(target=self.run, daemon=True).start()

    def batch(self):
        B, T, P = self.size
        live = [tp for tp in list(self.tapes.values()) if tp is not None]
        k, j = min(len(self.kept), B // 8), min(len(self.judged), self.rehearse)
        picks = pick_windows(live, self.rng, B - k - j, T, P) if live else None
        if picks is None:
            return None
        return stack_windows(list(self.pool.map(lambda p: read_window(*p, T, P), picks)) + [self.kept.window(self.rng, T, P) for _ in range(k)] +
                             list(self.pool.map(lambda _: self.judged.window(self.rng, T, P), range(j))))

    def run(self):
        while not self.stop:
            try:
                batch = self.batch()
            except RuntimeError:
                if self.stop:
                    return
                raise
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
    prices = prices_of(a)
    if taught_prices(s0) not in (None, prices):
        with torch.no_grad():
            for p in net.v[-1].parameters():
                p.zero_()
        fresh = fresh + ["v.2 (other prices)"]
    net.mem.train()
    named = dict(net.named_parameters())
    groups = [[p for name, p in named.items() if name.startswith(pre)] for pre in GROUPS]
    if sum(map(len, groups)) != len(named):
        raise SystemExit("a weight of the network belongs to no learning group")
    rates = (a.lr, a.pi_lr, a.v_lr, a.v_lr)
    opt = torch.optim.Adam([{"params": g, "lr": lr} for g, lr in zip(groups, rates, strict=True)], eps=1e-6)
    resumed = False
    if "opt" in s0 and not fresh:
        try:
            opt.load_state_dict(s0["opt"])
            resumed = True
        except ValueError:
            pass
    adv_sd = float(s0.get("adv_sd", 0.0)) or None
    th, rng = TwoHot().to(dev), np.random.default_rng([a.seed, 29])
    P, T, B = a.burn, a.T, a.bs
    loaded = copy.deepcopy(net).eval()
    loaded.mem.flatten_parameters()
    kept, judged, way_at = Kept(pool / "kept"), Judged(pool / "taught"), 0
    tapes, cursors = {}, {k: np.asarray(v) for k, v in s0.get("cursors", {}).items()}
    rows, budget, updates, base = int(s0.get("rows", 0)), float(s0.get("budget", 0.0)), 0, int(s0.get("updates", s0.get("rl_updates", 0)))
    json.dump(vars(a) | {"prices": prices, "resumed_optimizer": resumed, "newly_initialised": fresh, "weights": weights_hash(net.state_dict())[:12]}, open(run / "config.json", "w"), indent=1)

    def scan():
        nonlocal rows, budget, way_at
        f = pool / "way.pt"
        if f.exists() and f.stat().st_mtime_ns != way_at:
            way_at = f.stat().st_mtime_ns
            with torch.no_grad():
                got = torch.load(f, map_location=dev, weights_only=False)
                net.way.copy_(got["way"])
                if "place" in got:
                    net.place.copy_(got["place"])
                if "press" in got:
                    net.press.copy_(got["press"])
        if a.rehearse:
            judged.scan()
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
            cursors[tp.key] = np.maximum(hi, cursors[tp.key])

    def state():
        return {"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": base + updates, "opt": opt.state_dict(), "adv_sd": adv_sd or 0.0, "prices": prices, "rows": rows,
                "budget": budget, "cursors": cursors, "learner_wall_seconds": s0.get("learner_wall_seconds", 0.0) + time.time() - t0}

    def pub():
        publish({"net": {k: v.detach().cpu() for k, v in net.state_dict().items()}, "updates": base + updates, "cfg": net.cfg}, pool / "policy.pt")

    t0 = t_pub = t_log = t_keep = time.time()
    pub()
    scan()
    t_scan = time.time()
    loader = Loader(tapes, kept, judged, a.rehearse, rng, B, T, P)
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
                with torch.autocast(dev.type, torch.bfloat16, enabled=half):
                    if not bt["pg"].all():
                        bt["mu"][:, P:P + T] = torch.where(bt["pg"][:, None, None], bt["mu"][:, P:P + T], own_policy(loaded, bt, P).to(bt["mu"].dtype))
                    h, views = unroll(net, bt, P, views=True)
                    l_d, depth, st_d = depth_loss(net, bt)
                    l_f, st = forecast_loss(net, h, bt, P, views=views, depth=depth)
                    l_rl, st_rl = rl_loss(net, th, bt, h, P, prices, a.gamma, a.lam, a.ent, a.kl, adv_sd or 1.0, depth, a.tilt)
                    l_p, st_p = plan_loss(net, th, h, bt, P, prices, a.gamma, depth)
                loss = a.forecast * l_f + l_rl + l_d + l_p
                for group, lr in zip(opt.param_groups, rates, strict=True):
                    group["lr"] = lr * min(1.0, (updates + 1) / 200)
                opt.zero_grad(set_to_none=True)
                if not torch.isfinite(loss):
                    acc["skipped"] += 1
                else:
                    loss.backward()
                    norms = [float(torch.nn.utils.clip_grad_norm_(g, 1.0)) for g in groups]
                    opt.step()
                    if st_rl["adv_sd_batch"] > 0:
                        adv_sd = st_rl["adv_sd_batch"] if adv_sd is None else 0.99 * adv_sd + 0.01 * st_rl["adv_sd_batch"]
                    updates, cnt, budget = updates + 1, cnt + 1, budget - B * T
                    for k, v in (st | st_d | st_rl | st_p | {"g_body": norms[0], "g_pi": norms[1], "g_v": norms[2], "g_d": norms[3]}).items():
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
                       "budget": round(budget), "kept": len(kept), "judged": len(judged), "way": round(float(net.way.norm()), 4)} | {k: round(v / max(cnt, 1), 5) for k, v in acc.items()}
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
    g.add_argument("--stuck", type=int, default=0, help="restart a game after this many ticks without a readable lives count (0: never)")
    g.add_argument("--restart-every", type=float, default=0.0, help="minutes between scheduled game restarts (0: none)")
    g.add_argument("--lineage", default="", help="save file every game starts from; what the bodies save is merged back")
    g.add_argument("--tape-cap", type=int, default=13500, help="ticks a tape's ring holds")
    g.add_argument("--archive", type=int, default=10, help="ticks between archived frames (0: none)")
    g.add_argument("--archive-size", type=int, default=96, help="width of an archived frame; a teacher is shown 320")
    g.add_argument("--plan", type=float, default=0.0, help="how far a look ahead leans the stick, in logits per sd of the pay over 1.6 s: the network rolls its own latent forward under each stick cell held that long and its forecast of the pay there leans the odds the pad is drawn from (the tape records the leaned odds)")
    g.add_argument("--seek", type=float, default=0.0, help="how far the same look ahead leans the stick toward what is new while the body is getting nowhere, in logits per unit of chance: for each stick cell held, the network says the chance that the picture 1.6, 3.2 and 6.4 s on is one the body has not seen in its last minute (a head on the rolled latent, fitted in the learner on the tapes' own frames); a cell's logit rises by the mean of the three chances less the mean over the cells, times how stale the present picture is (1 when it is one the body has had before in its last minute, 0 when it is new: the actor keeps its own last minute of pictures). A wall pushed or a spot stood on leans the stick away; a body that is getting somewhere is left to its policy. Without the staleness the lean pulled a learning fleet off its paid route; multiplying the odds by the chance trapped bodies at the file-select screen; striking only cells 0.4 under the best did nothing where the best cell reads 0.4 (R988-R993)")
    g.add_argument("--advice", type=float, default=0.0, help="how far the teacher's word on what to press leans the stick, in logits per unit of the read: at the end of every stretch it judges, the teacher says which way to push the stick to head for the next place (an hour on a clock face laid on the screen); scripts/teach.py refits a line per stick cell through the network's state to those hours and publishes it, and a cell's logit rises by that read less its mean over the cells. The tape records the leaned odds, so the policy takes the advice in and the lean can go")
    g.add_argument("--plan-half", type=int, default=0, help="1: only the even-numbered bodies look ahead, so the odd ones are the same session's control")
    g = ap.add_argument_group("learner")
    g.add_argument("--objective-pay", type=float, default=50.0, help="price of a rise of the game's objective counter")
    g.add_argument("--progress-pay", type=float, default=0.0, help="price of a unit of the game's progress counter")
    g.add_argument("--death-cost", type=float, default=0.0)
    g.add_argument("--hurt-cost", type=float, default=0.0, help="cost of a unit of health lost; with no positive pay beside it, a cost teaches waiting where nothing hurts")
    g.add_argument("--depth-pay", type=float, default=0.0, help="price of ten seconds nearer the deepest scene the lineage's play reaches, by the change of the depth read's way there from tick to tick; a way back costs what the way there paid")
    g.add_argument("--taught-pay", type=float, default=0.0, help="price of a stretch of play a teacher would call clearly nearer the goal, by the change from tick to tick of a line through the network's own state (pool/way.pt) that scripts/teach.py refits so that its rise over each stretch the teacher judged matches the judgement; a way back costs what the way there paid, and a change of scene pays nothing")
    g.add_argument("--far-pay", type=float, default=0.0, help="price of a place: the actor reads where the body is, in the numbers of the teacher's own list of places on the way, through the network's state (a line per place that scripts/teach.py refits from the teacher's judgements and publishes), and when one reading has held 2 s and is beyond the furthest the body has read since power-on, the tape takes an event worth the places gained. A place is paid once a power-on: standing in it, leaving it and coming back, or dying on the way to it earn nothing more")
    g.add_argument("--rehearse", type=int, default=0, help="windows of a batch that replay stretches the teacher judged (pool/taught), paid over the judged ticks what the teacher said of them, at the taught price, in place of the line's guess: the play a teacher called closer is practised again, and what it called further is unlearned")
    g.add_argument("--T", type=int, default=192, help="trained ticks of a window")
    g.add_argument("--burn", type=int, default=448, help="ticks of a window before the trained ones; with fewer than 384 the learner does not see what the actor saw")
    g.add_argument("--bs", type=int, default=12)
    g.add_argument("--ratio", type=float, default=4.0, help="trained ticks per settled tick of play")
    g.add_argument("--updates", type=int, default=0, help="stop after this many updates (0: no limit)")
    g.add_argument("--lr", type=float, default=3e-5, help="eyes and brain; at 1e-4 the lineage head's policy moved four times as far for the same forecast")
    g.add_argument("--pi-lr", type=float, default=5e-5, help="policy and credit head; at the critic's rate the credit head fits a short tape's noise as fast as its signal")
    g.add_argument("--v-lr", type=float, default=3e-4, help="critic and world model")
    g.add_argument("--forecast", type=float, default=1.0, help="weight of the forecast loss")
    g.add_argument("--gamma", type=float, default=0.995)
    g.add_argument("--lam", type=float, default=0.95)
    g.add_argument("--ent", type=float, default=3e-3)
    g.add_argument("--kl", type=float, default=1.0, help="cost of leaving the anchor's target: the odds the replayed decisions were played with, leaned by the credit head; it is what keeps the brain readable to the policy")
    g.add_argument("--tilt", type=float, default=10.0, help="how far the credit head leans that target, in logits per sd of advantage; the head is fitted on what was drawn less the played odds, so one tick's noise moves nothing")
    g.add_argument("--keep-min", type=float, default=30.0, help="minutes between checkpoints")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = args()
    learn(a) if a.learn else play(a)
