import hashlib
import io
from pathlib import Path

import numpy as np
import torch

from couch.adapter.fleet import SAVE, merge_saves
from couch.adapter.senses_base import EVENTS, NSC, weights_hash
from couch.configs import load

REPO = Path(__file__).resolve().parents[2]
CFG = load("sm64")
BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START", "R")
ACTION_MASK = np.array([b in CFG.get("action_buttons", BUTTONS) for b in BUTTONS], bool)
META_MASK = np.array([b in CFG.get("meta_buttons", ()) for b in BUTTONS], bool)
ROLE = {role: name for name, role in CFG["counters"].items()}
OBJECTIVE, PROGRESS, HURT = (EVENTS.index(k) for k in ("objective", "progress", "hurt"))
PERIOD = 3600.0


def fleet(n, sims, seed, rt=False, gpus=(0,), shards=8, restart_every=0):
    if rt:
        from couch.adapter.sm64_rt import RtFleet
        return RtFleet(n, sims, seed, gpus=gpus, buttons=BUTTONS, prefix=None)
    from couch.adapter.fleet import make
    return make(n, sims, seed, shards=min(shards, n), buttons=BUTTONS, prefix=None, gpus=gpus, restart_every=restart_every)


def trial_seeds(seed, count):
    from couch.adapter.sm64 import body_seed

    return np.asarray([body_seed(seed, i, False) for i in range(count)])


def matched_play(sims, seeds, gpus, names, pads, *, streaming_start=False, trace=None):
    """Fresh processes for training interventions, including repeated seeds."""
    from couch.adapter.fleet import Fleet
    from couch.adapter.sm64 import BUTTONS as native

    cols = [1 + native.index(k) for k in names]
    full = np.zeros((len(seeds), len(native)+1), dtype=np.int64)
    env = Fleet(len(seeds), sims, None, gpus=gpus, legacy_boot=False, seeds=seeds)
    try:
        if trace is not None:
            trace(env.sims)
        if streaming_start:
            # RtGame applies the neutral ARM packet before its first observation.
            for sim in env.sims:
                sim._send(0, 0, 0, 1)
        for batch in pads.transpose(1, 0, 2):
            yield env.recv()
            full[:, 0] = batch[:, 0]
            full[:, cols] = 2 * batch[:, 1:]
            env.send(full)
        if trace is not None:
            env.recv()  # Drain the final ACTFRAME without issuing another request.
    finally:
        env.close()


def copy_initial_save(source, sims, count, first=0):
    source = source.resolve(strict=True)
    data = source.read_bytes()
    if len(data) != 512:
        raise ValueError(f"expected a 512-byte SM64 game save: {source}")
    digest = hashlib.sha256(data).hexdigest()
    for i in range(first, first + count):
        dest = sims / f"sim{i}" / SAVE
        dest.parent.mkdir(parents=True, exist_ok=False)
        with dest.open("xb") as f:
            f.write(data)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise OSError(f"initial save copy differs from source: {dest}")
    return dict(initial_save=str(source), initial_save_sha256=digest)


def objective_reader(device):
    from couch.agent.hud import Reader

    cfg = CFG["senses"]
    reader = Reader(REPO / cfg["dir"] / cfg["reader"], device)

    def read(frames):
        counts = reader(frames)[ROLE["objective"]].astype(float)
        counts[counts < 0] = np.nan
        return counts

    return read


class Saves:
    def __init__(self, sims, n, lineage=""):
        self.sims, self.n, self.lineage = Path(sims), n, lineage

    def start(self):
        if self.lineage:
            for i in range(self.n):
                merge_saves([self.lineage, self.sims / f"sim{i}" / SAVE], self.sims / f"sim{i}" / SAVE)
        paths = (self.sims / f"sim{i}" / SAVE for i in range(self.n))
        return [hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None for p in paths]

    def merge(self):
        return merge_saves([self.lineage] + sorted(self.sims.glob(f"sim*/{SAVE}")), self.lineage) if self.lineage else None


class Judge:
    def __init__(self, run):
        self.dir, self.rows, self.k0 = Path(run) / "telem", [], 0
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, tel):
        if not self.rows:
            self.k0 = t
        row = dict(level=tel["level"].astype(np.int16), pos=np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32), health=tel["health"].astype(np.int16),
                   action=tel["action"].astype(np.uint32), stars=tel["stars"].astype(np.int16))
        names = tel.keys() if isinstance(tel, dict) else tel.dtype.names
        if "cam_yaw" in names:
            row["cam_yaw"] = tel["cam_yaw"].astype(np.int16)
        if "cam" in names and "focus" in names:
            row["cam"], row["focus"] = tel["cam"].astype(np.float32), tel["focus"].astype(np.float32)
        self.rows.append(row)
        if len(self.rows) >= 600:
            self.flush()

    def flush(self):
        if self.rows:
            np.savez(self.dir / f"t{self.k0:08d}.npz", **{k: np.stack([r[k] for r in self.rows]) for k in self.rows[0] if all(k in r for r in self.rows)})
            self.rows = []


class Gauges:
    def __init__(self, n):
        self.n = n
        self.health, self.lives, self.t_restart, self.life0 = np.full(n, -1.0), np.full(n, -1.0), np.zeros(n), np.full(n, -1)

    def step(self, t, first, dark, sensed, lives, progress, objective, start):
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
        sc[:, 4], sc[:, 5] = np.clip(progress, 0, 100) / 100.0, np.clip(objective, 0, 120) / 120.0
        sc[:, 6] = np.clip(t - self.t_restart, 0, PERIOD) / PERIOD
        sc[:, 7] = np.clip(t - np.asarray(start), 0, PERIOD) / PERIOD
        return sc


class Senses:
    def __init__(self, n, dev):
        from couch.agent.climb import Sense
        from couch.agent.hud import Health, Ledger, MeterReader, Pain, Reader
        from couch.agent.replay import Tokens
        from couch.perception.encoder import Eyes
        cfg = CFG["senses"]
        root = REPO / cfg["dir"]
        self.n = n
        self.eyes = Eyes(dev, batch_size=n)
        self.tokens = Tokens().to(dev)
        self.tokens.load_state_dict({k[7:]: v for k, v in torch.load(root / cfg["tokens"], map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        self.lives, self.counters = Reader(str(root / cfg["lives"]), dev), Reader(str(root / cfg["reader"]), dev)
        self.health = Health().to(dev).eval()
        self.health.load_state_dict({"gate": torch.zeros(())} | dict(torch.load(root / cfg["health"], map_location=dev, weights_only=False)["health"]))
        meter = (REPO / cfg["meter"]).read_bytes() if cfg.get("meter") else None
        self.meter = MeterReader(io.BytesIO(meter)) if meter is not None else None
        encoder = self.eyes.encoder.model.config
        self.identity = [encoder.name_or_path, getattr(encoder, "_commit_hash", None), *[weights_hash(m.state_dict()) for m in (self.tokens, self.lives.head, self.counters.head, self.health)],
                         hashlib.sha256(meter).hexdigest() if meter is not None else None]
        self.sense, self.ledger, self.pain, self.gauges = Sense(n, 0.1252), Ledger(n), Pain(n), Gauges(n)
        self.last, self.shown, self.first, self.dark, self.objective = None, None, None, None, (None, None)

    @torch.no_grad()
    def observe(self, frames):
        tok = self.tokens.encode(self.eyes(frames)[0])
        lum = frames[:, ::4, ::4].reshape(self.n, -1).mean(1)
        dark = (lum < 24) | (lum > 250)
        return tok, np.where(dark, -1, self.lives(frames)[ROLE["loss"]]), dark, self.counters(frames)

    def warm(self, frame_hw):
        tok = self.observe(np.full((self.n, *frame_hw, 3), 127, np.uint8))[0]
        self.health.read(tok)
        return tok

    def look(self, t, frames, first, start):
        tok, lives, dark, rd = self.observe(frames)
        ended = self.sense.step(t, dark, lives, tok.float().mean((1, 2)).cpu().numpy(), first)
        same = np.zeros(self.n, bool) if self.last is None else (tok == self.last).flatten(1).all(1).cpu().numpy()
        self.last, lit = tok, ~np.asarray(dark, bool)
        self.ledger.reset(first)
        sensed = self.health.read(tok).cpu().numpy()
        sc = self.gauges.step(t, first, dark, sensed, lives, self.ledger.coin_ref, self.ledger.star_ref, start).astype(np.float16)
        deaths = [(int(e["a"]), int(e["body"])) for e in ended if e["kind"] == "death" and not e.get("gameover")]
        before, events, levels = self.ledger.star_ref.copy(), [], []
        visible = rd["shown"][:, 1] & lit
        for i, row, kind, c in self.ledger.step(t, rd[ROLE["progress"]], rd[ROLE["objective"]], visible, dark | same, with_levels=True):
            events.append((int(row), int(i), PROGRESS, float(c)) if kind == "coin" else (int(row), int(i), OBJECTIVE, 1.0))
            if kind != "coin":
                levels.append((int(row), int(i), int(c)))
        self.objective = (before, self.ledger.star_ref.copy())
        self.shown, self.first, self.dark = frames.copy() if self.meter is not None else None, np.asarray(first, bool).copy(), np.asarray(dark, bool).copy()
        if self.meter is None:
            events += self.hurt(t, sensed)
        return dict(tok=tok, lit=lit, sc=sc, deaths=deaths, events=events, levels=levels, unreadable=np.asarray(lives) < 0)

    def hurt(self, t, level):
        lost, back = self.pain.step(level, self.first, self.dark)
        return [(t - int(back[i]), int(i), HURT, float(lost[i])) for i in np.flatnonzero(lost)]

    def late(self, t):
        return self.hurt(t, self.meter(self.shown)) if self.meter is not None else []

    def settled(self, t, oldest, start):
        return [min(u, max(0, t + 2 - self.pain.hold), self.sense.sure(i, t, max(oldest, start[i]))) for i, u in enumerate(self.ledger.settled(t, oldest))]

    def pending(self):
        return [{"body": i, "at": int(at), "count": int(v)} for i, rows in enumerate(self.ledger.pending) for v, at in rows]
