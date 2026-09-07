"""The pilot: the learned controller, one goal-conditioned policy for the whole game.

Its goal is a point on the screen (the mind's ring, carried by the background homographies) and where the
body's feet are; its inputs are the last two thumbnails, the frozen eye feature and that geometry (not the
previous action: live, an idle previous action taught it to stay idle); its output is a CHUNK of the next few
decisions for every pad head and a temporal-distance head. A GRU carries context within a destination.

It learns from the agent's own replay, off-policy, with no reward: hindsight goal-conditioned supervised
learning. A window of T decisions is a demonstration of how to reach the place the feet stood k decisions later,
carried back into each frame; the actions executed are the targets. Windows that reached their goal faster than
the distance head expects are weighted up (WGCSL), and windows the mind's judgements credited (a scene change
that was progress) are weighted by their valence. The servo is the teacher: its walks are the first
demonstrations, the pilot's own walks join them, and the navigator hands the pilot goals as its arrival rate
catches up.
"""

from __future__ import annotations

import copy
import queue
import threading
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agent.gamespec import ActionSpace
from agent.replay import KIND_REACH

CHUNK = 4
DIST_EDGES = (2, 4, 8, 16, 32, 64)     # buckets: <=2, <=4, ..., <=64, >64
DIST_CENTERS = (1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0)
UNIMIX = 0.01
FIRST_PERSON_FEET = (0.5, 0.9)         # where an unknown body is assumed, so geometry stays finite
GEO_DIM = 12


def dist_bucket(k: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.array(DIST_EDGES), k, side="left")


def geometry(goal: torch.Tensor, feet: torch.Tensor, known: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
    """(B,2),(B,2),(B,),(B,) -> (B,GEO_DIM): goal, feet, error, its length and direction, body known, goal kind."""
    feet = torch.where(known[:, None] > 0.5, feet, torch.tensor(FIRST_PERSON_FEET, device=feet.device))
    err = goal - feet
    n = err.norm(dim=-1, keepdim=True)
    kind_oh = F.one_hot(kind.long().clamp(0, 1), 2).float()
    return torch.cat([goal, feet, err, n, err / (n + 1e-3), known[:, None].float(), kind_oh], dim=-1)


class _ThumbCNN(nn.Module):
    """Two stacked 45x80 colour thumbnails -> features."""

    def __init__(self, out: int = 128) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(6, 16, 5, stride=2, padding=2)     # 23x40
        self.c2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)    # 12x20
        self.c3 = nn.Conv2d(32, 32, 3, stride=2, padding=1)    # 6x10
        self.fc = nn.Linear(32 * 6 * 10, out)

    def forward(self, x_u8: torch.Tensor) -> torch.Tensor:
        x = x_u8.permute(0, 3, 1, 2).float() / 255.0
        x = F.relu(self.c1(x))
        x = F.relu(self.c2(x))
        x = F.relu(self.c3(x))
        return F.relu(self.fc(torch.flatten(x, 1)))


class Pilot(nn.Module):
    def __init__(self, space: ActionSpace, feat_dim: int, *, eye_proj: int = 128, thumb_proj: int = 128,
                 geo_proj: int = 64, gru: int = 256, chunk: int = CHUNK, use_thumb: bool = True) -> None:
        super().__init__()
        self.space = space
        self.axis = space.axis
        self.D = int(feat_dim)
        self.chunk = int(chunk)
        self.gru_dim = int(gru)
        self.unimix = UNIMIX
        self.use_thumb = bool(use_thumb)
        self.eye = nn.Sequential(nn.Linear(self.D, eye_proj), nn.LayerNorm(eye_proj), nn.ReLU())
        self.geo = nn.Sequential(nn.Linear(GEO_DIM, geo_proj), nn.ReLU(), nn.Linear(geo_proj, geo_proj), nn.ReLU())
        self.thumb = _ThumbCNN(thumb_proj) if self.use_thumb else None
        zin = eye_proj + geo_proj + (thumb_proj if self.use_thumb else 0)
        self.gru = nn.GRU(zin, gru, batch_first=False)
        sizes = list(space.sizes) * self.chunk
        self.head_sizes = sizes
        self.out_all = nn.Linear(gru, sum(sizes))          # one fused layer for all chunk x pad heads
        self.dist = nn.Sequential(nn.Linear(gru + geo_proj, 128), nn.ReLU(), nn.Linear(128, len(DIST_EDGES) + 1))
        nn.init.orthogonal_(self.out_all.weight, gain=0.01)
        nn.init.zeros_(self.out_all.bias)
        self.register_buffer("dist_centers", torch.tensor(DIST_CENTERS))
        S = max(sizes)
        offsets = np.cumsum([0] + sizes[:-1])
        idx = np.minimum(offsets[:, None] + np.arange(S)[None, :], sum(sizes) - 1)
        mask = np.arange(S)[None, :] < np.array(sizes)[:, None]
        self.register_buffer("head_idx", torch.tensor(idx, dtype=torch.long))            # (H,S)
        self.register_buffer("head_mask", torch.tensor(mask, dtype=torch.bool))          # (H,S)
        self.register_buffer("head_k", torch.tensor(sizes, dtype=torch.float32))         # (H,)

    @property
    def n_heads(self) -> int:
        return self.space.n_heads

    def initial_state(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(1, batch, self.gru_dim, device=device)

    def _inputs(self, feat, thumbs, goal, feet, known, kind) -> tuple[torch.Tensor, torch.Tensor]:
        """All (B,...). Returns z (B,zin) and the geometry projection (B,G)."""
        g = self.geo(geometry(goal.float(), feet.float(), known.float(), kind))
        parts = [self.eye(feat.float()), g]
        if self.use_thumb:
            parts.append(self.thumb(thumbs))
        return torch.cat(parts, dim=-1), g

    def _padded_logits(self, out: torch.Tensor) -> torch.Tensor:
        """(B,H,S) logits with -inf padding beyond each head's size."""
        big = self.out_all(out)
        padded = big[:, self.head_idx]
        return padded.masked_fill(~self.head_mask[None], float("-inf"))

    def chunk_logits(self, out: torch.Tensor) -> list[torch.Tensor]:
        """Per-head logits (chunk-major: m*n_heads + i), split from the fused layer."""
        return list(torch.split(self.out_all(out), self.head_sizes, dim=-1))

    def expected_distance(self, out: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        p = F.softmax(self.dist(torch.cat([out, g], -1)), -1)
        return (p * self.dist_centers).sum(-1)

    @torch.no_grad()
    def act(self, feat, thumbs, goal, feet, known, kind, h, *, deterministic: bool = False, temperature: float = 1.0):
        """One decision for B instances: chunks (B,C,n_heads) int64, expected distance (B,), h."""
        z, g = self._inputs(feat, thumbs, goal, feet, known, kind)
        out, h = self.gru(z[None], h)
        out = out[0]
        lg = self._padded_logits(out) / max(1e-3, temperature)
        p = F.softmax(lg, -1) * (1.0 - self.unimix) + self.head_mask[None] * (self.unimix / self.head_k)[None, :, None]
        lsm = torch.log(p.clamp_min(1e-30)).masked_fill(~self.head_mask[None], float("-inf"))
        if deterministic:
            a = lsm.argmax(-1)
        else:
            u = torch.rand(*lsm.shape, device=lsm.device).clamp_(1e-10, 1.0)
            a = (lsm - torch.log(-torch.log(u))).argmax(-1)
        return a.reshape(feat.shape[0], self.chunk, self.n_heads), self.expected_distance(out, g), h

    def forward_seq(self, feat, thumbs, goal, feet, known, kind, first, h0):
        """Sequences (T,B,...). Returns gru out (T,B,G) and the geometry projection (T,B,geo)."""
        T, B = feat.shape[:2]
        flat = lambda x: x.reshape(T * B, *x.shape[2:])  # noqa: E731
        z, g = self._inputs(flat(feat), flat(thumbs) if thumbs is not None else None, flat(goal), flat(feet),
                            flat(known), flat(kind))
        z = z.reshape(T, B, -1)
        outs, h = [], h0
        for t in range(T):
            h = h * (1.0 - first[t])[None, :, None]
            o, h = self.gru(z[t:t + 1], h)
            outs.append(o[0])
        return torch.stack(outs), g.reshape(T, B, -1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ------------------------------------------------------------------------------------------- learning
class Background:
    """Trains a learner (``batch()``, ``update(b)``, ``last``) in the background: a producer thread assembles
    batches (gathers from the replay and host-to-device copies are most of an update's time) and a loop thread
    applies them at ``updates_per_s``. Errors land in the learner's own ``last``."""

    def __init__(self, learner, updates_per_s: float, name: str) -> None:
        self.learner = learner
        self.period = 1.0 / max(0.1, float(updates_per_s))
        self.name = name
        self._stop = False
        self.q: queue.Queue = queue.Queue(maxsize=2)

    def _produce(self) -> None:
        while not self._stop:
            try:
                b = self.learner.batch()
            except Exception as e:  # noqa: BLE001
                self.learner.last = {"error": repr(e)}
                b = None
            if b is None:
                time.sleep(0.5)
                continue
            while not self._stop:
                try:
                    self.q.put(b, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def _loop(self) -> None:
        while not self._stop:
            t0 = time.time()
            try:
                b = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                st = self.learner.update(b)
            except Exception as e:  # noqa: BLE001
                self.learner.last = {"error": repr(e)}
                st = None
            dt = time.time() - t0
            if st is not None and dt < self.period:
                time.sleep(self.period - dt)

    def start(self) -> "Background":
        self._stop = False
        threading.Thread(target=self._produce, name=f"{self.name}-batch", daemon=True).start()
        self._thread = threading.Thread(target=self._loop, name=self.name, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=10.0)


@dataclass
class HindsightConfig:
    lr: float = 3e-4
    batch: int = 64            # windows
    T: int = 8                 # decisions per window
    k_min: int = 2
    k_max: int = 24
    geometric: float = 0.2     # k ~ geometric (mean ~5), clipped: short hops, where the action is determined by
                               # (here, goal) rather than by a plan
    mix: tuple = (0.6, 0.2, 0.2)   # ring / reservoir / valued
    idle_weight: float = 0.5   # rows whose target stick is neutral (standing while the mind looks) count this much
    dist_coef: float = 0.5
    wgcsl: bool = True         # reachability-advantage weights
    w_clip: tuple = (0.25, 4.0)
    max_grad_norm: float = 1.0
    updates_per_s: float = 5.0     # the learner shares the interpreter with the loop: each update/s costs ~3% of its rate
    ready_updates: int = 300       # the navigator may hand the pilot goals after this many updates ...
    ready_margin: float = 0.10     # ... once its stick accuracy on MOVING rows beats shuffled goals by this much


class Hindsight:
    """Trains a Pilot from the Replay in a background thread; hands out an actor copy refreshed after each update."""

    def __init__(self, pilot: Pilot, replay, device, cfg: HindsightConfig | None = None, actor_device=None) -> None:
        self.pilot = pilot
        self.replay = replay
        self.device = device
        self.actor_device = actor_device if actor_device is not None else device
        self.cfg = cfg or HindsightConfig()
        self.opt = torch.optim.Adam(pilot.parameters(), lr=self.cfg.lr)
        self.actor = copy.deepcopy(pilot).to(self.actor_device).eval()
        self.lock = threading.Lock()
        self.updates = 0
        self.last: dict = {}
        self.space = pilot.space
        self.acc_shuffled = -1.0
        self._stop = False
        self._thread: threading.Thread | None = None
        # zero-copy views of the replay's stores: torch gathers run without the interpreter lock, so the batch
        # producer thread does not stall the fast loop the way numpy's fancy indexing did
        self._feat = torch.from_numpy(replay.feat)
        self._thumb = torch.from_numpy(replay.thumb)

    @property
    def ready(self) -> bool:
        """The pilot has learned something goal-directed: on rows where the stick moved, accuracy on true goals
        beats accuracy on shuffled goals (idle rows are predictable without any goal)."""
        cfg = self.cfg
        return (self.updates >= cfg.ready_updates
                and self.last.get("acc_move", 0.0) - self.last.get("acc_move_shuffled_goal", 1.0) >= cfg.ready_margin)

    def batch(self):
        cfg = self.cfg
        rp = self.replay
        s = rp.sample(cfg.batch, cfg.T, k_min=cfg.k_min, k_max=cfg.k_max, geometric=cfg.geometric,
                      chunk=self.pilot.chunk, mix=cfg.mix)
        if s is None:
            return None
        dev = self.device
        B, T = s.rows.shape
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev, non_blocking=True)  # noqa: E731
        rows = torch.from_numpy(s.rows.reshape(-1))
        feat = self._feat.index_select(0, rows).to(dev, non_blocking=True).float().reshape(B, T, -1).permute(1, 0, 2)
        thumbs = None
        if self.pilot.use_thumb:
            th = torch.cat([self._thumb.index_select(0, torch.from_numpy(s.prev.reshape(-1))),
                            self._thumb.index_select(0, rows)], dim=-1)
            thumbs = th.to(dev, non_blocking=True).reshape(B, T, *th.shape[1:]).permute(1, 0, 2, 3, 4)
        feet = rp.feet[s.rows].astype(np.float32)
        known = np.isfinite(feet).all(axis=2).astype(np.float32)
        feet = np.where(known[..., None] > 0, feet, np.array(FIRST_PERSON_FEET, np.float32))
        acts = to(rp.action[s.act_rows].astype(np.int64)).permute(1, 0, 2, 3)                 # (T,B,C,n)
        amask = to(s.act_mask).permute(1, 0, 2) * to(s.goal_ok.astype(np.float32)).permute(1, 0)[:, :, None]
        first = torch.zeros(T, B, device=dev)
        first[0] = 1.0
        return dict(feat=feat, thumbs=thumbs, goal=to(s.goal).permute(1, 0, 2), feet=to(feet).permute(1, 0, 2),
                    known=to(known).permute(1, 0), kind=to(np.repeat(s.kind[None], T, 0)),
                    first=first, acts=acts, amask=amask, k_rem=to(s.k_rem).permute(1, 0), weight=to(s.weight),
                    source=s.source)

    def update(self, b=None) -> dict | None:
        """One gradient step on a batch (assembled here, or handed in by the prefetch thread)."""
        if b is None:
            b = self.batch()
        if b is None:
            return None
        cfg = self.cfg
        pilot = self.pilot
        pilot.train()
        T, B = b["feat"].shape[:2]
        h0 = pilot.initial_state(B, self.device)
        out, g = pilot.forward_seq(b["feat"], b["thumbs"], b["goal"], b["feet"], b["known"], b["kind"], b["first"], h0)
        row_ok = (b["amask"].sum(-1) > 0).float()                                          # (T,B) rows with a goal
        # distance head (and the reachability weights it yields)
        d_logits = pilot.dist(torch.cat([out, g], -1))                                       # (T,B,K)
        d_target = torch.from_numpy(dist_bucket(b["k_rem"].cpu().numpy().reshape(-1))).to(self.device)
        d_loss = F.cross_entropy(d_logits.reshape(T * B, -1), d_target, reduction="none").reshape(T, B)
        d_loss = (d_loss * row_ok).sum() / row_ok.sum().clamp_min(1.0)
        with torch.no_grad():
            d_pred = (F.softmax(d_logits, -1) * pilot.dist_centers).sum(-1)
            w_adv = torch.exp((d_pred - b["k_rem"].float()) / 8.0).clamp(*cfg.w_clip) if cfg.wgcsl else torch.ones_like(d_pred)
            idle = (b["acts"][:, :, 0, pilot.axis] == 0).float()
            w = w_adv * b["weight"][None, :] * (1.0 - (1.0 - cfg.idle_weight) * idle)
            w = w / w.mean().clamp_min(1e-6)
        # chunk imitation
        logits = pilot.chunk_logits(out)
        n = pilot.n_heads
        ce = torch.zeros(T, B, device=self.device)
        acc_first = acc_move = 0.0
        stick0 = b["acts"][:, :, 0, pilot.axis]
        m0 = b["amask"][:, :, 0]
        moving = m0 * (stick0 != 0).float()
        for m in range(pilot.chunk):
            for i in range(n):
                lg = logits[m * n + i]
                tgt = b["acts"][:, :, m, i]
                ce_h = F.cross_entropy(lg.reshape(T * B, -1), tgt.reshape(-1), reduction="none").reshape(T, B)
                ce = ce + ce_h * b["amask"][:, :, m]
                if m == 0 and i == pilot.axis:
                    with torch.no_grad():
                        hit = (lg.argmax(-1) == tgt).float()
                        acc_first = float((hit * m0).sum() / m0.sum().clamp_min(1))
                        acc_move = float((hit * moving).sum() / moving.sum().clamp_min(1))
        ce = ce / b["amask"].sum(-1).clamp_min(1.0)
        chunk_loss = (ce * w * row_ok).sum() / row_ok.sum().clamp_min(1.0)
        loss = chunk_loss + cfg.dist_coef * d_loss
        if self.updates % 10 == 0:
            with torch.no_grad():
                perm = torch.randperm(B, device=self.device)
                out_s, _ = pilot.forward_seq(b["feat"], b["thumbs"], b["goal"][:, perm], b["feet"], b["known"],
                                             b["kind"], b["first"], h0)
                hit = (pilot.chunk_logits(out_s)[pilot.axis].argmax(-1) == stick0).float()
                self.acc_shuffled = float((hit * m0).sum() / m0.sum().clamp_min(1))
                self.acc_move_shuffled = float((hit * moving).sum() / moving.sum().clamp_min(1))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pilot.parameters(), cfg.max_grad_norm)
        self.opt.step()
        self.updates += 1
        with torch.no_grad():
            stats = {"loss": float(loss.detach()), "chunk": float(chunk_loss.detach()), "dist": float(d_loss.detach()),
                     "acc_stick": acc_first, "acc_stick_shuffled_goal": self.acc_shuffled,
                     "acc_move": acc_move, "acc_move_shuffled_goal": getattr(self, "acc_move_shuffled", -1.0),
                     "acc_dist": float(((d_logits.argmax(-1).reshape(-1) == d_target).float() * row_ok.reshape(-1)).sum()
                                       / row_ok.sum().clamp_min(1)),
                     "goal_rows": float(row_ok.mean()), "w_mean_adv": float(w_adv.mean()),
                     "src_ring": float((b["source"] == 0).mean()), "src_valued": float((b["source"] == 2).mean()),
                     "updates": self.updates}
        with self.lock:
            self.actor.load_state_dict({k: v.to(self.actor_device, non_blocking=True) for k, v in pilot.state_dict().items()})
        self.last = stats
        return stats

    # -- background training ---------------------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is None:
            self._thread = Background(self, self.cfg.updates_per_s, "hindsight").start()

    def stop(self) -> None:
        if self._thread is not None:
            self._thread.stop()
            self._thread = None

    def state(self) -> dict:
        return {"pilot": self.pilot.state_dict(), "opt": self.opt.state_dict(), "updates": self.updates,
                "last": {k: v for k, v in self.last.items() if isinstance(v, (int, float))}, "cfg": self.cfg.__dict__}

    def load(self, st: dict) -> None:
        self.pilot.load_state_dict(st["pilot"])
        try:
            self.opt.load_state_dict(st["opt"])
        except Exception:  # noqa: BLE001
            pass
        self.updates = int(st.get("updates", 0))
        self.last = dict(st.get("last", {}))
        with self.lock:
            self.actor.load_state_dict(self.pilot.state_dict())


class PilotActor:
    """The pilot as the navigator sees it: one decision at a time, a recurrent state per instance."""

    def __init__(self, learner: Hindsight, n: int, device, *, temperature: float = 0.5) -> None:
        self.learner = learner
        self.device = device
        self.temperature = float(temperature)
        self.h = learner.actor.initial_state(int(n), device)
        self.space = learner.space

    @property
    def ready(self) -> bool:
        return self.learner.ready

    def reset(self, i: int) -> None:
        self.h[:, i].zero_()

    @torch.no_grad()
    def decide(self, i: int, feat, thumbs2, goal, feet, kind: int) -> tuple[np.ndarray, float]:
        """One chunk (C,n_heads) for instance i from its current frame, and the pilot's expected decisions to go."""
        actor = self.learner.actor
        dev = self.device
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)[None]  # noqa: E731
        known = feet is not None and np.isfinite(np.asarray(feet, dtype=np.float64)).all()
        with self.learner.lock:
            chunk, dist, h = actor.act(t(feat), t(thumbs2, torch.uint8), t(goal), t(feet if known else FIRST_PERSON_FEET),
                                       torch.tensor([1.0 if known else 0.0], device=dev),
                                       torch.tensor([int(kind)], device=dev), self.h[:, i:i + 1], temperature=self.temperature)
        self.h[:, i:i + 1] = h
        return chunk[0].cpu().numpy(), float(dist[0])


__all__ = ["Pilot", "Hindsight", "HindsightConfig", "PilotActor", "CHUNK", "DIST_EDGES", "dist_bucket", "geometry",
           "KIND_REACH"]
