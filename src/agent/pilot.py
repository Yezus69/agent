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

A second objective learns the camera-compensated movement caused by the actual pad over one or two decisions.
A small global control model learns first; a regularised visual residual can explain changes of context. Held-out
movement chooses which model to deploy. The controller then scores the learned effects of candidate stick actions
against the live screen goal, while the hindsight policy supplies the other buttons. Both models learn by backprop.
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
from agent.replay import ARM_PROGRAM, ARM_REFLEX, KIND_REACH, N_KINDS

CHUNK = 4
DIST_EDGES = (2, 4, 8, 16, 32, 64)     # buckets: <=2, <=4, ..., <=64, >64
DIST_CENTERS = (1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0)
UNIMIX = 0.01
FIRST_PERSON_FEET = (0.5, 0.9)         # where an unknown body is assumed, so geometry stays finite
GEO_DIM = 10 + N_KINDS


def dist_bucket(k: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.array(DIST_EDGES), k, side="left")


def geometry(goal: torch.Tensor, feet: torch.Tensor, known: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
    """(B,2),(B,2),(B,),(B,) -> (B,GEO_DIM): goal, feet, error, its length and direction, body known, goal kind."""
    feet = torch.where(known[:, None] > 0.5, feet, torch.tensor(FIRST_PERSON_FEET, device=feet.device))
    err = goal - feet
    n = err.norm(dim=-1, keepdim=True)
    kind_oh = F.one_hot(kind.long().clamp(0, N_KINDS - 1), N_KINDS).float()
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
        self.eye_dim, self.geo_dim = int(eye_proj), int(geo_proj)
        self.eye = nn.Sequential(nn.Linear(self.D, eye_proj), nn.LayerNorm(eye_proj), nn.ReLU())
        self.geo = nn.Sequential(nn.Linear(GEO_DIM, geo_proj), nn.ReLU(), nn.Linear(geo_proj, geo_proj), nn.ReLU())
        self.thumb = _ThumbCNN(thumb_proj) if self.use_thumb else None
        zin = eye_proj + geo_proj + (thumb_proj if self.use_thumb else 0)
        self.gru = nn.GRU(zin, gru, batch_first=False)
        sizes = list(space.sizes) * self.chunk
        self.head_sizes = sizes
        self.out_all = nn.Linear(gru, sum(sizes))          # one fused layer for all chunk x pad heads
        self.goal_out = nn.Linear(geo_proj, sum(sizes), bias=False)
        self.motion = nn.Sequential(nn.Linear(zin - geo_proj + 3 + space.onehot_dim, 128), nn.ReLU(),
                                    nn.Linear(128, 2))
        self.control_effect = nn.Linear(space.onehot_dim, 2, bias=False)
        self.register_buffer("effect_seen", torch.zeros(space.sizes[self.axis]))
        self.dist = nn.Sequential(nn.Linear(gru + geo_proj, 128), nn.ReLU(), nn.Linear(128, len(DIST_EDGES) + 1))
        nn.init.orthogonal_(self.out_all.weight, gain=0.01)
        nn.init.zeros_(self.out_all.bias)
        nn.init.zeros_(self.goal_out.weight)              # a new goal path preserves an existing checkpoint
        nn.init.zeros_(self.motion[-1].weight)
        nn.init.zeros_(self.motion[-1].bias)
        nn.init.zeros_(self.control_effect.weight)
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

    def _padded_logits(self, out: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """(B,H,S) logits with -inf padding beyond each head's size."""
        big = self.out_all(out) + self.goal_out(g)
        padded = big[:, self.head_idx]
        return padded.masked_fill(~self.head_mask[None], float("-inf"))

    def chunk_logits(self, out: torch.Tensor, g: torch.Tensor) -> list[torch.Tensor]:
        """Per-head logits (chunk-major: m*n_heads + i), split from the fused layer."""
        return list(torch.split(self.out_all(out) + self.goal_out(g), self.head_sizes, dim=-1))

    def expected_distance(self, out: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        p = F.softmax(self.dist(torch.cat([out, g], -1)), -1)
        return (p * self.dist_centers).sum(-1)

    def effects(self, z, feet, known, actions, *, return_residual: bool = False, contextual: bool = True):
        """Learned movement in hundredths of screen width per decision; the goal is excluded from this model."""
        controls = torch.cat([F.one_hot(actions[..., i], size) for i, size in enumerate(self.space.sizes)], -1)
        base = self.control_effect(controls.float())
        if not contextual:
            return base
        context = torch.cat([z[..., :self.eye_dim], z[..., self.eye_dim + self.geo_dim:], feet,
                             known[..., None], controls.float()], -1)
        residual = self.motion(context)
        prediction = base + residual
        return (prediction, residual) if return_residual else prediction

    @torch.no_grad()
    def act(self, feat, thumbs, goal, feet, known, kind, h, *, deterministic: bool = False,
            temperature: float = 1.0, use_effect: bool = False, effect_context: bool = True, aspect: float = 45 / 80):
        """One decision for B instances: chunks (B,C,n_heads) int64, expected distance (B,), h."""
        z, g = self._inputs(feat, thumbs, goal, feet, known, kind)
        out, h = self.gru(z[None], h)
        out = out[0]
        lg = self._padded_logits(out, g) / max(1e-3, temperature)
        p = F.softmax(lg, -1) * (1.0 - self.unimix) + self.head_mask[None] * (self.unimix / self.head_k)[None, :, None]
        lsm = torch.log(p.clamp_min(1e-30)).masked_fill(~self.head_mask[None], float("-inf"))
        if deterministic:
            a = lsm.argmax(-1)
        else:
            u = torch.rand(*lsm.shape, device=lsm.device).clamp_(1e-10, 1.0)
            a = (lsm - torch.log(-torch.log(u))).argmax(-1)
        a = a.reshape(feat.shape[0], self.chunk, self.n_heads)
        if use_effect:
            B, C, A = len(feat), self.chunk, self.space.sizes[self.axis]
            candidates = a[:, :, None].expand(B, C, A, self.n_heads).clone()
            candidates[..., self.axis] = torch.arange(A, device=feat.device)
            effects = self.effects(z[:, None, None].expand(B, C, A, -1),
                                   feet[:, None, None].expand(B, C, A, -1),
                                   known[:, None, None].expand(B, C, A), candidates, contextual=effect_context)
            error = (goal - feet) * torch.tensor([100.0, 100.0 * aspect], device=feat.device)
            # Expected reduction of squared target error, normalised to a movement-sized logit.
            score = ((2 * error[:, None, None] * effects - effects.square()).sum(-1)
                     / (2 * error.norm(dim=-1)[:, None, None].clamp_min(1.0)))
            score = score.masked_fill(self.effect_seen[None, None] < 32, -1e9)
            a[..., self.axis] = score.argmax(-1)
        return a, self.expected_distance(out, g), h

    def forward_seq(self, feat, thumbs, goal, feet, known, kind, first, h0):
        """Sequences (T,B,...). Returns recurrent states, goal projections and the encoded observations."""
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
        return torch.stack(outs), g.reshape(T, B, -1), z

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
    motion_coef: float = 1.0
    effect_lr: float = 1e-2       # the small global control model must learn before a visual residual memorises rows
    wgcsl: bool = True         # reachability-advantage weights
    w_clip: tuple = (0.25, 4.0)
    max_grad_norm: float = 1.0
    updates_per_s: float = 5.0     # the learner shares the interpreter with the loop: each update/s costs ~3% of its rate
    ready_updates: int = 300       # the navigator may hand the pilot goals after this many updates ...
    ready_margin: float = 0.10     # ... once held-out MOVING-row accuracy beats matched shuffled goals by this much
    ready_acc: float = 0.45


class Hindsight:
    """Trains a Pilot from the Replay in a background thread; hands out an actor copy refreshed after each update."""

    def __init__(self, pilot: Pilot, replay, device, cfg: HindsightConfig | None = None, actor_device=None) -> None:
        self.pilot = pilot
        self.replay = replay
        self.device = device
        self.actor_device = actor_device if actor_device is not None else device
        self.cfg = cfg or HindsightConfig()
        self.opt = torch.optim.Adam([
            {"params": [p for name, p in pilot.named_parameters() if not name.startswith("control_effect.")]},
            {"params": pilot.control_effect.parameters(), "lr": self.cfg.effect_lr}], lr=self.cfg.lr)
        self.actor = copy.deepcopy(pilot).to(self.actor_device).eval()
        self.lock = threading.Lock()
        self.updates = 0
        self.last: dict = {}
        self.space = pilot.space
        self.rng = np.random.default_rng(1701)
        self.eval_rng = np.random.default_rng(1702)
        self.validation: dict = {}
        self._stop = False
        self._thread: threading.Thread | None = None
        # zero-copy views of the replay's stores: torch gathers run without the interpreter lock, so the batch
        # producer thread does not stall the fast loop the way numpy's fancy indexing did
        self._feat = torch.from_numpy(replay.feat)
        self._thumb = torch.from_numpy(replay.thumb)

    @property
    def ready(self) -> bool:
        """Unseen decision blocks must show accurate, goal-directed actions from a fresh recurrent state."""
        cfg = self.cfg
        return self.effect_ready or (self.updates >= cfg.ready_updates
                and self.validation.get("eval_batches", 0) >= 10
                and self.validation.get("eval_acc_move", 0.0) >= cfg.ready_acc
                and self.validation.get("eval_goal_gap", 0.0) >= cfg.ready_margin)

    @property
    def effect_ready(self) -> bool:
        """The held-out action must explain movement beyond what the same picture predicts with a wrong action."""
        return (self.updates >= self.cfg.ready_updates and self.validation.get("eval_effect_batches", 0) >= 10
                and self.validation.get("eval_effect_skill", 0.0) >= 0.1
                and self.validation.get("eval_effect_mse", 1.0) < 0.9 * self.validation.get("eval_effect_zero_mse", 0.0)
                and self.validation.get("eval_effect_cos", 0.0) >= 0.5)

    @property
    def effect_context(self) -> bool:
        """A visual correction earns deployment only by predicting unseen movement better than the global model."""
        return (self.validation.get("eval_visual_effect_mse", float("inf"))
                < 0.95 * self.validation.get("eval_global_effect_mse", float("inf")))

    def batch(self, *, holdout: bool = False):
        cfg = self.cfg
        rp = self.replay
        s = rp.sample(cfg.batch, cfg.T, k_min=cfg.k_min, k_max=cfg.k_max, geometric=cfg.geometric,
                      chunk=self.pilot.chunk, mix=cfg.mix, holdout=holdout,
                      rng=self.eval_rng if holdout else self.rng)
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
        goal = np.where(s.goal_ok[..., None], s.goal, feet)
        # Two decisions when the complete pad was held; otherwise one. Only observed camera fits supervise
        # action effects: a missing fit cannot distinguish body movement from camera movement.
        future, _, points, usable = rp.backproject_path(s.rows.reshape(-1), 2, max_fails=0)
        held = (rp.action[s.rows.reshape(-1)] == rp.action[future[:, 0]]).all(-1) & usable[:, 1]
        horizon = 1 + held.astype(np.int64)
        idx = np.arange(B * T)
        delta = (points[idx, horizon - 1] - feet.reshape(-1, 2)) * [1.0, rp.aspect]
        # only free movement teaches what the pad does: not a reflex or a program, and not a stick held against a wall
        stick = rp.action[s.rows.reshape(-1), self.pilot.axis]
        free = ~np.isin(rp.arm[s.rows.reshape(-1)], (ARM_REFLEX, ARM_PROGRAM)) & ~((stick != 0) & (np.linalg.norm(delta, axis=-1) < 1e-3))
        motion_ok = usable[idx, horizon - 1] & (known.reshape(-1) > 0) & (np.linalg.norm(delta, axis=-1) < 0.12) & free
        motion = np.where(motion_ok[:, None], delta * 100.0 / horizon[:, None], 0.0).astype(np.float32)
        acts = to(rp.action[s.act_rows].astype(np.int64)).permute(1, 0, 2, 3)                 # (T,B,C,n)
        amask = to(s.act_mask).permute(1, 0, 2) * to(s.goal_ok.astype(np.float32)).permute(1, 0)[:, :, None]
        first = torch.zeros(T, B, device=dev)
        first[0] = 1.0
        first[1:] = to((~s.goal_ok[:, :-1]).astype(np.float32)).T  # unusable geometry cannot seed a later state
        return dict(feat=feat, thumbs=thumbs, goal=to(goal).permute(1, 0, 2), feet=to(feet).permute(1, 0, 2),
                    known=to(known).permute(1, 0), kind=to(np.repeat(s.kind[None], T, 0)),
                    first=first, acts=acts, amask=amask, k_rem=to(s.k_rem).permute(1, 0), weight=to(s.weight),
                    motion=to(motion.reshape(B, T, 2)).permute(1, 0, 2),
                    motion_ok=to(motion_ok.astype(np.float32).reshape(B, T)).T,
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
        out, g, z = pilot.forward_seq(b["feat"], b["thumbs"], b["goal"], b["feet"], b["known"], b["kind"], b["first"], h0)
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
        logits = pilot.chunk_logits(out, g)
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
        effect, residual = pilot.effects(z, b["feet"], b["known"], b["acts"][:, :, 0], return_residual=True)
        # Prefer a reusable control effect; visual corrections must earn their complexity on actual movement.
        motion_loss = ((F.smooth_l1_loss(effect, b["motion"], reduction="none").mean(-1)
                        + 0.25 * residual.square().mean(-1)) * b["motion_ok"]).sum()
        motion_loss = motion_loss / b["motion_ok"].sum().clamp_min(1)
        loss = chunk_loss + cfg.dist_coef * d_loss + cfg.motion_coef * motion_loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pilot.parameters(), cfg.max_grad_norm)
        self.opt.step()
        with torch.no_grad():
            pilot.effect_seen.add_(torch.bincount(stick0[b["motion_ok"] > 0], minlength=len(pilot.effect_seen)))
        self.updates += 1
        if self.updates % 10 == 0:
            self.evaluate()
        with torch.no_grad():
            stats = {"loss": float(loss.detach()), "chunk": float(chunk_loss.detach()), "dist": float(d_loss.detach()),
                     "motion": float(motion_loss.detach()), "motion_rows": float(b["motion_ok"].mean()),
                     "acc_stick": acc_first, "acc_move": acc_move, **self.validation,
                     "acc_dist": float(((d_logits.argmax(-1).reshape(-1) == d_target).float() * row_ok.reshape(-1)).sum()
                                       / row_ok.sum().clamp_min(1)),
                     "goal_rows": float(row_ok.mean()), "w_mean_adv": float(w_adv.mean()),
                     "src_ring": float((b["source"] == 0).mean()), "src_valued": float((b["source"] == 2).mean()),
                     "updates": self.updates}
        with self.lock:
            self.actor.load_state_dict({k: v.to(self.actor_device, non_blocking=True) for k, v in pilot.state_dict().items()})
        self.last = stats
        return stats

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Validate fresh-state inverse actions and causal control effects on unseen blocks.

        Shuffle directions around the SAME feet at the SAME distance, so camera position and goal distance
        cannot manufacture a goal-use gap. Shuffle the pad separately to check action dependence of movement;
        compare global and visual predictions before the visual residual earns control. Use one decision per window.
        """
        b = self.batch(holdout=True)
        if b is None or b["feat"].shape[1] < 2:
            return self.validation
        pilot = self.pilot
        B = b["feat"].shape[1]
        feet, goal = b["feet"][0], b["goal"][0]
        scale = torch.tensor([1.0, self.replay.aspect], device=self.device)
        delta = (goal - feet) * scale
        radius = delta.norm(dim=-1, keepdim=True)
        shift = int(self.eval_rng.integers(1, B))
        donor = delta.roll(shift, dims=0)
        donor_radius = donor.norm(dim=-1, keepdim=True)
        shuffled = feet + donor / donor_radius.clamp_min(1e-6) * radius / scale
        usable = b["amask"][0, :, 0] > 0
        valid = (usable & usable.roll(shift, dims=0) & (radius[:, 0] > 0.01) & (donor_radius[:, 0] > 0.01)
                 & (shuffled >= -0.5).all(-1) & (shuffled <= 1.5).all(-1))
        target = b["acts"][0, :, 0, pilot.axis]
        moving = valid & (target != 0)
        values = {}
        z, g = pilot._inputs(b["feat"][0], b["thumbs"][0] if b["thumbs"] is not None else None,
                             goal, feet, b["known"][0], b["kind"][0])
        if moving.sum() >= 8:
            out, _ = pilot.gru(z[None], pilot.initial_state(B, self.device))
            hit = pilot.chunk_logits(out[0], g)[pilot.axis].argmax(-1) == target
            zs, gs = pilot._inputs(b["feat"][0], b["thumbs"][0] if b["thumbs"] is not None else None,
                                   shuffled, feet, b["known"][0], b["kind"][0])
            out_s, _ = pilot.gru(zs[None], pilot.initial_state(B, self.device))
            hit_s = pilot.chunk_logits(out_s[0], gs)[pilot.axis].argmax(-1) == target
            accuracy = float(hit[moving].float().mean())
            shuffled_accuracy = float(hit_s[moving].float().mean())
            values.update(eval_acc_move=accuracy, eval_acc_move_shuffled_goal=shuffled_accuracy,
                          eval_goal_gap=accuracy - shuffled_accuracy)
            self.validation["eval_batches"] = self.validation.get("eval_batches", 0) + 1
            self.validation["eval_move_rows"] = int(moving.sum())
        valid_motion = b["motion_ok"][0] > 0
        if valid_motion.sum() >= 8:
            actions = b["acts"][0, :, 0]
            actual = b["motion"][0]
            moved = valid_motion & (actual.norm(dim=-1) > 0.1)
            values["eval_effect_zero_mse"] = float(actual.square()[valid_motion].mean())
            for contextual, name in ((False, "global"), (True, "visual")):
                prediction = pilot.effects(z, feet, b["known"][0], actions, contextual=contextual)
                shuffled_prediction = pilot.effects(z, feet, b["known"][0], actions.roll(shift, dims=0), contextual=contextual)
                mse = float((prediction - actual).square()[valid_motion].mean())
                shuffled_mse = float((shuffled_prediction - actual).square()[valid_motion].mean())
                prefix = f"eval_{name}_effect_"
                values.update({prefix + "mse": mse, prefix + "shuffled_mse": shuffled_mse,
                               prefix + "skill": 1.0 - mse / max(shuffled_mse, 1e-6),
                               prefix + "cos": float(F.cosine_similarity(prediction, actual)[moved].mean()) if moved.any() else 0.0})
            self.validation["eval_effect_batches"] = self.validation.get("eval_effect_batches", 0) + 1
        alpha = 0.1 if self.validation else 1.0
        for key, value in values.items():
            self.validation[key] = (1.0 - alpha) * self.validation.get(key, value) + alpha * value
        prefix = "eval_visual_effect_" if self.effect_context else "eval_global_effect_"
        for suffix in ("mse", "shuffled_mse", "skill", "cos"):
            if prefix + suffix in self.validation:
                self.validation["eval_effect_" + suffix] = self.validation[prefix + suffix]
        self.validation["effect_context"] = int(self.effect_context)
        return self.validation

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
                "last": {k: v for k, v in self.last.items() if isinstance(v, (int, float))}, "cfg": self.cfg.__dict__,
                "validation": self.validation}

    def load(self, st: dict) -> None:
        weights = dict(st["pilot"])
        new_effect = "control_effect.weight" not in weights
        weights.setdefault("goal_out.weight", torch.zeros_like(self.pilot.goal_out.weight))
        for name, value in self.pilot.state_dict().items():
            if name.startswith(("motion.", "control_effect.")) or name == "effect_seen":
                weights.setdefault(name, value)
        self.pilot.load_state_dict(weights)
        try:
            self.opt.load_state_dict(st["opt"])
        except Exception:  # noqa: BLE001
            pass
        self.updates = int(st.get("updates", 0))
        self.last = dict(st.get("last", {}))
        self.validation = dict(st.get("validation", {}))
        if new_effect or "eval_global_effect_mse" not in self.validation:
            self.validation = {k: v for k, v in self.validation.items() if not k.startswith("eval_effect")}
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
        self.effect_mode: list[tuple[bool, bool] | None] = [None] * int(n)

    @property
    def ready(self) -> bool:
        return self.learner.ready

    def reset(self, i: int) -> None:
        self.h[:, i].zero_()
        self.effect_mode[i] = None

    @torch.no_grad()
    def decide(self, i: int, feat, thumbs2, goal, feet, kind: int) -> tuple[np.ndarray, float]:
        """One chunk (C,n_heads) for instance i from its current frame, and the pilot's expected decisions to go."""
        actor = self.learner.actor
        dev = self.device
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)[None]  # noqa: E731
        known = feet is not None and np.isfinite(np.asarray(feet, dtype=np.float64)).all()
        with self.learner.lock:
            if self.effect_mode[i] is None:
                self.effect_mode[i] = (self.learner.effect_ready, self.learner.effect_context)
            chunk, dist, h = actor.act(t(feat), t(thumbs2, torch.uint8), t(goal), t(feet if known else FIRST_PERSON_FEET),
                                       torch.tensor([1.0 if known else 0.0], device=dev),
                                       torch.tensor([int(kind)], device=dev), self.h[:, i:i + 1], temperature=self.temperature,
                                       use_effect=self.effect_mode[i][0], effect_context=self.effect_mode[i][1],
                                       aspect=self.learner.replay.aspect)
        self.h[:, i:i + 1] = h
        return chunk[0].cpu().numpy(), float(dist[0])


__all__ = ["Pilot", "Hindsight", "HindsightConfig", "PilotActor", "CHUNK", "DIST_EDGES", "dist_bucket", "geometry",
           "KIND_REACH"]
