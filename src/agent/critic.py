"""The critic: what a visible place is worth walking to, learned from the agent's own walks.

Where the pilot learns HOW to reach a point on the screen, the critic learns WHICH point to reach. For a frame
(its thumbnail with the candidate drawn in as a blob, the frozen eye feature, the same goal geometry the pilot
reads) it predicts two things about a candidate destination:

* reach: whether the body would stand there within the horizon. Hindsight makes the labels: a future foothold
  carried back into the frame is a point that WAS reached; a point far from every foothold was not, and half
  of those lie at the reached point's distance from the feet, so the picture and not the distance must tell
  them apart. That is the readiness test, as the pilot's is its accuracy over shuffled goals.
* value: the discounted return along the path that reached the point: novelty (the first sight of a visual
  place pays 1, its n-th entry 1/sqrt(n)) and the mind's judged events (a crossing judged progress is worth
  reward 1 for the rest of the horizon, a setback the opposite), a Monte-Carlo estimate under the agent's own
  behaviour with no bootstrap: a scene cut ends the path and its worth arrives through the judged event.
* teacher: whether the mind would name this point as the thing to go to, learned from every answer it gave in
  this frame (the point it named against a point far from it). With hours of play this head proposes the
  teacher's pick from the picture alone, so the body needs the teacher less.

Live, exploitation samples candidate rings with weight P(reach) * exp(value / temperature), alongside explicit
uniform exploration. The body keeps walking while the VLM thinks; the mind's picks and the critic's compete as
arms by the new places their walks found.
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agent.pilot import FIRST_PERSON_FEET, GEO_DIM, Background, geometry

BLOB_PX = 2.5          # the candidate's footprint on the thumbnail, in thumbnail pixels


class Critic(nn.Module):
    def __init__(self, feat_dim: int, *, eye_proj: int = 128, thumb_proj: int = 128, geo_proj: int = 64,
                 hidden: int = 256, thumb_hw: tuple[int, int] = (45, 80)) -> None:
        super().__init__()
        self.D = int(feat_dim)
        self.eye = nn.Sequential(nn.Linear(self.D, eye_proj), nn.LayerNorm(eye_proj), nn.ReLU())
        self.geo = nn.Sequential(nn.Linear(GEO_DIM, geo_proj), nn.ReLU(), nn.Linear(geo_proj, geo_proj), nn.ReLU())
        h, w = thumb_hw
        self.c1 = nn.Conv2d(4, 16, 5, stride=2, padding=2)
        self.c2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.c3 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.fc = nn.Linear(32 * ((h + 7) // 8) * ((w + 7) // 8), thumb_proj)
        self.trunk = nn.Sequential(nn.Linear(eye_proj + thumb_proj + geo_proj, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.heads = nn.Linear(hidden, 3)
        yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
        self.register_buffer("yy", yy.contiguous())
        self.register_buffer("xx", xx.contiguous())

    def forward(self, feat, thumb_u8, point, feet, known):
        """(B,D), (B,h,w,3) uint8, (B,2), (B,2), (B,) -> reach logit (B,), value (B,), teacher logit (B,)."""
        h, w = self.yy.shape
        px, py = point[:, 0, None, None] * w - 0.5, point[:, 1, None, None] * h - 0.5
        blob = torch.exp(-((self.xx - px) ** 2 + (self.yy - py) ** 2) / (2 * BLOB_PX ** 2))
        x = torch.cat([thumb_u8.permute(0, 3, 1, 2).float() / 255.0, blob[:, None]], 1)
        x = F.relu(self.c1(x))
        x = F.relu(self.c2(x))
        x = F.relu(self.fc(torch.flatten(F.relu(self.c3(x)), 1)))
        kind = torch.zeros(feat.shape[0], device=feat.device)
        z = torch.cat([self.eye(feat.float()), x, self.geo(geometry(point.float(), feet.float(), known.float(), kind))], -1)
        out = self.heads(self.trunk(z))
        return out[:, 0], out[:, 1], out[:, 2]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass
class CriticConfig:
    lr: float = 3e-4
    batch: int = 64
    gamma: float = 0.95
    k_min: int = 2
    k_max: int = 48
    geometric: float = 0.15
    mix: tuple = (0.6, 0.2, 0.2)
    max_grad_norm: float = 1.0
    updates_per_s: float = 2.0
    ready_updates: int = 300
    ready_reach: float = 0.75      # reach accuracy (EMA): it knows how far the body gets within the horizon
    ready_corr: float = 0.10       # correlation of predicted and realised returns (EMA): its values follow the point
    ready_teacher: float = 0.75    # teacher accuracy (EMA) before its picks are proposed instead of the mind's
    teacher_rows: int = 200        # labelled rows seen before the teacher head is trusted at all


class Valuation:
    """Trains a Critic from the Replay's goal samples in its own background thread; hands out an actor copy."""

    def __init__(self, critic: Critic, replay, device, cfg: CriticConfig | None = None, actor_device=None,
                 seed: int = 0) -> None:
        self.critic = critic
        self.replay = replay
        self.device = device
        self.actor_device = actor_device if actor_device is not None else device
        self.cfg = cfg or CriticConfig()
        self.scale = 1.0 / (1.0 - self.cfg.gamma)            # value targets in units of "reward 1 forever"
        self.rng = np.random.default_rng(seed + 1)
        self.opt = torch.optim.Adam(critic.parameters(), lr=self.cfg.lr)
        self.actor = copy.deepcopy(critic).to(self.actor_device).eval()
        self.lock = threading.Lock()
        self.updates = 0
        self.last: dict = {}
        self.ema: dict = {}
        self.teacher_rows = 0
        self._thread = None
        self._feat = torch.from_numpy(replay.feat)
        self._thumb = torch.from_numpy(replay.thumb)

    @property
    def ready(self) -> bool:
        """Its reach is calibrated and its values track the realised returns of the points it is asked about.
        (``acc_matched``, reached against unreached at the same distance, is reported: it says how far the picture
        alone foretells the walk, which on a featureless field is not at all.)"""
        return (self.updates >= self.cfg.ready_updates
                and self.ema.get("acc_reach", 0.0) >= self.cfg.ready_reach
                and self.ema.get("value_corr", 0.0) >= self.cfg.ready_corr)

    @property
    def teacher_ready(self) -> bool:
        """Its guess of where the teacher would point is right three times in four, on enough labelled frames."""
        return (self.updates >= self.cfg.ready_updates and self.teacher_rows >= self.cfg.teacher_rows
                and self.ema.get("acc_teacher", 0.0) >= self.cfg.ready_teacher)

    def _rows(self, rows: np.ndarray) -> dict:
        r = torch.from_numpy(np.ascontiguousarray(rows))
        feet = self.replay.feet[rows].astype(np.float32)
        known = np.isfinite(feet).all(axis=1)
        feet = np.where(known[:, None], feet, np.array(FIRST_PERSON_FEET, np.float32))
        dev = self.device
        return dict(feat=self._feat.index_select(0, r).to(dev, non_blocking=True),
                    thumb=self._thumb.index_select(0, r).to(dev, non_blocking=True),
                    feet=torch.from_numpy(feet).to(dev), known=torch.from_numpy(known.astype(np.float32)).to(dev))

    def batch(self) -> dict | None:
        cfg = self.cfg
        s = self.replay.sample_goals(cfg.batch, gamma=cfg.gamma, k_min=cfg.k_min, k_max=cfg.k_max,
                                     geometric=cfg.geometric, mix=cfg.mix, rng=self.rng)
        if s is None:
            return None
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(self.device)  # noqa: E731
        return dict(rows=self._rows(s.rows), pos=to(s.pos), pos_ok=to(s.pos_ok.astype(np.float32)), neg=to(s.neg),
                    neg_ok=to(s.neg_ok.astype(np.float32)), matched=to(s.matched.astype(np.float32)), ret=to(s.ret),
                    teacher=to(s.teacher), teacher_ok=to(s.teacher_ok.astype(np.float32)), teacher_neg=to(s.teacher_neg))

    def _run(self, rows: dict, point):
        return self.critic(rows["feat"], rows["thumb"], point, rows["feet"], rows["known"])

    def update(self, b: dict | None = None) -> dict | None:
        if b is None:
            b = self.batch()
        if b is None:
            return None
        cfg = self.cfg
        self.critic.train()
        rl_p, v_p, _ = self._run(b["rows"], b["pos"])
        rl_n, _, _ = self._run(b["rows"], b["neg"])
        n_reach = (b["pos_ok"].sum() + b["neg_ok"].sum()).clamp_min(1.0)
        reach = ((F.binary_cross_entropy_with_logits(rl_p, torch.ones_like(rl_p), reduction="none") * b["pos_ok"]).sum()
                 + (F.binary_cross_entropy_with_logits(rl_n, torch.zeros_like(rl_n), reduction="none") * b["neg_ok"]).sum()) / n_reach
        y = b["ret"] / self.scale
        value = (F.smooth_l1_loss(v_p, y, reduction="none") * b["pos_ok"]).sum() / b["pos_ok"].sum().clamp_min(1.0)
        # the teacher head: the point the mind named in this frame against a point far from it
        _, _, tl_p = self._run(b["rows"], b["teacher"])
        _, _, tl_n = self._run(b["rows"], b["teacher_neg"])
        n_teacher = b["teacher_ok"].sum()
        teacher = ((F.binary_cross_entropy_with_logits(tl_p, torch.ones_like(tl_p), reduction="none")
                    + F.binary_cross_entropy_with_logits(tl_n, torch.zeros_like(tl_n), reduction="none")) * b["teacher_ok"]).sum() / n_teacher.clamp_min(1.0)
        loss = reach + value + teacher
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
        self.opt.step()
        self.updates += 1
        with torch.no_grad():
            hit_p, hit_n = (rl_p > 0).float() * b["pos_ok"], (rl_n <= 0).float() * b["neg_ok"]
            m = b["matched"] * b["pos_ok"] * b["neg_ok"]
            acc_matched = float(((hit_p + hit_n) * m).sum() / (2 * m.sum()).clamp_min(1.0))
            ok = b["pos_ok"] > 0
            corr = 0.0
            if int(ok.sum()) >= 8:
                vp, yy = v_p[ok] - v_p[ok].mean(), y[ok] - y[ok].mean()
                corr = float((vp * yy).sum() / (vp.norm() * yy.norm() + 1e-6))
            self.teacher_rows += int(n_teacher)
            stats = {"loss": float(loss), "reach": float(reach), "value": float(value), "teacher": float(teacher),
                     "acc_reach": float((hit_p.sum() + hit_n.sum()) / n_reach), "acc_matched": acc_matched,
                     "acc_teacher": float(((tl_p > tl_n).float() * b["teacher_ok"]).sum() / n_teacher.clamp_min(1.0)),
                     "teacher_rows": self.teacher_rows,
                     "value_corr": corr, "y_mean": float(y[ok].mean()) if ok.any() else 0.0,
                     "v_mean": float(v_p[ok].mean()) if ok.any() else 0.0, "updates": self.updates}
            for k in ("acc_reach", "acc_matched", "value_corr", "acc_teacher"):
                if k != "acc_teacher" or n_teacher > 0:
                    self.ema[k] = 0.95 * self.ema.get(k, stats[k]) + 0.05 * stats[k]
                stats[k + "_ema"] = self.ema.get(k, 0.0)
        with self.lock:
            self.actor.load_state_dict({k: v.to(self.actor_device, non_blocking=True) for k, v in self.critic.state_dict().items()})
        self.last = stats
        return stats

    def start(self) -> None:
        if self._thread is None:
            self._thread = Background(self, self.cfg.updates_per_s, "valuation").start()

    def stop(self) -> None:
        if self._thread is not None:
            self._thread.stop()
            self._thread = None

    def state(self) -> dict:
        return {"critic": self.critic.state_dict(), "opt": self.opt.state_dict(), "updates": self.updates,
                "ema": dict(self.ema), "teacher_rows": self.teacher_rows, "cfg": self.cfg.__dict__}

    def load(self, st: dict) -> None:
        self.critic.load_state_dict(st["critic"])
        try:
            self.opt.load_state_dict(st["opt"])
        except Exception:  # noqa: BLE001
            pass
        self.updates = int(st.get("updates", 0))
        self.ema = dict(st.get("ema", {}))
        self.teacher_rows = int(st.get("teacher_rows", 0))
        with self.lock:
            self.actor.load_state_dict(self.critic.state_dict())


class CriticActor:
    """The critic as the navigator sees it: scores for the candidate points of one frame."""

    def __init__(self, learner: Valuation, device) -> None:
        self.learner = learner
        self.device = device

    @property
    def ready(self) -> bool:
        return self.learner.ready

    @property
    def teacher_ready(self) -> bool:
        return self.learner.teacher_ready

    @torch.no_grad()
    def score(self, feat, thumb, points, feet) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One frame, n candidate points -> P(reach), value, P(the teacher would name it), each (n,)."""
        n = len(points)
        dev = self.device
        known = feet is not None and np.isfinite(np.asarray(feet, dtype=np.float64)).all()
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)  # noqa: E731
        with self.learner.lock:
            rl, v, tl = self.learner.actor(t(feat)[None].expand(n, -1), t(thumb, torch.uint8)[None].expand(n, -1, -1, -1),
                                           t(points), t(feet if known else FIRST_PERSON_FEET)[None].expand(n, -1),
                                           torch.full((n,), 1.0 if known else 0.0, device=dev))
        return torch.sigmoid(rl).cpu().numpy(), v.cpu().numpy(), torch.sigmoid(tl).cpu().numpy()


__all__ = ["Critic", "CriticConfig", "Valuation", "CriticActor"]
