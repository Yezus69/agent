"""REACH: the learned temporal-distance metric over view vectors.

This is the metric `rl.goals.GoalPotential` has accepted since the
beginning and was always passed None for. It answers ONE question in
the only currency that transfers between games: given two views of the
world, how many DECISIONS does the agent's own experience say separate
them? (L-79: no game hands you coordinates; every game hands you the
screen and time.)

Training data is free: any two rows of one stored window, gap k, in the
same scene with no episode seam between them, are a labelled pair
(view_a, view_b, k). The net is a small MLP over the two 192-dim pooled
view vectors (rl.view) with a softmax over log-spaced gap bins;
distance is the expectation. Pose is learned away exactly the way L-2
demands: consecutive rows under a turning camera ARE far-view/near-time
pairs, so the metric's whole job is to price them near.

Honesty rules, each inherited from a paid law:
  * The metric prices SHAPING only. The success bit (arrival) is never
    measured here — a metric with a bug could declare arrival anywhere,
    and the success bit is what every Director posterior is built on
    (rl.goals.GoalPotential.reached, unchanged rule).
  * Cross-scene pairs are NaN, exactly as the Euclidean fallback was:
    two scenes are not two views of one frame, and the potential goes
    flat rather than lying.
  * `ready` gates consumption: an untrained metric returns nothing
    rather than noise, and the RewardEngine's ruler-change suppression
    (goal_learned) re-anchors the potential the moment this flips.
  * Beyond its trained horizon the metric SATURATES (top bin): shaping
    only speaks within ~one window of experience. The bonuses and the
    curriculum carry the rest — a bounded ruler that is honest beats an
    unbounded one that extrapolates.

The whole object (net, optimizer, scene vocab, update count) is agent
state and rides with the checkpoint.
"""

from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn as nn

from rl.view import VIEW_DIM


class SceneVocab:
    """Opaque scene tuples <-> dense ids. Growing, never typed."""

    __slots__ = ("_ids", "_tuples")

    def __init__(self) -> None:
        self._ids: dict[tuple, int] = {}
        self._tuples: list[tuple] = []

    def lookup(self, scene) -> int:
        key = tuple(int(v) for v in scene)
        known = self._ids.get(key)
        if known is None:
            known = len(self._tuples)
            self._ids[key] = known
            self._tuples.append(key)
        return known

    def state(self) -> list:
        return [list(t) for t in self._tuples]

    def load(self, rows) -> None:
        self._ids = {}
        self._tuples = []
        for row in rows:
            self.lookup(row)


def _bin_edges(horizon: int) -> np.ndarray:
    """Log-spaced integer gap-bin edges 0..horizon, deduped, sorted."""

    horizon = max(4, int(horizon))
    raw = {0, 1, 2, 3}
    value = 4.0
    while value < horizon:
        raw.add(int(round(value)))
        value *= 1.45
    raw.add(horizon)
    return np.asarray(sorted(raw), dtype=np.int64)


class ReachMetric:
    """d(view_a -> view_b) in expected decisions, trained on replay."""

    def __init__(self, device, horizon: int = 64, hidden: int = 256,
                 lr: float = 1e-3, ready_updates: int = 200,
                 seed: int = 0) -> None:
        self.device = device
        self.horizon = int(horizon)
        self.edges = _bin_edges(self.horizon)
        # bin b covers gaps in [edges[b], edges[b+1]); the last bin is
        # ">= horizon" and its center deliberately overshoots so the
        # potential still slopes toward the trained region.
        centers = [(self.edges[i] + self.edges[i + 1] - 1) / 2.0
                   for i in range(len(self.edges) - 1)]
        centers.append(self.horizon * 1.25)
        self.centers = np.asarray(centers, dtype=np.float64)
        self.n_bins = len(self.centers)
        # fork_rng: construction must not perturb the global stream the
        # world model / actor were seeded from (resume loss-identity).
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.net = nn.Sequential(
                nn.Linear(2 * VIEW_DIM, hidden), nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Linear(hidden, self.n_bins),
            ).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(lr))
        self.ready_updates = int(ready_updates)
        self.updates = 0
        self.scenes = SceneVocab()
        self.last_loss = float("nan")

    @property
    def ready(self) -> bool:
        return self.updates >= self.ready_updates

    def _gap_to_bin(self, gaps: np.ndarray) -> np.ndarray:
        gaps = np.clip(np.asarray(gaps, dtype=np.int64), 0, self.horizon)
        return np.clip(np.searchsorted(self.edges, gaps, side="right") - 1,
                       0, self.n_bins - 1)

    # -- consumption (the GoalPotential contract) -----------------------
    def distance(self, views, scene_ids, goal_views, goal_scene_ids
                 ) -> np.ndarray:
        """[N] expected decisions from each view to its goal view.

        `goal_views`/`goal_scene_ids` broadcast when length 1. A pair in
        different scenes is NaN (an unmeasurable pair must read as
        unmeasurable, never as zero).
        """

        views = np.atleast_2d(np.asarray(views, dtype=np.float32))
        goal_views = np.atleast_2d(np.asarray(goal_views, dtype=np.float32))
        scene_ids = np.asarray(scene_ids, dtype=np.int64).reshape(-1)
        goal_scene_ids = np.asarray(goal_scene_ids,
                                    dtype=np.int64).reshape(-1)
        n = views.shape[0]
        if goal_views.shape[0] == 1 and n > 1:
            goal_views = np.repeat(goal_views, n, axis=0)
        if goal_scene_ids.shape[0] == 1 and n > 1:
            goal_scene_ids = np.repeat(goal_scene_ids, n)
        with torch.no_grad():
            pairs = torch.from_numpy(
                np.concatenate([views, goal_views], axis=1)).to(self.device)
            probs = torch.softmax(self.net(pairs), dim=-1).cpu().numpy()
        expected = probs @ self.centers
        expected = expected.astype(np.float64)
        expected[scene_ids != goal_scene_ids] = np.nan
        return expected

    # -- training --------------------------------------------------------
    def sample_pairs(self, scene_ids: np.ndarray, is_first: np.ndarray,
                     valid: np.ndarray, rng: np.random.Generator,
                     pairs_per_row: int = 4) -> tuple:
        """Draw training pairs (t, t+k) inside each window: both rows
        valid, in ONE scene, with no episode seam (is_first) crossing
        the gap. k=0 pairs (a view against itself) anchor the near end.
        Exposed separately so the exclusion rules are directly testable
        (a leaked cross-seam pair ties a teleport's two ends together
        at k=1 — review, 2026-08-22).

        -> (idx_a [N,2], idx_b [N,2], gaps [N])."""

        batch, length = scene_ids.shape
        a_rows, b_rows, seqs = [], [], []
        # segment id: increments at every seam, so one comparison says
        # "no seam crossed"
        seam = np.cumsum(is_first.astype(np.int64), axis=1)
        for b in range(batch):
            ok = np.flatnonzero(valid[b])
            if ok.size < 2:
                continue
            for _ in range(int(pairs_per_row)):
                i = int(ok[rng.integers(0, ok.size)])
                k = int(rng.integers(0, min(self.horizon,
                                            length - i - 1) + 1))
                j = i + k
                if j >= length or not valid[b, j]:
                    continue
                if scene_ids[b, i] != scene_ids[b, j]:
                    continue
                if seam[b, i] != seam[b, j]:
                    continue
                a_rows.append((b, i))
                b_rows.append((b, j))
                seqs.append(k)
        return (np.asarray(a_rows).reshape(-1, 2),
                np.asarray(b_rows).reshape(-1, 2),
                np.asarray(seqs, dtype=np.int64))

    def train_batch(self, views: np.ndarray, scene_ids: np.ndarray,
                    is_first: np.ndarray, valid: np.ndarray,
                    rng: np.random.Generator,
                    pairs_per_row: int = 4) -> dict:
        """One update from a [B, T] batch of stored windows."""

        idx_a, idx_b, seqs = self.sample_pairs(
            scene_ids, is_first, valid, rng, pairs_per_row)
        if len(seqs) < 8:
            return {"reach_pairs": len(seqs)}
        va = views[idx_a[:, 0], idx_a[:, 1]]
        vb = views[idx_b[:, 0], idx_b[:, 1]]
        target = torch.from_numpy(
            self._gap_to_bin(np.asarray(seqs))).to(self.device)
        pairs = torch.from_numpy(
            np.concatenate([va, vb], axis=1).astype(np.float32)
        ).to(self.device)
        logits = self.net(pairs)
        loss = nn.functional.cross_entropy(logits, target)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.updates += 1
        self.last_loss = float(loss.detach().cpu())
        return {"reach_pairs": len(seqs), "reach_loss": self.last_loss,
                "reach_updates": self.updates}

    # -- persistence -----------------------------------------------------
    def state_blob(self) -> bytes:
        buffer = io.BytesIO()
        torch.save({"net": self.net.state_dict(),
                    "opt": self.opt.state_dict(),
                    "updates": self.updates,
                    "horizon": self.horizon,
                    "ready_updates": self.ready_updates,
                    "scenes": self.scenes.state()}, buffer)
        return buffer.getvalue()

    def load_blob(self, blob: bytes) -> None:
        state = torch.load(io.BytesIO(blob), map_location=self.device,
                           weights_only=False)
        if int(state["horizon"]) != self.horizon:
            raise ValueError(
                f"reach horizon {state['horizon']} != {self.horizon}: "
                "the bin layout is part of the net's output shape")
        self.net.load_state_dict(state["net"])
        self.opt.load_state_dict(state["opt"])
        self.updates = int(state["updates"])
        self.ready_updates = int(state.get("ready_updates",
                                           self.ready_updates))
        self.scenes.load(state.get("scenes", []))

    def report(self) -> dict:
        return {"updates": self.updates, "ready": self.ready,
                "loss": (round(self.last_loss, 4)
                         if np.isfinite(self.last_loss) else None),
                "scenes": len(self.scenes.state())}


__all__ = ["ReachMetric", "SceneVocab"]
