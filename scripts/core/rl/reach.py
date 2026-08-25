"""Learn temporal distance between visual states from replay sequences.

The metric estimates decisions between views and supplies bounded goal
shaping once enough experience has trained it. Pairs may span scene
crossings inside one leg: the walk through a doorway is a measured
temporal distance, and shaping must slope through portals, not stop at
them.

The same pairs train a temporal EMBEDDING of single views: embedding
distance fits the FASTEST OBSERVED TRANSIT between two appearances, in
symlog-decision units. Keying the place index off this embedding makes
perception learn from interaction — water ripples re-co-occur within a
decision or two and collapse to one place by construction, while
raw-pixel distance can only ever call them new.
"""

from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn as nn

from rl.view import VIEW_DIM

#: The learned view embedding: width, output size, and how many embed
#: updates must separate two re-keyings of the place index (a re-key
#: re-embeds every leader, so it is periodic, not per-step).
EMBED_HIDDEN = 128
EMBED_DIM = 16
EMBED_REFRESH_UPDATES = 2000
#: The embedding fits this quantile of symlog(gap): the FASTEST observed
#: transit, not the mean. Lingering in one place yields same-place pairs
#: at every gap; a mean fit would price their churn like real travel,
#: while the low quantile collapses them to their minimum separation.
EMBED_QUANTILE = 0.2
_LN_EPS = 1e-5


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
                 seed: int = 0, embed_tau: float | None = None) -> None:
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
        # The pair net comes first so its init is stable across versions.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.net = nn.Sequential(
                nn.Linear(2 * VIEW_DIM, hidden), nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Linear(hidden, self.n_bins),
            ).to(device)
            self.embed_net = nn.Sequential(
                nn.Linear(VIEW_DIM, EMBED_HIDDEN),
                nn.LayerNorm(EMBED_HIDDEN), nn.SiLU(),
                nn.Linear(EMBED_HIDDEN, EMBED_HIDDEN),
                nn.LayerNorm(EMBED_HIDDEN), nn.SiLU(),
                nn.Linear(EMBED_HIDDEN, EMBED_DIM),
            ).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(lr))
        self.embed_opt = torch.optim.Adam(self.embed_net.parameters(),
                                          lr=float(lr))
        self.ready_updates = int(ready_updates)
        self.updates = 0
        self.embed_updates = 0
        self.embed_tau = None if embed_tau is None else float(embed_tau)
        # (version, numpy weights): a snapshot the training thread
        # refreshes and any thread may consume; never the live params.
        self._embed_export: tuple | None = None
        # The snapshot the index actually keys on. Persisted, so a resume
        # restores the exact keying instead of silently advancing it.
        self._pushed: tuple | None = None
        self.scenes = SceneVocab()
        self.last_loss = float("nan")
        self.last_embed_loss = float("nan")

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

        `goal_views`/`goal_scene_ids` broadcast when length 1. Scene ids
        are accepted for interface stability but no longer mask the
        estimate: cross-scene pairs train on real in-leg crossings, so
        their distances are measurements, not fabrications.
        """

        views = np.atleast_2d(np.asarray(views, dtype=np.float32))
        goal_views = np.atleast_2d(np.asarray(goal_views, dtype=np.float32))
        del scene_ids, goal_scene_ids
        n = views.shape[0]
        if goal_views.shape[0] == 1 and n > 1:
            goal_views = np.repeat(goal_views, n, axis=0)
        with torch.no_grad():
            pairs = torch.from_numpy(
                np.concatenate([views, goal_views], axis=1)).to(self.device)
            probs = torch.softmax(self.net(pairs), dim=-1).cpu().numpy()
        return (probs @ self.centers).astype(np.float64)

    # -- training --------------------------------------------------------
    def sample_pairs(self, scene_ids: np.ndarray, is_first: np.ndarray,
                     valid: np.ndarray, rng: np.random.Generator,
                     pairs_per_row: int = 4) -> tuple:
        """Draw training pairs (t, t+k) inside each window: both rows
        valid, with no episode seam (is_first) crossing the gap. A pair
        MAY span a scene crossing — the leg physically walked from one
        view to the other, so the gap is a true temporal distance. k=0
        pairs (a view against itself) anchor the near end. Exposed
        separately so tests can verify that no training pair crosses an
        episode seam.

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

        # The embedding fits ||e(a)-e(b)|| to a LOW QUANTILE of
        # symlog(gap) over the SAME pairs (pinball loss): the fastest
        # observed transit between two appearances. Identical inputs
        # cannot be pushed apart, near-identical ones are pulled to ~0 by
        # their smallest gaps, so perceptual churn collapses while real
        # travel keeps its price.
        va_t = pairs[:, :VIEW_DIM]
        vb_t = pairs[:, VIEW_DIM:]
        gap_t = torch.from_numpy(
            np.asarray(seqs, dtype=np.float32)).to(self.device)
        dist = torch.norm(self.embed_net(va_t) - self.embed_net(vb_t),
                          dim=-1)
        err = torch.log1p(gap_t) - dist
        embed_loss = torch.maximum(EMBED_QUANTILE * err,
                                   (EMBED_QUANTILE - 1.0) * err).mean()
        self.embed_opt.zero_grad(set_to_none=True)
        embed_loss.backward()
        self.embed_opt.step()
        self.embed_updates += 1
        self.last_embed_loss = float(embed_loss.detach().cpu())
        self._refresh_embed_export()
        return {"reach_pairs": len(seqs), "reach_loss": self.last_loss,
                "reach_updates": self.updates,
                "reach_embed_loss": self.last_embed_loss}

    # -- the exported embedding (keys the place index) -------------------
    def _refresh_embed_export(self) -> None:
        """Snapshot the embed net as numpy weights, on the training
        thread, so consumers never race the optimizer."""

        arrays = {name: tensor.detach().cpu().numpy().copy()
                  for name, tensor in self.embed_net.state_dict().items()}
        self._embed_export = (self.embed_updates, arrays)

    @staticmethod
    def _embed_forward(arrays: dict):
        """A pure-numpy forward of the embed net: the act path must not
        touch torch or the device to key a place."""

        def _ln(x, gain, bias):
            mean = x.mean(axis=-1, keepdims=True)
            var = x.var(axis=-1, keepdims=True)
            return (x - mean) / np.sqrt(var + _LN_EPS) * gain + bias

        def _silu(x):
            return x / (1.0 + np.exp(-x))

        def forward(views: np.ndarray) -> np.ndarray:
            x = np.asarray(views, dtype=np.float32)
            x = _silu(_ln(x @ arrays["0.weight"].T + arrays["0.bias"],
                          arrays["1.weight"], arrays["1.bias"]))
            x = _silu(_ln(x @ arrays["3.weight"].T + arrays["3.bias"],
                          arrays["4.weight"], arrays["4.bias"]))
            return (x @ arrays["6.weight"].T
                    + arrays["6.bias"]).astype(np.float32)

        return forward

    def push_embedding(self, index) -> bool:
        """Re-key `index` (rl.view.PlaceIndex) on the learned embedding.

        A FRESH index (post-load) receives the exact snapshot it was
        keyed on when the checkpoint was written — resuming must not
        silently advance the keying mid-cycle. Otherwise: no-op until the
        embedding has trained `ready_updates` times, when embedding is
        disabled (no tau), or when the index already keys on a recent
        enough version — a push re-embeds every leader, so it must stay
        periodic. Returns True when the index was re-keyed."""

        if self.embed_tau is None:
            return False
        if index.embed_fn is None and self._pushed is not None:
            version, arrays = self._pushed
        else:
            if self._embed_export is None:
                return False
            version, arrays = self._embed_export
            if version < self.ready_updates:
                return False
            if index.embed_fn is not None \
                    and version - index.embed_version < EMBED_REFRESH_UPDATES:
                return False
        index.set_embedder(self._embed_forward(arrays), self.embed_tau,
                           version=version)
        self._pushed = (version, arrays)
        return True

    # -- persistence -----------------------------------------------------
    def state_blob(self) -> bytes:
        buffer = io.BytesIO()
        torch.save({"net": self.net.state_dict(),
                    "opt": self.opt.state_dict(),
                    "updates": self.updates,
                    "horizon": self.horizon,
                    "ready_updates": self.ready_updates,
                    "scenes": self.scenes.state(),
                    "embed_net": self.embed_net.state_dict(),
                    "embed_opt": self.embed_opt.state_dict(),
                    "embed_updates": self.embed_updates,
                    "pushed": self._pushed}, buffer)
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
        # Blobs from before the embedding keep a fresh embed net, which
        # simply is not ready yet — an honest restore, never a crash.
        if "embed_net" in state:
            self.embed_net.load_state_dict(state["embed_net"])
            self.embed_opt.load_state_dict(state["embed_opt"])
            self.embed_updates = int(state.get("embed_updates", 0))
            pushed = state.get("pushed")
            self._pushed = ((int(pushed[0]), dict(pushed[1]))
                            if pushed is not None else None)
            if self.embed_updates > 0:
                self._refresh_embed_export()

    def report(self) -> dict:
        return {"updates": self.updates, "ready": self.ready,
                "loss": (round(self.last_loss, 4)
                         if np.isfinite(self.last_loss) else None),
                "embed": self.embed_updates,
                "scenes": len(self.scenes.state())}


__all__ = ["EMBED_DIM", "EMBED_REFRESH_UPDATES", "ReachMetric",
           "SceneVocab"]
