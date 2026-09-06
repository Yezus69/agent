"""The pilot: one goal-conditioned policy for the whole game.

Nerve cord and descending command in one small network. Inputs per
decision: the frozen eye feature of the current frame, its difference from
the previous one (motion), three breadcrumb goals (the next waypoints'
views, in the same feature space, so "how does the goal differ from here"
is a subtraction), the previous action, and a tiny CNN over the last two
45x80 thumbnails for ledge-level detail the 3x4 grid feature loses. A GRU
carries context. Outputs: a CHUNK of the next 4 decisions for every pad
head (timed chords like Z-then-A are one command), a temporal-distance
head (how far the last goal is, in decisions) and an inverse-dynamics head
(what action took us from this frame to the next; it grounds the controls
in the first minutes of babble).

It learns from the agent's own replay, off-policy, with no reward:
hindsight goal-conditioned supervised learning. A window of T decisions is
a demonstration of how to reach any frame after it; the frames k decisions
past its end are the goals and the actions taken are the targets. Windows
that reached their goal faster than the distance head expects are weighted
up (WGCSL), and windows credited by events (a HUD counter, a scene change
the cortex called progress) are weighted by their valence, so one success
teaches more than a thousand detours. Long routes are the atlas's business:
the pilot only ever gets the next few waypoints.
"""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agent.gamespec import ActionSpace

CHUNK = 4
DIST_EDGES = (2, 4, 8, 16, 32, 64)     # buckets: <=2, <=4, ..., <=64, >64
DIST_CENTERS = (1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0)
UNIMIX = 0.01


def dist_bucket(k: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.array(DIST_EDGES), k, side="left")


def _mixed_log_probs(logits: torch.Tensor, unimix: float = UNIMIX) -> torch.Tensor:
    """log of (1-unimix) * softmax(logits) + unimix / K: a hard floor against a collapsed head."""
    k = logits.shape[-1]
    probs = F.softmax(logits, -1) * (1.0 - unimix) + unimix / k
    return torch.log(probs)


class _ThumbCNN(nn.Module):
    """Two stacked 45x80 colour thumbnails -> 128 features."""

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
    def __init__(self, space: ActionSpace, feat_dim: int = 4608, *, eye_proj: int = 256, goal_proj: int = 128,
                 thumb_proj: int = 128, gru: int = 512, chunk: int = CHUNK, use_thumb: bool = True,
                 use_corr: bool = False, corr_cells: int = 12, corr_proj: int = 128, use_heading: bool = True,
                 heading_static: bool = True) -> None:
        super().__init__()
        self.space = space
        self.axis = space.axis
        # the HEADING head: which way to hold the movement axis to go straight for the goal. Its target is not
        # the action taken (hindsight imitation of a random walk labels a detour's first leg as "the way to
        # the goal": on the sealed benchmark babble's own action scores 0.03 on bend pairs, momentum -0.24)
        # but the mean of the agent's own axis vectors over the remaining path to the goal, quantised: a
        # pixel-only, telemetry-free label that scores 0.47 on the same pairs
        self.use_heading = bool(use_heading)
        self.register_buffer("axis_vec", torch.tensor(space.axis_vectors()))          # (S,2)
        self.D = int(feat_dim)
        self.chunk = int(chunk)
        self.dynamics_lag = 0                 # set by GCSL to the live controller's delay
        self.gru_dim = int(gru)
        self.unimix = UNIMIX
        self.use_thumb = bool(use_thumb)
        self.eye = nn.Sequential(nn.Linear(self.D, eye_proj), nn.LayerNorm(eye_proj), nn.ReLU())
        self.motion = nn.Sequential(nn.Linear(self.D, eye_proj), nn.LayerNorm(eye_proj), nn.ReLU())
        self.goal = nn.Sequential(nn.Linear(self.D, goal_proj), nn.LayerNorm(goal_proj), nn.ReLU())
        self.thumb = _ThumbCNN(thumb_proj) if self.use_thumb else None
        # correspondence: the eye feature is a grid of cells (the eyes pool patch tokens onto gh x gw cells,
        # cell-minor); the cosine between every cell of the current view and every cell of a goal view says
        # WHERE in the current view the goal's content sits - the turn is a shift of that matrix, which a
        # subtraction of two 128-d projections cannot express
        self.use_corr = bool(use_corr) and self.D % int(corr_cells) == 0
        self.cells = int(corr_cells)
        self.corr = nn.Sequential(nn.Linear(2 * self.cells * self.cells, corr_proj), nn.LayerNorm(corr_proj), nn.ReLU()) \
            if self.use_corr else None
        zin = 2 * eye_proj + 5 * goal_proj + (thumb_proj if self.use_thumb else 0) + space.onehot_dim \
            + (corr_proj if self.use_corr else 0)
        self.gru = nn.GRU(zin, gru, batch_first=False)
        # one fused output layer for all chunk x pad heads; sampling is vectorised over heads (a Python
        # loop over 20 heads with a GPU sync each was 9 ms of a 14 ms decision)
        sizes = list(space.sizes) * self.chunk
        self.head_sizes = sizes
        self.out_all = nn.Linear(gru, sum(sizes))
        self.dist = nn.Sequential(nn.Linear(gru + goal_proj, 256), nn.ReLU(), nn.Linear(256, len(DIST_EDGES) + 1))
        # the heading head reads ONLY the current view and the goal views when ``heading_static``: no previous
        # action, no motion, no recurrent state. With those inputs the head learns momentum instead (its label
        # is the executing direction on nine windows in ten): offline it scored +0.4 on babble's previous
        # action and live, fed its own output, it walked a fixed camera-relative direction (progress -0.23)
        self.heading_static = bool(heading_static)
        self.static_dim = eye_proj + 5 * goal_proj + (corr_proj if self.use_corr else 0)
        self.heading = nn.Sequential(nn.Linear(self.static_dim, 512), nn.ReLU(), nn.Linear(512, space.heads[self.axis].size))             if self.heading_static else nn.Linear(gru, space.heads[self.axis].size)
        # Inverse dynamics reads only the two observations. The GRU contains the previous/executing
        # action; with delayed control that action IS the label, so using the GRU leaks the answer.
        self.idm = nn.ModuleList([nn.Linear(2 * eye_proj, h.size) for h in space.heads])
        # the forward model: what the eyes will see after executing a chunk from here. Trained on every
        # window, it lets the arbiter re-rank candidate chunks by how close they bring the goal view -
        # steering that hindsight imitation of a random walk cannot learn (its goals are always downstream
        # of the current motion, so it learns to keep going)
        self.fwd = nn.Sequential(nn.Linear(2 * eye_proj + self.chunk * space.onehot_dim, 1024), nn.ReLU(),
                                 nn.Linear(1024, self.D))
        self.fwd_pending = nn.Linear(space.onehot_dim, 1024, bias=False)
        nn.init.zeros_(self.fwd_pending.weight)
        self.register_buffer("head_offsets", torch.tensor(space.offsets, dtype=torch.long))
        self.value = nn.Sequential(nn.Linear(gru, 256), nn.ReLU(), nn.Linear(256, 1))
        nn.init.orthogonal_(self.out_all.weight, gain=0.01)
        nn.init.zeros_(self.out_all.bias)
        self.register_buffer("dist_centers", torch.tensor(DIST_CENTERS))
        S = max(sizes)
        offsets = np.cumsum([0] + sizes[:-1])
        idx = np.minimum(offsets[:, None] + np.arange(S)[None, :], sum(sizes) - 1)
        mask = (np.arange(S)[None, :] < np.array(sizes)[:, None])
        self.register_buffer("head_idx", torch.tensor(idx, dtype=torch.long))            # (H,S)
        self.register_buffer("head_mask", torch.tensor(mask, dtype=torch.bool))          # (H,S)
        self.register_buffer("head_k", torch.tensor(sizes, dtype=torch.float32))         # (H,)

    @property
    def n_heads(self) -> int:
        return self.space.n_heads

    def initial_state(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(1, batch, self.gru_dim, device=device)

    # -- the shared input stack ------------------------------------------------------------------
    def _inputs(self, feat: torch.Tensor, prev_feat: torch.Tensor, goals: torch.Tensor, thumbs: torch.Tensor | None,
                prev_onehot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """feat, prev_feat (B,D); goals (B,3,D); thumbs (B,45,80,6) uint8; prev_onehot (B,O).
        Returns z (B,zin), eye projection (B,E), goal projections (B,3,G)."""
        e = self.eye(feat.float())
        m = self.motion(feat.float() - prev_feat.float())
        B = feat.shape[0]
        g = self.goal(goals.float().reshape(B * 3, self.D)).reshape(B, 3, -1)
        c = self.goal(feat.float())
        parts = [e, m, g[:, 0], g[:, 1], g[:, 2], g[:, 0] - c, g[:, 2] - c]
        static = [e, g[:, 0], g[:, 1], g[:, 2], g[:, 0] - c, g[:, 2] - c]
        if self.use_thumb:
            parts.append(self.thumb(thumbs))
        if self.use_corr:
            cr = self.corr(self.correspondence(feat, goals))
            parts.append(cr)
            static.append(cr)
        parts.append(prev_onehot)
        self._static = torch.cat(static, dim=-1)       # what the heading head sees (set per call)
        return torch.cat(parts, dim=-1), e, g

    def heading_logits(self, out: torch.Tensor) -> torch.Tensor:
        """Heading logits for the last _inputs call: from the static view/goal features, or the GRU output."""
        if self.heading_static:
            n = int(np.prod(out.shape[:-1]))
            st = self._static[-n:]                  # the last rows: ``out`` may be the final step of a sequence
            return self.heading(st.reshape(*out.shape[:-1], self.static_dim))
        return self.heading(out)

    def correspondence(self, feat: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        """(B, 2*cells*cells): cell-by-cell cosines between the current view and goal views 0 and 2."""
        B = feat.shape[0]
        c = self.cells
        d = self.D // c
        f = F.normalize(feat.float().reshape(B, d, c), dim=1)
        g = F.normalize(goals.float().reshape(B, 3, d, c), dim=2)
        s0 = torch.einsum("bdi,bdj->bij", f, g[:, 0]).reshape(B, -1)
        s2 = torch.einsum("bdi,bdj->bij", f, g[:, 2]).reshape(B, -1)
        return torch.cat([s0, s2], dim=-1)

    def chunk_onehot(self, chunks: torch.Tensor) -> torch.Tensor:
        """chunks (..., C, n_heads) int64 -> (..., C * onehot_dim) float."""
        idx = chunks + self.head_offsets
        oh = torch.zeros(*chunks.shape[:-1], self.space.onehot_dim, device=chunks.device)
        oh.scatter_(-1, idx, 1.0)
        return oh.reshape(*chunks.shape[:-2], self.chunk * self.space.onehot_dim)

    def forward_delta(self, feat: torch.Tensor, prev_feat: torch.Tensor, chunks: torch.Tensor, *,
                      pending_onehot: torch.Tensor | None = None) -> torch.Tensor:
        """feat, prev_feat (B,D); chunks (B,K,C,n) -> predicted CHANGE of the eye feature over the chunk, (B,K,D).
        With delay 1, pending_onehot is the action executing BEFORE the proposed chunk. The target then
        lies chunk+1 steps ahead; omitting that intervention makes its outcome partly unidentifiable.
        The change is what an action decides; the feature itself is mostly the place."""
        if self.dynamics_lag and pending_onehot is None:
            raise ValueError("delayed dynamics requires the currently executing action (pending_onehot)")
        e = self.eye(feat.float()).detach()                                   # the model reads the policy's
        m = self.motion(feat.float() - prev_feat.float()).detach()            # projections but never trains them
        K = chunks.shape[1]
        oh = self.chunk_onehot(chunks)                                        # (B,K,C*O)
        x = torch.cat([e[:, None].expand(-1, K, -1), m[:, None].expand(-1, K, -1), oh], -1)
        hidden = self.fwd[0](x)
        if pending_onehot is not None:
            hidden = hidden + self.fwd_pending(pending_onehot.float())[:, None]
        return self.fwd[2](self.fwd[1](hidden))

    def forward_predict(self, feat: torch.Tensor, prev_feat: torch.Tensor, chunks: torch.Tensor, *,
                        pending_onehot: torch.Tensor | None = None) -> torch.Tensor:
        """Predicted eye feature after the chunk, (B,K,D), unit norm."""
        return F.normalize(feat.float()[:, None] + self.forward_delta(
            feat, prev_feat, chunks, pending_onehot=pending_onehot), dim=-1)

    def score_chunks(self, feat: torch.Tensor, prev_feat: torch.Tensor, chunks: torch.Tensor,
                     goal: torch.Tensor, *, pending_onehot: torch.Tensor | None = None) -> torch.Tensor:
        """(B,K): does the predicted change point toward the goal view? cos(delta_pred, goal - feat)."""
        delta = self.forward_delta(feat, prev_feat, chunks, pending_onehot=pending_onehot)
        want = (goal.float() - feat.float())[:, None]
        return F.cosine_similarity(delta, want, dim=-1)

    def _chunk_logits(self, out: torch.Tensor) -> list[torch.Tensor]:
        """Per-head logits (chunk-major: m*n_heads + i), split from the fused layer."""
        return list(torch.split(self.out_all(out), self.head_sizes, dim=-1))

    def _padded_logits(self, out: torch.Tensor) -> torch.Tensor:
        """(B,H,S) logits with -inf padding beyond each head's size."""
        big = self.out_all(out)                                     # (B,total)
        padded = big[:, self.head_idx]                               # (B,H,S)
        return padded.masked_fill(~self.head_mask[None], float("-inf"))

    def expected_distance(self, out: torch.Tensor, g_last: torch.Tensor) -> torch.Tensor:
        p = F.softmax(self.dist(torch.cat([out, g_last], -1)), -1)
        return (p * self.dist_centers).sum(-1)

    # -- acting -------------------------------------------------------------------------------------
    @torch.no_grad()
    def act(self, feat, prev_feat, goals, thumbs, prev_onehot, h, *, deterministic: bool = False,
            temperature: float = 1.0, n_samples: int = 1, argmax_first: bool = False):
        """One decision for B instances. Returns chunks (B,K,C,n_heads) int64 (K = n_samples; the first is the
        argmax when deterministic), expected distance (B,), h."""
        z, _, g = self._inputs(feat, prev_feat, goals, thumbs, prev_onehot)
        out, h = self.gru(z[None], h)
        out = out[0]
        lg = self._padded_logits(out) / max(1e-3, temperature)     # (B,H,S)
        p = F.softmax(lg, -1) * (1.0 - self.unimix) + self.head_mask[None] * (self.unimix / self.head_k)[None, :, None]
        lsm = torch.log(p.clamp_min(1e-30)).masked_fill(~self.head_mask[None], float("-inf"))
        B = feat.shape[0]
        K = max(1, int(n_samples))
        if deterministic:
            a = lsm.argmax(-1)[:, None].expand(B, K, -1)
        else:
            u = torch.rand(B, K, *lsm.shape[1:], device=lsm.device).clamp_(1e-10, 1.0)
            a = (lsm[:, None] - torch.log(-torch.log(u))).argmax(-1)
            if argmax_first:
                a[:, 0] = lsm.argmax(-1)          # candidate 0 is the policy's best guess; the rest are samples
        chunks = a.reshape(B, K, self.chunk, self.n_heads)
        d = self.expected_distance(out, g[:, 2])
        return chunks, d, h

    @torch.no_grad()
    def head_direction(self, out: torch.Tensor, moving: bool = True) -> torch.Tensor:
        """(B,) the axis value the heading head prefers; ``moving`` excludes the neutral value (a leg must move)."""
        lg = self.heading_logits(out)
        if moving:
            lg = lg.clone()
            lg[:, 0] = float("-inf")
        return lg.argmax(-1)

    def quantise_heading(self, mean_vec: torch.Tensor) -> torch.Tensor:
        """(...,2) mean axis vectors -> (...) the axis value nearest in direction among the full-magnitude
        values; neutral where the mean is short (the path wandered)."""
        v = self.axis_vec                                                     # (S,2)
        mag = v.norm(dim=-1)
        full = mag >= 0.9 * mag.max()
        n = mean_vec.norm(dim=-1, keepdim=True)
        cos = (mean_vec[..., None, :] * v).sum(-1) / (n * mag.clamp_min(1e-6) + 1e-6)   # (...,S)
        cos = cos.masked_fill(~full, -2.0)
        lab = cos.argmax(-1)
        return torch.where(n[..., 0] < 0.25, torch.zeros_like(lab), lab)

    # -- sequences (training) ---------------------------------------------------------------------------
    def forward_seq(self, feat, prev_feat, goals, thumbs, prev_onehot, first, h0):
        """feat/prev_feat (T,B,D); goals (B,3,D); thumbs (T,B,45,80,6) or None; prev_onehot (T,B,O); first (T,B).
        Returns gru out (T,B,G), eye proj (T,B,E), goal proj (B,3,G)."""
        T, B = feat.shape[:2]
        gexp = goals[None].expand(T, B, 3, self.D).reshape(T * B, 3, self.D)
        th = thumbs.reshape(T * B, *thumbs.shape[2:]) if thumbs is not None else None
        z, e, g = self._inputs(feat.reshape(T * B, self.D), prev_feat.reshape(T * B, self.D), gexp, th,
                               prev_onehot.reshape(T * B, -1))
        z = z.reshape(T, B, -1)
        outs = []
        h = h0
        for t in range(T):
            h = h * (1.0 - first[t])[None, :, None]
            o, h = self.gru(z[t:t + 1], h)
            outs.append(o[0])
        return torch.stack(outs), e.reshape(T, B, -1), g.reshape(T, B, 3, -1)[0]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        if "fwd_pending.weight" not in state_dict:
            # Existing policies keep their behaviour. Only the new causal input and the inverse heads
            # (previously trained on delayed labels with action leakage) need fresh parameters.
            state_dict = dict(state_dict)
            state_dict["fwd_pending.weight"] = torch.zeros_like(self.fwd_pending.weight)
            fresh = super().state_dict()
            for key in fresh:
                if key.startswith("idm."):
                    state_dict[key] = fresh[key]
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


# ------------------------------------------------------------------------------------------- learning
@dataclass
class GCSLConfig:
    lr: float = 3e-4
    batch: int = 64            # windows
    T: int = 8                 # decisions per window
    k_min: int = 2
    k_max: int = 24
    geometric: float = 0.2     # k ~ geometric (mean ~5), clipped to [k_min, k_max]: short hops, where the
                               # action is determined by (here, goal); babble's first action toward a goal 12+
                               # decisions away is nearly random (live: legs wandered, 0/216 arrivals)
    mix: tuple = (0.6, 0.2, 0.2)   # ring / reservoir / valued
    prev_drop: float = 0.5     # zero the previous-action input on this share of windows (see pilot docstring)
    dist_coef: float = 0.5
    idm_coef: float = 0.5
    fwd_coef: float = 0.5      # forward model (how the eyes' feature changes over a chunk)
    wgcsl: bool = True         # reachability-advantage weights
    w_clip: tuple = (0.25, 4.0)
    max_grad_norm: float = 1.0
    updates_per_s: float = 12.0    # throttle so the eyes keep their GPU share
    lag: int = 0                   # 1 when the life loop acts one decision late (see Replay.sample)
    heading_coef: float = 1.0      # the heading head's loss (mean-axis-vector hindsight label)
    bend_weight: float = 3.0       # extra weight where the heading label differs from the direction executing now:
                                   # the windows that teach a turn (a tenth of them; the rest say "keep going")
    turn_weight: float = 0.0       # extra weight on decisions where the imitated movement differs from the one
                                   # executing: there momentum is wrong and the goal is the only explanation


class GCSL:
    """Trains a Pilot from the Replay; hands out an actor copy for acting, refreshed after each update."""

    def __init__(self, pilot: Pilot, replay, device, cfg: GCSLConfig | None = None, actor_device=None) -> None:
        """``device`` is where the learner trains (may be a second GPU, next to the VLM); ``actor_device``
        is where the acting copy lives (with the eyes and the atlas). Weights are copied across after
        every update."""
        self.pilot = pilot
        self.replay = replay
        self.device = device
        self.actor_device = actor_device if actor_device is not None else device
        self.cfg = cfg or GCSLConfig()
        if self.cfg.lag not in (0, 1):
            raise ValueError("GCSL supports synchronous control or one pending action (lag 0 or 1)")
        pilot.dynamics_lag = int(self.cfg.lag)
        self.opt = torch.optim.Adam(pilot.parameters(), lr=self.cfg.lr)
        self.actor = copy.deepcopy(pilot).to(self.actor_device).eval()
        self.lock = threading.Lock()
        self.updates = 0
        self.last: dict = {}
        self.space = pilot.space
        self.acc_shuffled = -1.0
        self._stop = False
        self._thread: threading.Thread | None = None

    # -- batches ---------------------------------------------------------------------------------
    def batch(self):
        cfg = self.cfg
        rp = self.replay
        s = rp.sample(cfg.batch, cfg.T, k_min=cfg.k_min, k_max=cfg.k_max, geometric=cfg.geometric,
                      chunk=self.pilot.chunk, mix=cfg.mix, lag=cfg.lag)
        if s is None:
            return None
        dev = self.device
        B, T = s.rows.shape

        def f(rows):
            return torch.from_numpy(rp.feat[rows].astype(np.float32)).to(dev, non_blocking=True)

        feat = f(s.rows).permute(1, 0, 2)                                # (T,B,D)
        prev_feat = f(s.prev).permute(1, 0, 2)
        next_feat = f(s.nxt).permute(1, 0, 2)
        goals = f(s.goal_rows)                                           # (B,3,D)
        fwd_feat = f(s.fwd_rows).permute(1, 0, 2)                        # (T,B,D)
        fwd_mask = torch.from_numpy(s.fwd_mask).to(dev).permute(1, 0)    # (T,B)
        thumbs = None
        if self.pilot.use_thumb:
            th = np.concatenate([rp.thumb[s.prev], rp.thumb[s.rows]], axis=-1)   # (B,T,45,80,6)
            thumbs = torch.from_numpy(th).to(dev, non_blocking=True).permute(1, 0, 2, 3, 4)
        acts = torch.from_numpy(rp.action[s.act_rows].astype(np.int64)).to(dev).permute(1, 0, 2, 3)   # (T,B,C,n)
        executed = torch.from_numpy(rp.action[s.rows].astype(np.int64)).to(dev).permute(1, 0, 2)
        amask = torch.from_numpy(s.act_mask).to(dev).permute(1, 0, 2)                                # (T,B,C)
        prev_a = rp.action[s.rows if cfg.lag else s.prev].astype(np.int64)   # the action executing at this frame
        prev_oh = torch.from_numpy(self.space.onehot(prev_a.reshape(B * T, -1)).reshape(B, T, -1)).to(dev).permute(1, 0, 2)
        pending_oh = prev_oh.clone() if cfg.lag else None
        first = torch.zeros(T, B, device=dev)
        first[0] = 1.0
        k_rem = torch.from_numpy(s.k_rem).to(dev).permute(1, 0)          # (T,B)
        weight = torch.from_numpy(s.weight).to(dev)                       # (B,)
        axis = self._axis
        turn = (rp.action[s.act_rows[:, :, 0]][..., axis] != prev_a[..., axis]).astype(np.float32) * s.act_mask[:, :, 0]
        turn = torch.from_numpy(turn).to(dev).permute(1, 0)               # (T,B)
        # the heading label: the mean of the axis vectors executed from the decision's own frame to the frame
        # before the goal (with lag 1 the decision at t executes from t+1)
        ks = s.k_rem[:, -1]                                                # k past the window end, per window
        M = T - 1 + int(ks.max())
        vec = self.pilot.axis_vec.cpu().numpy()
        path = np.zeros((B, M + 1, 2), dtype=np.float32)
        for m in range(M + 1):
            r, ok = rp.advance(s.rows[:, 0], m)
            within = ok & (m <= T - 2 + ks)                                # actions executed up to the goal frame
            path[:, m] = vec[rp.action[r, axis]] * within[:, None]
        suffix = np.cumsum(path[:, ::-1], axis=1)[:, ::-1]                 # (B,M+1,2): sum from m to the end
        counts = np.cumsum((np.abs(path).sum(-1) > 0) | (np.arange(M + 1)[None, :] <= T - 2 + ks[:, None]), axis=1)
        counts = counts[:, -1][:, None] - np.concatenate([np.zeros((B, 1)), counts[:, :-1]], axis=1)   # remaining rows
        t_idx = np.arange(T) + cfg.lag
        mean_vec = suffix[:, t_idx] / np.maximum(counts[:, t_idx], 1)[..., None]          # (B,T,2)
        head_mask = torch.from_numpy((counts[:, t_idx] >= 1).astype(np.float32)).to(dev).permute(1, 0)
        head_label = self.pilot.quantise_heading(torch.from_numpy(np.ascontiguousarray(mean_vec)).to(dev)).permute(1, 0)
        exec_axis = torch.from_numpy(prev_a[..., axis]).to(dev).permute(1, 0)        # (T,B) the direction executing now
        bend = ((head_label != exec_axis) & (head_label > 0)).float() * head_mask
        head_w = head_mask * (1.0 + cfg.bend_weight * bend)
        return (feat, prev_feat, next_feat, goals, thumbs, acts, amask, prev_oh, first, k_rem, weight, s, fwd_feat, fwd_mask,
                turn, head_label, head_w, executed, pending_oh)

    @property
    def _axis(self) -> int:
        return next((k for k, h in enumerate(self.space.heads) if h.kind == "axis"), 0)

    def update(self, b=None) -> dict | None:
        """One gradient step on a batch (assembled here, or handed in by the prefetch thread)."""
        if b is None:
            b = self.batch()
        if b is None:
            return None
        (feat, prev_feat, next_feat, goals, thumbs, acts, amask, prev_oh, first, k_rem, weight, s, fwd_feat, fwd_mask,
         turn, head_label, head_mask, executed, pending_oh) = b
        cfg = self.cfg
        T, B = feat.shape[:2]
        pilot = self.pilot
        pilot.train()
        if cfg.prev_drop > 0:
            keep = (torch.rand(B, device=self.device) >= cfg.prev_drop).float()
            prev_oh = prev_oh * keep[None, :, None]
        h0 = pilot.initial_state(B, self.device)
        out, e, g = pilot.forward_seq(feat, prev_feat, goals, thumbs, prev_oh, first, h0)
        # distance head (and the reachability weights it yields)
        g_last = g[:, 2][None].expand(T, B, g.shape[-1])
        d_logits = pilot.dist(torch.cat([out, g_last], -1))                          # (T,B,K)
        d_target = torch.from_numpy(dist_bucket(k_rem.cpu().numpy().reshape(-1))).to(self.device)
        d_loss = F.cross_entropy(d_logits.reshape(T * B, -1), d_target, reduction="none").reshape(T, B)
        with torch.no_grad():
            d_pred = (F.softmax(d_logits, -1) * pilot.dist_centers).sum(-1)              # (T,B)
            if cfg.wgcsl:
                w_adv = torch.exp((d_pred - k_rem.float()) / 8.0).clamp(*cfg.w_clip)
            else:
                w_adv = torch.ones_like(d_pred)
            w = w_adv * weight[None, :]
            if cfg.turn_weight > 0:
                w = w * (1.0 + cfg.turn_weight * turn)
            w = w / w.mean()
        # chunk imitation
        logits = pilot._chunk_logits(out)                                             # C*n tensors (T,B,size)
        n = pilot.n_heads
        ce = torch.zeros(T, B, device=self.device)
        stats: dict = {}
        acc_first = 0.0
        for m in range(pilot.chunk):
            for i in range(n):
                lg = logits[m * n + i]
                tgt = acts[:, :, m, i]
                ce_h = F.cross_entropy(lg.reshape(T * B, -1), tgt.reshape(-1), reduction="none").reshape(T, B)
                ce = ce + ce_h * amask[:, :, m]
                if m == 0 and i == 0:
                    with torch.no_grad():
                        acc_first = float(((lg.argmax(-1) == tgt).float() * amask[:, :, 0]).sum() / amask[:, :, 0].sum().clamp_min(1))
                        stats[f"ce_{self.space.heads[0].name}"] = float((ce_h * amask[:, :, 0]).sum() / amask[:, :, 0].sum().clamp_min(1))
        ce = ce / amask.sum(-1).clamp_min(1.0)
        chunk_loss = (ce * w).mean()
        # inverse dynamics: p(executed a_t | e_t, e_{t+1}), regardless of decision delay
        e_next = pilot.eye(next_feat.reshape(T * B, -1).float()).reshape(T, B, -1)
        idm_in = torch.cat([e, e_next], -1)
        idm_loss = torch.zeros((), device=self.device)
        idm_acc = 0.0
        for i, head in enumerate(pilot.idm):
            lg = head(idm_in)
            tgt = executed[:, :, i]
            idm_loss = idm_loss + F.cross_entropy(lg.reshape(T * B, -1), tgt.reshape(-1))
            if i == 0:
                with torch.no_grad():
                    idm_acc = float((lg.argmax(-1) == tgt).float().mean())
        # forward model: the CHANGE of the eye feature over this window's chunk from each step. The loss is on the
        # direction and size of the change (a loss on the resulting feature is dominated by the place and learns
        # nothing about the action: live, 0.90 vs a 0.88 "nothing changes" baseline)
        delta_pred = pilot.forward_delta(feat.reshape(T * B, -1), prev_feat.reshape(T * B, -1),
                                         acts.reshape(T * B, 1, pilot.chunk, n),
                                         pending_onehot=pending_oh.reshape(T * B, -1) if pending_oh is not None else None
                                         )[:, 0].reshape(T, B, -1)
        delta_true = fwd_feat - feat
        dcos = F.cosine_similarity(delta_pred, delta_true, dim=-1)                             # (T,B)
        scale = ((delta_true ** 2).sum(-1) * fwd_mask).sum() / fwd_mask.sum().clamp_min(1.0)       # batch-wide size
        mag = ((delta_pred - delta_true) ** 2).sum(-1) / scale.clamp_min(1e-6)
        fwd_loss = (((1.0 - dcos) + 0.1 * mag) * fwd_mask).sum() / fwd_mask.sum().clamp_min(1.0)
        with torch.no_grad():
            stats["fwd_dcos"] = float((dcos * fwd_mask).sum() / fwd_mask.sum().clamp_min(1.0))
            pred = F.normalize(feat + delta_pred, dim=-1)
            stats["fwd_cos"] = float(((pred * F.normalize(fwd_feat, dim=-1)).sum(-1) * fwd_mask).sum() / fwd_mask.sum().clamp_min(1.0))
            stay_cos = (F.normalize(feat, dim=-1) * F.normalize(fwd_feat, dim=-1)).sum(-1)
            stats["fwd_cos_stay"] = float((stay_cos * fwd_mask).sum() / fwd_mask.sum().clamp_min(1.0))
        loss = chunk_loss + cfg.dist_coef * d_loss.mean() + cfg.idm_coef * idm_loss + cfg.fwd_coef * fwd_loss
        head_acc = 0.0
        if pilot.use_heading and cfg.heading_coef > 0:
            h_logits = pilot.heading_logits(out)                                             # (T,B,S)
            h_ce = F.cross_entropy(h_logits.reshape(T * B, -1), head_label.reshape(-1), reduction="none").reshape(T, B)
            head_loss = (h_ce * w * head_mask).sum() / head_mask.sum().clamp_min(1.0)      # head_mask carries the bend weights
            loss = loss + cfg.heading_coef * head_loss
            with torch.no_grad():
                hm = (head_mask > 0).float()
                head_acc = float(((h_logits.argmax(-1) == head_label).float() * hm).sum() / hm.sum().clamp_min(1))
                bend = (head_mask > 1.0).float()
                stats["acc_heading_bend"] = float(((h_logits.argmax(-1) == head_label).float() * bend).sum() / bend.sum().clamp_min(1))
                stats["heading"] = float(head_loss.detach())
        if self.updates % 10 == 0:
            with torch.no_grad():
                perm = torch.randperm(B, device=self.device)
                out_s, _, _ = pilot.forward_seq(feat, prev_feat, goals[perm], thumbs, prev_oh, first, h0)
                lg0 = pilot._chunk_logits(out_s)[0]
                self.acc_shuffled = float(((lg0.argmax(-1) == acts[:, :, 0, 0]).float()
                                           * amask[:, :, 0]).sum() / amask[:, :, 0].sum().clamp_min(1))
                if pilot.use_heading:
                    hm = (head_mask > 0).float()
                    self.acc_heading_shuffled = float(((pilot.heading_logits(out_s).argmax(-1) == head_label).float()
                                                       * hm).sum() / hm.sum().clamp_min(1))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pilot.parameters(), cfg.max_grad_norm)
        self.opt.step()
        self.updates += 1
        with torch.no_grad():
            stats.update({
                "loss": float(loss.detach()), "chunk": float(chunk_loss.detach()), "dist": float(d_loss.mean().detach()),
                "idm": float(idm_loss.detach()), "acc_stick": acc_first, "acc_stick_shuffled_goal": self.acc_shuffled,
                "acc_idm": idm_acc, "acc_dist": float((d_logits.argmax(-1).reshape(-1) == d_target).float().mean()),
                "acc_heading": head_acc, "acc_heading_shuffled_goal": getattr(self, "acc_heading_shuffled", -1.0),
                "w_mean_adv": float(w_adv.mean()), "src_ring": float((s.source == 0).mean()),
                "src_valued": float((s.source == 2).mean()), "updates": self.updates,
            })
        with self.lock:
            self.actor.load_state_dict({k: v.to(self.actor_device, non_blocking=True) for k, v in pilot.state_dict().items()})
        self.last = stats
        return stats

    # -- background training ---------------------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop = False

        import queue
        q: queue.Queue = queue.Queue(maxsize=2)

        def produce():
            # batch assembly (gathers from the replay, host-to-device copies) is ~4x the gradient step; it runs
            # here so the GPU step never waits for it
            while not self._stop:
                try:
                    b = self.batch()
                except Exception as e:  # noqa: BLE001
                    self.last = {"error": repr(e)}
                    b = None
                if b is None:
                    time.sleep(0.5)
                    continue
                while not self._stop:
                    try:
                        q.put(b, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        def loop():
            period = 1.0 / max(0.1, self.cfg.updates_per_s)
            while not self._stop:
                t0 = time.time()
                try:
                    b = q.get(timeout=0.5)
                except queue.Empty:
                    continue
                try:
                    st = self.update(b)
                except Exception as e:  # noqa: BLE001
                    self.last = {"error": repr(e)}
                    st = None
                dt = time.time() - t0
                if st is not None and dt < period:
                    time.sleep(period - dt)

        self._producer = threading.Thread(target=produce, name="gcsl-batch", daemon=True)
        self._producer.start()
        self._thread = threading.Thread(target=loop, name="gcsl", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None

    def state(self) -> dict:
        return {"pilot": self.pilot.state_dict(), "opt": self.opt.state_dict(), "updates": self.updates,
                "cfg": self.cfg.__dict__}

    def load(self, st: dict) -> None:
        self.pilot.load_state_dict(st["pilot"])
        try:
            self.opt.load_state_dict(st["opt"])
        except Exception:  # noqa: BLE001
            pass
        self.updates = int(st.get("updates", 0))
        with self.lock:
            self.actor.load_state_dict(self.pilot.state_dict())


__all__ = ["Pilot", "GCSL", "GCSLConfig", "CHUNK", "DIST_EDGES", "dist_bucket"]
