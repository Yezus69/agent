"""The sealed OFFLINE steering benchmark: does a policy's chosen stick point at its goal?

Input: a recording from scripts/record_stream.py (the agent's replay rows plus sealed x/y/z per row).
The probe never enters the agent; it judges pilot variants in minutes instead of by a live run's arrivals.

Method
  1. Camera yaw per row (sealed): SM64's stick is camera-relative and Mario runs where the stick points, so
     on rows where babble held one non-neutral stick direction for 3 decisions and Mario moved > MIN_MOVE
     units over the next 2 decisions, yaw = angle(xz displacement) - sign * stick angle. The sign convention
     is chosen by which one makes babble's OWN actions predict its displacement best; the yaw series is
     interpolated per instance across the gaps (the camera swings slowly).
  2. Hindsight pairs on a held-out time slice: (t, goal = t + k) inside one replay segment, k ~ the pilot's
     training distribution, goal at least MIN_GOAL units away. Each policy sees what the pilot sees (feature,
     motion, three breadcrumb goal views, previous action, thumbnails) and answers with a stick value.
  3. Score = cosine between the world direction the stick implies (under the estimated yaw) and the
     direction to the goal position; neutral counts 0. Also the share within 45 degrees ("hit").
     Oracles: babble's own action at t (the ceiling the yaw estimate allows), the previous action
     (momentum), random.

Usage: python scripts/probe_steering.py runs/agent/rec1 [--updates 2000] [--variants base,corr,turn,...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.actions import N64_ACTIONS, STICK_TABLE  # noqa: E402
from agent.pilot import GCSL, GCSLConfig, Pilot  # noqa: E402
from agent.replay import FLAG_CUT, Replay  # noqa: E402

MIN_MOVE = 60.0        # units over 2 decisions for a yaw sample (Mario runs ~200 at full stick)
MIN_GOAL = 120.0       # a hindsight goal closer than this has no direction worth scoring
STICK_DIRS = np.array([(0.0, 0.0)] + [(sx, sy) for sx, sy in STICK_TABLE[1:]], dtype=np.float64)
STICK_ANGLE = np.arctan2(STICK_DIRS[:, 1], STICK_DIRS[:, 0])      # camera-relative angle per stick value
STICK_MAG = np.linalg.norm(STICK_DIRS, axis=1)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------------------------------- recording
class Stream:
    def __init__(self, path: Path) -> None:
        z = np.load(path / "stream.npz")
        self.N = int(z["n_inst"])
        self.steps = int(z["steps"])
        self.feat = z["feat"]                  # (R,D) fp16
        self.thumb = z["thumb"]
        self.action = z["action"].astype(np.int64)
        self.node = z["node"]
        self.flags = z["flags"]
        self.pos = z["pos"].astype(np.float64)
        self.level = z["level"]
        self.dead = z["dead"]
        self.restarted = z["restarted"]
        self.axis = int(z["axis_head"])
        self.R, self.D = self.feat.shape
        # segments as the life loop would cut them (a cut starts a new segment; short stubs stay)
        self.segment = np.zeros(self.R, dtype=np.int64)
        seg = np.arange(self.N)
        seg_len = np.zeros(self.N, dtype=np.int64)
        nxt = self.N
        for s in range(self.steps):
            for i in range(self.N):
                r = s * self.N + i
                if (self.flags[r] & FLAG_CUT) and seg_len[i] >= 8:
                    seg[i] = nxt
                    nxt += 1
                    seg_len[i] = 0
                self.segment[r] = seg[i]
                seg_len[i] += 1
        self.playable = (self.level >= 4) & ~self.dead
        self.clean = self._clean_rows()
        self.yaw, self.yaw_sign, self.yaw_ok = self._camera_yaw()

    def _clean_rows(self) -> np.ndarray:
        """Rows where the stick decides the motion: on land (the recording's first scene has its water below
        y = -100: swimming answers to strokes, not the stick), no B press in the last 8 decisions (punch,
        dive), no camera-group press in the last 5, no cut within 15. Sealed filters for the probe only."""
        N = self.N
        clean = self.playable & ~((self.level == 16) & (self.pos[:, 1] < -100.0))
        heads = N64_ACTIONS.heads
        b = next((k for k, h in enumerate(heads) if h.name == "B"), None)
        c = next((k for k, h in enumerate(heads) if h.size > 2 and k != self.axis), None)
        for k, back in ((b, 8), (c, 5)):
            if k is None:
                continue
            pressed = self.action[:, k] > 0
            for m in range(back + 1):
                sh = m * N
                clean[sh:] &= ~pressed[:self.R - sh]
        cut = (self.flags & FLAG_CUT) > 0
        for m in range(-15, 16):
            sh = m * N
            if sh >= 0:
                clean[sh:] &= ~cut[:self.R - sh]
            else:
                clean[:self.R + sh] &= ~cut[-sh:]
        return clean

    def row(self, step: int, inst: int) -> int:
        return step * self.N + inst

    def _camera_yaw(self) -> tuple[np.ndarray, int, np.ndarray]:
        """Per-row camera yaw estimate (radians), the sign convention, and a validity mask."""
        N, S = self.N, self.steps
        stick = self.action[:, self.axis].reshape(S, N)
        pos = self.pos.reshape(S, N, 3)
        seg = self.segment.reshape(S, N)
        play = self.playable.reshape(S, N)
        best = None
        for sign in (1, -1):
            yaw = np.full((S, N), np.nan)
            for i in range(N):
                for s in range(1, S - 2):
                    v = stick[s, i]
                    if v == 0 or stick[s - 1, i] != v or stick[s + 1, i] != v:
                        continue
                    if not (play[s, i] and play[s + 2, i]) or seg[s, i] != seg[s + 2, i]:
                        continue
                    d = pos[s + 2, i] - pos[s, i]
                    dx, dz = d[0], d[2]
                    if np.hypot(dx, dz) < MIN_MOVE or abs(d[1]) > 150:
                        continue
                    yaw[s, i] = np.arctan2(dz, dx) - sign * STICK_ANGLE[v]
            # interpolate per instance across gaps (unit-circle average), then score the oracle
            full = np.full((S, N), np.nan)
            ok = np.zeros((S, N), dtype=bool)
            for i in range(N):
                idx = np.flatnonzero(~np.isnan(yaw[:, i]))
                if idx.size < 4:
                    continue
                c = np.interp(np.arange(S), idx, np.cos(yaw[idx, i]))
                sn = np.interp(np.arange(S), idx, np.sin(yaw[idx, i]))
                full[:, i] = np.arctan2(sn, c)
                # valid within 15 decisions of a sample and inside the sampled span
                near = np.zeros(S, dtype=bool)
                for j in idx:
                    near[max(0, j - 15):j + 16] = True
                ok[:, i] = near
            score = self._oracle_cos(full.reshape(-1), sign, ok.reshape(-1))
            turn = self._oracle_cos(full.reshape(-1), sign, ok.reshape(-1), turn_only=True)
            log(f"yaw: sign {sign:+d}: babble oracle cosine {score:.3f} on {int(ok.sum())} valid rows; "
                f"on TURN rows (never used for the fit) {turn:.3f}")
            if best is None or turn > best[0]:
                best = (turn, full.reshape(-1), sign, ok.reshape(-1))
        return best[1], best[2], best[3]

    def implied_dir(self, stick: np.ndarray, rows: np.ndarray, sign: int | None = None) -> np.ndarray:
        """(n,2) unit world xz direction implied by stick values at rows (zeros for neutral)."""
        sign = self.yaw_sign if sign is None else sign
        ang = self.yaw[rows] + sign * STICK_ANGLE[stick]
        d = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        d[STICK_MAG[stick] == 0] = 0.0
        return d

    def goal_dir(self, rows: np.ndarray, goal_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.pos[goal_rows] - self.pos[rows]
        dxz = d[:, [0, 2]]
        n = np.linalg.norm(dxz, axis=1)
        return dxz / np.maximum(n, 1e-6)[:, None], n

    def _oracle_cos(self, yaw: np.ndarray, sign: int, ok: np.ndarray, turn_only: bool = False) -> float:
        """Babble's own action at t vs its displacement over t -> t+3, under this yaw series. ``turn_only``:
        rows where the stick direction just changed (held-stick rows fitted the yaw; these did not)."""
        rows = np.flatnonzero(ok)
        rows = rows[(rows + 3 * self.N < self.R) & (rows >= self.N)]
        rows = rows[self.segment[rows] == self.segment[rows + 3 * self.N]]
        stick = self.action[rows, self.axis]
        keep = stick > 0
        if turn_only:
            keep &= self.action[rows - self.N, self.axis] != stick
        rows, stick = rows[keep], stick[keep]
        ang = yaw[rows] + sign * STICK_ANGLE[stick]
        d = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        g, n = self.goal_dir(rows, rows + 3 * self.N)
        m = n > MIN_MOVE
        return float((d[m] * g[m]).sum(1).mean()) if m.any() else -1.0


# --------------------------------------------------------------------------------- pairs and scoring
def hindsight_pairs(st: Stream, rng: np.random.Generator, first_step: int, n_pairs: int, k_min: int, k_max: int,
                    geometric: float, T: int = 8) -> dict:
    """Pairs (t, k) with t >= first_step (held-out slice), goal inside the segment and >= MIN_GOAL away."""
    rows, ks = [], []
    tries = 0
    while len(rows) < n_pairs and tries < n_pairs * 40:
        tries += 1
        s = int(rng.integers(first_step + T, st.steps - k_max - 1))
        i = int(rng.integers(0, st.N))
        r = st.row(s, i)
        k = int(min(k_max, max(k_min, rng.geometric(geometric))))
        g = r + k * st.N
        if st.segment[r] != st.segment[g] or st.segment[r - T * st.N] != st.segment[r]:
            continue
        if not (st.playable[r] and st.playable[g] and st.yaw_ok[r]):
            continue
        if not st.clean[r]:
            continue
        _, n = st.goal_dir(np.array([r]), np.array([g]))
        if n[0] < MIN_GOAL:
            continue
        rows.append(r)
        ks.append(k)
    rows = np.array(rows)
    ks = np.array(ks)
    goals = np.stack([rows + np.maximum(1, np.ceil(ks / 3)).astype(int) * st.N,
                      rows + np.maximum(1, np.ceil(2 * ks / 3)).astype(int) * st.N, rows + ks * st.N], axis=1)
    return {"rows": rows, "k": ks, "goal_rows": goals}


def score_sticks(st: Stream, pairs: dict, stick: np.ndarray) -> dict:
    """cos: mean steering cosine over all pairs. off: over pairs whose goal lies OFF the current motion
    (the previous action's implied direction has cosine < 0.5 with the goal direction) - the pairs where a
    hop needs a turn and momentum is wrong; on: the rest."""
    rows, goals = pairs["rows"], pairs["goal_rows"][:, 2]
    d = st.implied_dir(stick, rows)
    g, _ = st.goal_dir(rows, goals)
    cos = (d * g).sum(1)
    moving = STICK_MAG[stick] > 0
    hit = (cos > np.cos(np.deg2rad(45))) & moving
    mom = (st.implied_dir(st.action[rows - st.N, st.axis], rows) * g).sum(1)
    # the bend subset: the goal lies off the current motion AND far enough ahead (k >= 6) for a turn taken
    # now to have moved the avatar (with inertia, a goal 2-4 decisions out still lies along the old heading,
    # so babble's own action scores badly there and nothing can be learned from that subset)
    off = (mom < 0.5) & (pairs["k"] >= 6)
    # the ceiling on the bend subset: the best of the 8 stick directions under the estimated yaw
    best8 = np.stack([(st.implied_dir(np.full(len(rows), v), rows) * g).sum(1) for v in range(2, 25, 3)], 1).max(1)
    out = {"cos": round(float(cos.mean()), 3), "off": round(float(cos[off].mean()), 3) if off.any() else None,
           "off_norm": round(float((cos[off].mean() - mom[off].mean()) / max(1e-6, best8[off].mean() - mom[off].mean())), 3) if off.any() else None,
           "on": round(float(cos[~off].mean()), 3), "hit": round(float(hit.mean()), 3),
           "hit_off": round(float(hit[off].mean()), 3) if off.any() else None,
           "neutral": round(float((~moving).mean()), 3), "n": int(len(rows)), "n_off": int(off.sum())}
    for lo, hi, name in ((2, 4, "k2-4"), (5, 8, "k5-8"), (9, 24, "k9-24")):
        m = (pairs["k"] >= lo) & (pairs["k"] <= hi)
        if m.any():
            out[name] = round(float(cos[m].mean()), 3)
    # by the camera's turn between now and the goal frame: views overlap only below ~55 degrees, so a policy
    # that reads the goal's layout can only win the first two bins; beyond that only memory can steer
    dyaw = np.abs(np.angle(np.exp(1j * (st.yaw[goals] - st.yaw[rows]))))
    for lo, hi, name in ((0, 25, "dyaw0-25"), (25, 55, "dyaw25-55"), (55, 180, "dyaw55+")):
        m = (dyaw >= np.deg2rad(lo)) & (dyaw < np.deg2rad(hi)) & (pairs["k"] >= 6)
        if m.sum() >= 20:
            out[name] = f"{cos[m].mean():.3f}/n{int(m.sum())}"
    return out


def servo_sticks(st: Stream, pairs: dict, cells_hw: tuple[int, int] = (3, 4), min_match: float = 0.6) -> np.ndarray:
    """Zero-training visual servo on the eyes' grid: for every cell of the goal view find the best-matching
    cell of the current view; the mean horizontal offset (goal column - current column, over confident
    matches) says whether the goal's content sits left or right of where it should be. Left -> stick NW,
    right -> NE, centred -> N (forward); no confident match -> N. A floor every learned variant must beat."""
    rows, goals = pairs["rows"], pairs["goal_rows"][:, 2]
    gh, gw = cells_hw
    c = gh * gw
    d = st.D // c
    f = st.feat[rows].astype(np.float32).reshape(-1, d, c)
    g = st.feat[goals].astype(np.float32).reshape(-1, d, c)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-6
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-6
    sim = np.einsum("bdi,bdj->bij", f, g)                      # (B, cur cell i, goal cell j)
    col = np.arange(c) % gw
    best_i = sim.argmax(1)                                      # (B, j): current cell matching goal cell j
    conf = sim.max(1)                                           # (B, j)
    offset = (col[None, :] - col[best_i]).astype(np.float64)    # goal column - current column of its match
    w = (conf > min_match).astype(np.float64)
    shift = (offset * w).sum(1) / np.maximum(w.sum(1), 1e-6)
    labels = N64_ACTIONS.heads[st.axis].labels
    north, nw, ne = labels.index("N++"), labels.index("NW++"), labels.index("NE++")
    out = np.full(len(rows), north, dtype=np.int64)
    # goal column > matched current column: the goal's content sits to the RIGHT of where it should be in the
    # current view... no: the goal cell j at column c_j is found at current column c_i; the content will be at
    # column c_j once we face the goal, so it must move from c_i to c_j: c_i < c_j means it is currently to
    # the LEFT and we turn left
    out[(shift > 0.5) & (w.sum(1) > 0)] = nw
    out[(shift < -0.5) & (w.sum(1) > 0)] = ne
    return out


def mean_stick_label(st: Stream, rows: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """A pixel-free, telemetry-free hindsight label the AGENT can compute: the mean of its own stick vectors
    over the remaining path to the goal, quantised to the nearest held direction. A detour (north for three,
    then east for three) labels as north-east: the direct camera-relative direction, which the action taken at
    t is not. Neutral when the path barely moved the stick."""
    out = np.zeros(len(rows), dtype=np.int64)
    labels = N64_ACTIONS.heads[st.axis].labels
    dirs = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")
    for j, (r, k) in enumerate(zip(rows, ks)):
        sticks = st.action[r:r + k * st.N:st.N, st.axis]
        v = STICK_DIRS[sticks].mean(0)
        if np.linalg.norm(v) < 0.25 * STICK_MAG[STICK_DIRS.shape[0] - 1]:
            out[j] = 0
            continue
        ang = np.arctan2(v[1], v[0])
        d = int(np.round(ang / (np.pi / 4))) % 8
        out[j] = labels.index(dirs[d] + "++")
    return out


# ------------------------------------------------------------------------------------------ policies
def build_replay(st: Stream, last_step: int) -> Replay:
    """The agent's replay, filled row by row up to last_step (training data only)."""
    rp = Replay(st.N, st.D, N64_ACTIONS.n_heads, ring_steps=max(last_step + 8, 64), window_len=48,
                reservoir_windows=1000, valued_windows=10)
    for s in range(last_step):
        rows = slice(s * st.N, (s + 1) * st.N)
        for i in range(st.N):
            r = s * st.N + i
            if (st.flags[r] & FLAG_CUT) and rp.seg_len[i] >= 8:
                rp.new_segment(i)
        rp.add(st.feat[rows].astype(np.float32), st.thumb[rows], st.action[rows], st.node[rows], st.flags[rows],
               np.full(st.N, -1), np.zeros(st.N))
        if (s + 1) % rp.L == 0:
            for i in range(st.N):
                rp.offer_reservoir(i)
    return rp


def atlas_goal_feats(st: Stream, atlas_dir: Path, pairs: dict) -> np.ndarray | None:
    """(B,3,D) goals as a LEG hands them out: for the node the goal row was localised at, the stored view most
    like the current frame (Atlas.goal_views), for all three breadcrumbs. Pairs whose goal row has no node
    get their exact frame. This is the act-time condition; hindsight training only ever sees exact frames."""
    z = np.load(atlas_dir / "atlas.npz")
    views, n_views = z["views"].astype(np.float32), z["n_views"]
    rows, goals = pairs["rows"], pairs["goal_rows"]
    out = st.feat[goals].astype(np.float32)
    replaced = 0
    for b, r in enumerate(rows):
        cur = st.feat[r].astype(np.float32)
        for j in range(3):
            node = int(st.node[goals[b, j]])
            if 0 <= node < len(n_views):
                vs = views[node, :n_views[node]]
                out[b, j] = vs[int(np.argmax(vs @ cur))]
                replaced += 1
    log(f"atlas goals: {replaced}/{3 * len(rows)} breadcrumbs replaced by stored node views")
    return out


@torch.no_grad()
def pilot_sticks(st: Stream, pilot: Pilot, pairs: dict, device, T: int = 8, batch: int = 256, lag: int = 0,
                 goal_feats: np.ndarray | None = None) -> np.ndarray:
    """What the pilot would press at t, having watched the previous T-1 frames with these goals. ``lag`` 1:
    the live pipeline's semantics (the previous-action input is the action executing from the current frame)."""
    pilot.eval()
    rows, goals = pairs["rows"], pairs["goal_rows"]
    out = np.zeros(len(rows), dtype=np.int64)
    space = pilot.space
    for b0 in range(0, len(rows), batch):
        r = rows[b0:b0 + batch]
        B = len(r)
        seq = r[:, None] + (np.arange(T) - (T - 1))[None, :] * st.N          # (B,T) rows ending at t
        prev = seq - st.N
        prev = np.where(prev >= 0, prev, seq)
        feat = torch.from_numpy(st.feat[seq].astype(np.float32)).to(device).permute(1, 0, 2)
        pfeat = torch.from_numpy(st.feat[prev].astype(np.float32)).to(device).permute(1, 0, 2)
        gf = goal_feats[b0:b0 + batch] if goal_feats is not None else st.feat[goals[b0:b0 + batch]].astype(np.float32)
        g = torch.from_numpy(np.ascontiguousarray(gf)).to(device)
        th = None
        if pilot.use_thumb:
            th = torch.from_numpy(np.concatenate([st.thumb[prev], st.thumb[seq]], axis=-1)).to(device).permute(1, 0, 2, 3, 4)
        pa = st.action[seq] if lag else st.action[prev]                      # the action executing at each frame
        poh = torch.from_numpy(space.onehot(pa.reshape(B * T, -1)).reshape(B, T, -1)).to(device).permute(1, 0, 2)
        first = torch.zeros(T, B, device=device)
        first[0] = 1.0
        o, _, _ = pilot.forward_seq(feat, pfeat, g, th, poh, first, pilot.initial_state(B, device))
        if getattr(pilot, "use_heading", False):
            out[b0:b0 + batch] = pilot.head_direction(o[-1]).cpu().numpy()
        else:
            lg = pilot._chunk_logits(o[-1:])[st.axis][0]                      # first chunk step, stick head
            out[b0:b0 + batch] = lg.argmax(-1).cpu().numpy()
    return out


def train_variant(st: Stream, rp: Replay, name: str, opts: dict, updates: int, device, log_every: int = 250) -> Pilot:
    pilot = Pilot(N64_ACTIONS, feat_dim=st.D, **opts.get("pilot", {})).to(device)
    cfg = GCSLConfig(**opts.get("gcsl", {}))
    learner = GCSL(pilot, rp, device, cfg)
    t0 = time.time()
    for u in range(updates):
        s = learner.update()
        if s is None:
            continue
        if (u + 1) % log_every == 0:
            log(f"  {name}: upd {u + 1} chunk {s['chunk']:.3f} stick {s['acc_stick']:.2f} shuf {s['acc_stick_shuffled_goal']:.2f} "
                f"heading {s.get('acc_heading', 0):.2f} shuf {s.get('acc_heading_shuffled_goal', 0):.2f} bend {s.get('acc_heading_bend', 0):.2f} "
                f"idm {s['acc_idm']:.2f} dcos {s.get('fwd_dcos', 0):.3f} ({(time.time() - t0) / (u + 1) * 1000:.0f} ms/upd)")
    return pilot


@torch.no_grad()
def knn_sticks(st: Stream, pairs: dict, last_train_row: int, device, top: int = 5, m_min: int = 2, m_max: int = 12) -> np.ndarray:
    """Hindsight nearest neighbours: stored rows that looked like here AND whose near future looked like the
    goal; the stick they held wins by vote. No learning; conditioned on both ends, so momentum cannot win."""
    F = torch.from_numpy(st.feat[:last_train_row]).to(device)                      # (R,D) fp16
    seg = torch.from_numpy(st.segment[:last_train_row]).to(device)
    R = F.shape[0]
    rows, goals = pairs["rows"], pairs["goal_rows"][:, 2]
    out = np.zeros(len(rows), dtype=np.int64)
    acts = torch.from_numpy(st.action[:last_train_row, st.axis]).to(device)
    for b0 in range(0, len(rows), 64):
        r = rows[b0:b0 + 64]
        q = torch.from_numpy(st.feat[r]).to(device)                                # (b,D)
        g = torch.from_numpy(st.feat[goals[b0:b0 + 64]]).to(device)
        S = (q @ F.T).float()                                                       # (b,R)
        G = (g @ F.T).float()
        Gmax = torch.full_like(G, -1.0)
        for m in range(m_min, m_max + 1):
            sh = m * st.N
            ok = (seg[:R - sh] == seg[sh:])
            cand = torch.where(ok[None], G[:, sh:], torch.full_like(G[:, sh:], -1.0))
            Gmax[:, :R - sh] = torch.maximum(Gmax[:, :R - sh], cand)
        score = S + Gmax
        idx = score.topk(top, dim=1).indices                                        # (b,top)
        a = acts[idx]                                                               # (b,top)
        for j in range(len(r)):
            vals, counts = torch.unique(a[j], return_counts=True)
            out[b0 + j] = int(vals[counts.argmax()])
    return out


@torch.no_grad()
def edge_sticks(st: Stream, pairs: dict, last_train_row: int, device, top: int = 3, m_max: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Edge memory: at node u aiming at node v, the stick held by stored rows at u whose future reached v,
    the most similar views first. Returns sticks and a coverage mask (pairs where memory had an answer)."""
    node = st.node[:last_train_row]
    seg = st.segment[:last_train_row]
    R = last_train_row
    by_node: dict[int, np.ndarray] = {}
    for u in np.unique(node[node >= 0]):
        by_node[int(u)] = np.flatnonzero(node == u)
    rows, goals = pairs["rows"], pairs["goal_rows"][:, 2]
    out = np.zeros(len(rows), dtype=np.int64)
    cover = np.zeros(len(rows), dtype=bool)
    for j, (r, g) in enumerate(zip(rows, goals)):
        u, v = int(st.node[r]), int(st.node[g])
        if u < 0 or v < 0 or u == v or u not in by_node:
            continue
        cand = by_node[u]
        keep = np.zeros(len(cand), dtype=bool)
        for m in range(1, m_max + 1):
            nr = cand + m * st.N
            ok = nr < R
            keep[ok] |= (node[nr[ok]] == v) & (seg[nr[ok]] == seg[cand[ok]])
        cand = cand[keep]
        if len(cand) == 0:
            continue
        sims = st.feat[cand].astype(np.float32) @ st.feat[r].astype(np.float32)
        best = cand[np.argsort(-sims)[:top]]
        a = st.action[best, st.axis]
        vals, counts = np.unique(a, return_counts=True)
        out[j] = int(vals[counts.argmax()])
        cover[j] = True
    return out, cover


VARIANTS = {
    "base": {"pilot": {"use_heading": False}},
    "turn": {"pilot": {"use_heading": False}, "gcsl": {"turn_weight": 4.0}},
    "corr": {"pilot": {"use_heading": False, "use_corr": True}},
    "corr_turn": {"pilot": {"use_heading": False, "use_corr": True}, "gcsl": {"turn_weight": 4.0}},
    "heading": {"pilot": {"heading_static": False}, "gcsl": {"bend_weight": 0.0}},
    "heading_bend": {"pilot": {"heading_static": False}},
    "heading_static": {},
    "heading_static_corr": {"pilot": {"use_corr": True}},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--variants", default="base")
    ap.add_argument("--pairs", type=int, default=3000)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pilot", default=None, help="a live run's pilot.pt to evaluate instead of training variants")
    ap.add_argument("--lag", type=int, default=0, help="1 for a pilot trained by the live loop")
    ap.add_argument("--atlas", default=None, help="atlas dir: also score goals as stored node views (the act-time condition)")
    args = ap.parse_args()
    from agent.run import training_device
    device = training_device()
    st = Stream(Path(args.rec))
    log(f"stream: {st.R} rows ({st.steps} steps x {st.N}), {int((st.flags & FLAG_CUT).sum())} cuts, "
        f"{len(np.unique(st.segment))} segments, yaw valid {st.yaw_ok.mean():.2f}, sign {st.yaw_sign:+d}")
    rng = np.random.default_rng(args.seed)
    first_eval = int(st.steps * (1.0 - args.holdout))
    cfg0 = GCSLConfig()
    pairs = hindsight_pairs(st, rng, first_eval, args.pairs, cfg0.k_min, cfg0.k_max, cfg0.geometric)
    rows = pairs["rows"]
    results = {}
    results["oracle_babble"] = score_sticks(st, pairs, st.action[rows, st.axis])
    results["momentum_prev"] = score_sticks(st, pairs, st.action[rows - st.N, st.axis])
    results["random"] = score_sticks(st, pairs, rng.integers(1, 25, size=len(rows)))
    results["forward_only"] = score_sticks(st, pairs, np.full(len(rows), N64_ACTIONS.heads[st.axis].labels.index("N++")))
    results["servo_corr"] = score_sticks(st, pairs, servo_sticks(st, pairs))
    results["label_mean_stick"] = score_sticks(st, pairs, mean_stick_label(st, rows, pairs["k"]))
    for k, v in results.items():
        log(f"{k:14s} {v}")
    last_train_row = first_eval * st.N
    t0 = time.time()
    knn = knn_sticks(st, pairs, last_train_row, device)
    results["knn_hindsight"] = score_sticks(st, pairs, knn)
    log(f"{'knn_hindsight':14s} {results['knn_hindsight']} ({time.time() - t0:.1f}s)")
    edge, cover = edge_sticks(st, pairs, last_train_row, device)
    sub = {k: v[cover] if isinstance(v, np.ndarray) else v for k, v in pairs.items()}
    results["edge_memory"] = {**score_sticks(st, sub, edge[cover]), "coverage": round(float(cover.mean()), 3)}
    results["edge_memory"]["oracle_on_covered"] = round(score_sticks(st, sub, st.action[sub["rows"], st.axis])["cos"], 3)
    results["edge_memory"]["knn_on_covered"] = round(score_sticks(st, sub, knn[cover])["cos"], 3)
    log(f"{'edge_memory':14s} {results['edge_memory']}")
    if args.pilot:
        ck = torch.load(args.pilot, map_location=device)
        pilot = Pilot(N64_ACTIONS, feat_dim=st.D).to(device)
        pilot.load_state_dict(ck["pilot"])
        stick = pilot_sticks(st, pilot, pairs, device, lag=args.lag)
        results["live_pilot_exact_goals"] = score_sticks(st, pairs, stick)
        log(f"{'live exact':14s} {results['live_pilot_exact_goals']}")
        if args.atlas:
            gf = atlas_goal_feats(st, Path(args.atlas), pairs)
            stick = pilot_sticks(st, pilot, pairs, device, lag=args.lag, goal_feats=gf)
            results["live_pilot_atlas_goals"] = score_sticks(st, pairs, stick)
            log(f"{'live atlas':14s} {results['live_pilot_atlas_goals']}")
        out = Path(args.out) if args.out else Path(args.rec) / "steering_live.json"
        out.write_text(json.dumps(results, indent=1))
        return 0
    rp = build_replay(st, first_eval)
    log(f"replay: {rp.summary()}")
    for name in args.variants.split(","):
        opts = VARIANTS[name]
        pilot = train_variant(st, rp, name, opts, args.updates, device)
        stick = pilot_sticks(st, pilot, pairs, device)
        results[name] = score_sticks(st, pairs, stick)
        log(f"{name:14s} {results[name]}")
    out = Path(args.out) if args.out else Path(args.rec) / "steering.json"
    out.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
