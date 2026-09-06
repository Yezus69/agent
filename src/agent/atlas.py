"""The atlas: a topological map of the world built from pixels alone.

Nodes are places. Each holds a small BAG OF VIEWS: a centroid of the frozen eye
embedding plus up to ``VIEWS`` extra unit vectors added when the agent was sure
it stood at the place but the camera showed it from an angle the bag did not
cover (Lakitu swings and C-buttons multiply the views of one place; a single
centroid aliased them). A frame's similarity to a node is the max cosine over
its views.

Localisation is a forward-filtered BELIEF per instance rather than a nearest
centroid, because a mountain has many places that look alike and only the
order you pass them tells them apart. Each decision the belief is pushed
through the transition prior (mostly stay, some spread over recorded
out-edges weighted by how often they worked, a little anywhere) and multiplied
by a sharp emission exp(cos / TEMP) over at most ``MAX_CAND`` candidates: the
previous belief's 3-hop neighbourhood plus any node that looks very alike. A
virtual "elsewhere" hypothesis with a fixed emission (a little below the
threshold) competes with the candidates; that is what lets an unfamiliar
place win against a sticky prior, and what lets a predicted place keep the
instance through a poor view (which then joins its bag). The instance is localised iff the top node holds > 0.6 of the
posterior, else it is "between nodes" (-1). A new node is minted only when
nothing known looks alike for ``dwell`` consecutive decisions AND the
posterior mass on the predicted nodes has fallen below one half (a place is
somewhere you can stay; a mid-jump frame is not one). A scene cut (a door, a
load, a death) resets the belief to the nodes previously reached through cut
edges from the last node.

Edges are typed transitions the agent actually made: kind in {walk, cut,
death, drop} with a count, mean decisions, an EMA of leg success (the pilot
reports whether a planned hop worked) and a closed flag after repeated
failures. The planner (Dijkstra) never traverses death or closed edges,
charges cut edges their duration, and taxes edges into dangerous places.
Danger is written along the decisions that preceded a death.

That is the whole map interface the rest of the agent uses:
  observe_all(trackers, feats, frames, cuts) -> node per instance
  plan(a, b)               -> node path by cheapest expected decisions
  waypoints / goal_views   -> the next hops as view vectors for the pilot
  frontier(k)              -> places worth going to next
  leg_result / mark_death  -> what the pilot and the events learned
Nothing here knows coordinates, levels, or the game.
"""

from __future__ import annotations

import heapq
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

KINDS = ("walk", "cut", "death", "drop", "same")   # same: two nodes seen from one spot without moving (headings of one place)


class Edge:
    """A directed transition u -> v. ``count``/``steps`` come from observed
    traversals; ``ema``/``closed``/``fails`` from the pilot's leg reports."""
    __slots__ = ("kind", "count", "steps", "ema", "closed", "fails", "attempts", "successes")

    def __init__(self, kind: str = "walk", count: int = 0, steps: int = 0, ema: float = 1.0, closed: bool = False,
                 fails: int = 0, attempts: int = 0, successes: int = 0) -> None:
        self.kind, self.count, self.steps, self.ema = kind, int(count), int(steps), float(ema)
        self.closed, self.fails, self.attempts, self.successes = bool(closed), int(fails), int(attempts), int(successes)

    @property
    def mean_steps(self) -> float:
        return max(1.0, self.steps / max(1, self.count))

    def to_list(self) -> list:
        return [self.kind, self.count, self.steps, self.ema, self.closed, self.fails, self.attempts, self.successes]

    @classmethod
    def from_list(cls, lst: list) -> "Edge":
        return cls(*lst)

    def __repr__(self) -> str:
        return f"Edge({self.kind}, n={self.count}, steps={self.mean_steps:.1f}, ema={self.ema:.2f}{', closed' if self.closed else ''})"


class Atlas:
    THUMB_HW = (45, 80)
    VIEWS = 8            # extra views per node besides the centroid (slot 0)
    # belief filter constants (design brief section 3)
    STAY, SPREAD, UNIFORM = 0.7, 0.25, 0.05
    NEW = 0.05           # prior weight of the virtual "elsewhere" hypothesis
    NEW_MARGIN = 0.1     # its emission sits this far below the threshold: a node the prior predicts keeps the
                         # instance (and gains a view) down to cos ~0.63 at threshold 0.85; below that the
                         # place is new. At the threshold itself the band for adding views was too narrow (~0.05)
                         # and every camera swing would have minted a duplicate node.
    TEMP = 0.05          # emission temperature: exp(cos / TEMP)
    LOCALISED = 0.6      # top belief needed to call the instance localised
    VIEW_ADD = 0.8       # belief needed to add a view to the top node
    VIEW_MIN_CENT = 0.5  # a new view must still resemble the centroid this much (keeps a node from creeping along a walk)
    HIGH = 0.90          # a node this alike is always a candidate (relocalisation anywhere)
    HOPS, MAX_CAND, MAX_SUPPORT = 3, 64, 16
    DANGER_DECAY = 0.97  # danger written back along the decisions before a death
    HISTORY = 60

    def __init__(self, feat_dim: int, device, *, threshold: float = 0.85, dwell: int = 3, max_nodes: int = 60_000,
                 path: str | Path | None = None, links=None) -> None:
        """``links``: the odometry's FrameLinks; every view is tagged with the camera heading and odometry frame
        it was seen in, and recognising a place from another frame links the frames (a compass across cuts)."""
        self.D = int(feat_dim)
        self.device = device
        self.links = links
        self.compass = None          # the Odometry (set by the life loop): recognised views correct its heading
        self.threshold = float(threshold)
        self.dwell = int(dwell)
        self.max_nodes = int(max_nodes)
        self.path = Path(path) if path else None
        self.S = 1 + self.VIEWS
        cap = 1024
        # views[j, 0] is the centroid; unused slots repeat the centroid so a max over slots is exact
        self.views = np.zeros((cap, self.S, self.D), dtype=np.float32)
        self.view_yaw = np.zeros((cap, self.S), dtype=np.float32)       # camera heading when the view was stored ...
        self.view_frame = np.full((cap, self.S), -1, dtype=np.int64)    # ... and its odometry frame (-1: untagged)
        self._views = torch.zeros((cap, self.S, self.D), dtype=torch.float16, device=device)   # GPU mirror
        self._dirty: list[tuple[int, int, np.ndarray]] = []   # (node, slot, vec) not yet copied to the mirror
        self.n_views: list[int] = []
        self.n = 0
        self.visits: list[int] = []
        self.first_seen: list[int] = []
        self.last_seen: list[int] = []
        self.valence: list[float] = []
        self.deaths: list[int] = []
        self.danger: list[float] = []
        self.start: list[bool] = []
        self.fruitless: list[int] = []
        self.explore: list[float] = []    # frontier weight: 1.0, or less when the place looks like one the cortex
                                          # called wasted (open water, void, sky, a wall); generalised by view similarity
        self.wasted_views: list[np.ndarray] = []
        self.thumbs: list[np.ndarray | None] = []
        self.edges: dict[int, dict[int, Edge]] = {}      # u -> v -> Edge
        self.rev: dict[int, set] = {}
        self._hood: dict[int, list[int]] = {}           # node -> its 3-hop out-neighbourhood (cache; cleared on a new edge)
        self.step = 0
        self.events: list[dict] = []
        self.stats_same = 0      # "same place" edges written
        self.stats_still = 0     # mints avoided because the avatar stood still
        if self.path and (self.path / "atlas.npz").exists():
            self.load()

    # -- nodes -----------------------------------------------------------------
    def _grow(self, need: int) -> None:
        cap = self.views.shape[0]
        if need <= cap:
            return
        new = max(need, cap * 2)
        v = np.zeros((new, self.S, self.D), dtype=np.float32)
        v[:self.n] = self.views[:self.n]
        self.views = v
        vy = np.zeros((new, self.S), dtype=np.float32)
        vy[:self.n] = self.view_yaw[:self.n]
        self.view_yaw = vy
        vf = np.full((new, self.S), -1, dtype=np.int64)
        vf[:self.n] = self.view_frame[:self.n]
        self.view_frame = vf
        self._flush()
        g = torch.zeros((new, self.S, self.D), dtype=torch.float16, device=self.device)
        g[:self.n] = self._views[:self.n]
        self._views = g

    def _flush(self) -> None:
        """Copy pending CPU view writes to the GPU mirror in one transfer."""
        if not self._dirty:
            return
        idx = torch.tensor([j * self.S + s for j, s, _ in self._dirty], dtype=torch.long)
        vs = torch.from_numpy(np.stack([v for _, _, v in self._dirty])).to(torch.float16)
        self._views.view(-1, self.D)[idx.to(self.device)] = vs.to(self.device)
        self._dirty.clear()

    def _set_view(self, j: int, slot: int, vec: np.ndarray) -> None:
        self.views[j, slot] = vec
        self._dirty.append((j, slot, vec))

    @staticmethod
    def _unit(e) -> np.ndarray:
        e = np.asarray(e, dtype=np.float32).reshape(-1)
        return e / (np.linalg.norm(e) + 1e-8)

    def add_node(self, emb: np.ndarray, thumb: np.ndarray | None = None, pose=None) -> int:
        self._grow(self.n + 1)
        e = self._unit(emb)
        j = self.n
        self.views[j, :] = e[None]
        self._dirty.extend((j, s, e) for s in range(self.S))
        self.view_frame[j, :] = -1
        if pose is not None:
            self.view_frame[j, 0], self.view_yaw[j, 0] = int(pose[0]), float(pose[1])
        self.n_views.append(1)
        self.n += 1
        self.visits.append(0)
        self.first_seen.append(self.step)
        self.last_seen.append(self.step)
        self.valence.append(0.0)
        self.deaths.append(0)
        self.danger.append(0.0)
        self.start.append(False)
        self.fruitless.append(0)
        self.explore.append(self._explore_for(e))
        self.thumbs.append(self._thumb(thumb))
        self.edges.setdefault(j, {})
        self.rev.setdefault(j, set())
        return j

    def centroid(self, j: int) -> np.ndarray:
        return self.views[j, 0]

    def node_views(self, j: int) -> np.ndarray:
        """(k, D) float32: the centroid then the extra views of node j."""
        return self.views[j, :self.n_views[j]]

    def add_view(self, j: int, emb: np.ndarray, min_cent: float | None = None, pose=None) -> bool:
        """Add a view to node j; when the bag is full, replace the most redundant
        view (highest cosine to another view) so the bag keeps its spread."""
        e = self._unit(emb)
        if float(e @ self.views[j, 0]) < (self.VIEW_MIN_CENT if min_cent is None else float(min_cent)):
            return False
        k = self.n_views[j]
        if k < self.S:
            slot = k
            self.n_views[j] = k + 1
        else:
            vs = self.views[j, 1:]                      # never replace the centroid
            g = vs @ vs.T
            np.fill_diagonal(g, -1.0)
            slot = 1 + int(np.argmax(g.max(axis=1)))
        self._set_view(j, slot, e)
        if pose is not None:
            self.view_frame[j, slot], self.view_yaw[j, slot] = int(pose[0]), float(pose[1])
        else:
            self.view_frame[j, slot] = -1
        return True

    COMPASS_COS = 0.95    # a stored view this alike says the camera looks the way it looked when the view was tagged
                          # (sealed: cosine >= 0.95 -> heading within ~2 degrees; 0.90-0.93 -> 9 degrees with a heavy
                          # tail, and a compass at 0.90 made the heading worse than the flow alone)
    COMPASS_GAIN = 0.25   # share of the disagreement corrected per decision (a landmark resets the compass gradually)

    def link_frames(self, j: int, emb: np.ndarray, pose, inst: int = -1) -> bool:
        """Localised at node j with camera heading pose = (frame, psi): the best-matching stored view of j carries
        the heading it was tagged with. Same odometry frame: that heading is what the compass should read now -
        pull the odometry's heading toward it (drift and the flow's short reading of turns otherwise leave the
        heading random within a minute of babble). Another frame: link the frames, and once linked, correct too."""
        if self.links is None or pose is None or j < 0 or j >= self.n:
            return False
        vs = self.views[j, :self.n_views[j]]
        sims = vs @ self._unit(emb)
        s = int(np.argmax(sims))
        cos = float(sims[s])
        if cos < self.COMPASS_COS or self.view_frame[j, s] < 0:
            return False
        w = float(np.clip((cos - self.COMPASS_COS) / 0.03, 0.2, 1.0))
        f_tag, psi_tag = int(self.view_frame[j, s]), float(self.view_yaw[j, s])
        f_now, psi_now = int(pose[0]), float(pose[1])
        if f_tag != f_now:
            self.links.note_match(f_now, psi_now, f_tag, psi_tag, w)
            turn = self.links.between(f_tag, f_now)
            if turn is None:
                return True
            psi_tag = psi_tag + turn
        if self.compass is not None and inst >= 0:
            self.compass.correct_heading(inst, psi_tag, self.COMPASS_GAIN * w)
            self.compass.stats["compass"] += 1
        return True

    def _thumb(self, frame) -> np.ndarray | None:
        if frame is None:
            return None
        import cv2
        return cv2.resize(np.asarray(frame, dtype=np.uint8), (self.THUMB_HW[1], self.THUMB_HW[0]), interpolation=cv2.INTER_AREA)

    def set_thumb(self, j: int, frame: np.ndarray) -> None:
        self.thumbs[j] = self._thumb(frame)

    def _update_centroid(self, j: int, emb: np.ndarray) -> None:
        n = self.visits[j]
        if n <= 0 or n > 200:
            return
        c = (self.views[j, 0] * n + emb) / (n + 1)
        c /= (np.linalg.norm(c) + 1e-8)
        self._set_view(j, 0, c.astype(np.float32))

    def start_flag(self, j: int, flag: bool = True) -> None:
        if 0 <= j < self.n:
            self.start[j] = bool(flag)

    def is_start(self, j: int) -> bool:
        return 0 <= j < self.n and self.start[j]

    WASTED_COS = 0.85     # a node this alike to a wasted view inherits its discount
    WASTED_FACTOR = 0.25

    def _explore_for(self, e: np.ndarray) -> float:
        if not self.wasted_views:
            return 1.0
        sims = np.stack(self.wasted_views) @ e
        return self.WASTED_FACTOR if float(sims.max()) > self.WASTED_COS else 1.0

    def discourage_like(self, j: int) -> int:
        """The cortex called node j's place wasted for exploration: every node that looks like it (and every node
        minted later that does) keeps a fraction of its frontier weight. Returns how many nodes were discounted."""
        if not (0 <= j < self.n):
            return 0
        view = self.views[j, 0].astype(np.float32)
        self.wasted_views.append(view)
        if len(self.wasted_views) > 64:
            self.wasted_views.pop(0)
        sims = self.emission(view[None])[0]
        hit = np.flatnonzero(sims > self.WASTED_COS)
        for k in hit:
            self.explore[int(k)] = max(0.05, self.explore[int(k)] * self.WASTED_FACTOR)
        return int(hit.size)

    def note_fruitless(self, j: int) -> None:
        """A return to j that found nothing new: its frontier score decays by 0.3 per call."""
        if 0 <= j < self.n:
            self.fruitless[j] += 1

    # -- emission -----------------------------------------------------------------
    @torch.no_grad()
    def emission(self, feats) -> np.ndarray:
        """feats (B,D) tensor or array -> (B, n) float32 cosine to every node (max over its views)."""
        f = torch.as_tensor(np.asarray(feats, dtype=np.float32)) if isinstance(feats, np.ndarray) else feats
        B = f.shape[0]
        if self.n == 0:
            return np.zeros((B, 0), dtype=np.float32)
        self._flush()
        f = f.to(self.device, torch.float16)
        n = self.n
        sims = f @ self._views[:n].reshape(n * self.S, self.D).T          # (B, n*S)
        return sims.float().view(B, n, self.S).amax(dim=2).cpu().numpy()

    def nearest(self, feats) -> tuple[np.ndarray, np.ndarray]:
        """feats (B,D) -> (index, similarity) per row; index -1 when empty."""
        sims = self.emission(feats)
        if sims.shape[1] == 0:
            return np.full(sims.shape[0], -1), np.zeros(sims.shape[0], dtype=np.float32)
        j = sims.argmax(axis=1)
        return j.astype(np.int64), sims[np.arange(len(j)), j].astype(np.float32)

    # -- localisation with minting ----------------------------------------------
    class Tracker:
        """Per-instance state: the belief over nodes, the last localised node
        (for edges), the candidate for a new node, a short history for danger
        and what was known at the last cut."""
        __slots__ = ("node", "last", "t_last", "b_nodes", "b_prob", "cand", "cand_n", "low_n", "t", "since",
                     "hist", "cut_pending", "cut_from", "cut_t", "pre_cut_hist", "belief_max")

        def __init__(self) -> None:
            self.node = -1            # localised node this decision, -1 = between nodes
            self.last = -1            # last localised node (edges start here)
            self.t_last = 0           # instance time of the last decision localised at ``last``
            self.b_nodes = np.zeros(0, dtype=np.int64)
            self.b_prob = np.zeros(0, dtype=np.float64)
            self.cand = None          # running sum of frames nothing known explains
            self.cand_n = 0
            self.low_n = 0            # consecutive decisions with best emission < threshold and low predicted mass
            self.t = 0                # decisions seen by this instance
            self.since = 0            # decisions since the current node was entered
            self.hist: deque = deque(maxlen=Atlas.HISTORY)   # (node, t) of recent localised decisions
            self.cut_pending = False  # the next localisation closes a cut edge from ``cut_from``
            self.cut_from = -1
            self.cut_t = 0
            self.pre_cut_hist: list = []
            self.belief_max = 0.0

        def belief(self) -> dict[int, float]:
            return {int(j): float(p) for j, p in zip(self.b_nodes, self.b_prob)}

    def new_tracker(self) -> "Atlas.Tracker":
        return Atlas.Tracker()

    def observe(self, tr: "Atlas.Tracker", emb, frame: np.ndarray | None = None, cut: bool = False) -> tuple[int, bool, bool]:
        """One instance, one decision (convenience over observe_all)."""
        e = np.asarray(emb, dtype=np.float32).reshape(1, -1)
        nodes, changed, minted = self.observe_all([tr], e, [frame], [cut])
        return int(nodes[0]), bool(changed[0]), bool(minted[0])

    STATIONARY_MIN_CENT = 0.5   # a view seen while the avatar stood still may be this far from the centroid

    @torch.no_grad()
    def observe_all(self, trackers: list, feats, frames=None, cuts=None, stationary=None, poses=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All instances, one fleet step. ``feats`` (B,D) tensor on any device or
        array. Returns (node, changed, minted) per instance. Edges are recorded
        here: last node -> new node with the decisions it took; a cut makes the
        next such edge a cut edge."""
        self.step += 1
        B = len(trackers)
        if isinstance(feats, torch.Tensor):
            embs = feats.detach().float().cpu().numpy()
        else:
            embs = np.asarray(feats, dtype=np.float32)
        sims = self.emission(feats)          # one GPU pass for the whole fleet
        frames = frames if frames is not None else [None] * B
        cuts = cuts if cuts is not None else [False] * B
        stationary = stationary if stationary is not None else [False] * B
        poses = poses if poses is not None else [None] * B
        nodes = np.full(B, -1, dtype=np.int64)
        changed = np.zeros(B, dtype=bool)
        minted = np.zeros(B, dtype=bool)
        for i, tr in enumerate(trackers):
            nodes[i], changed[i], minted[i] = self._observe_one(tr, embs[i], sims[i], frames[i], bool(cuts[i]),
                                                                bool(stationary[i]), poses[i], i)
        return nodes, changed, minted

    STATIONARY_HOLD = 12   # decisions after leaving a node during which standing still means "still there"

    def _observe_one(self, tr: "Atlas.Tracker", emb: np.ndarray, sims: np.ndarray, frame, cut: bool,
                     stationary: bool = False, pose=None, inst: int = -1) -> tuple[int, bool, bool]:
        """``stationary``: the avatar did not move over the last decisions (neutral movement axis), so a changed
        picture is the same place from another angle: it joins the node's bag of views instead of minting a
        duplicate, and a belief that flips to another known node while standing still makes the two nodes one
        place (a "same" edge). That is how a place becomes recognisable from every approach without the bag
        creeping along a walk (live before this: 1.2 views per node, 6,000 nodes on one lawn, and a third of
        planned hops aimed at a heading the pilot could never see on arrival)."""
        tr.t += 1
        prev = tr.node
        if cut:
            self._reset_after_cut(tr)
        node, bmax, pred_mass, best_cos, best_j = self._filter(tr, sims)
        minted = False
        still_here = stationary and not cut and tr.last >= 0 and tr.t - tr.t_last <= self.STATIONARY_HOLD
        if still_here and node >= 0 and node != tr.last and not self._same(node, tr.last):
            self._traverse(tr.last, node, 1, False, kind="same")
            self._traverse(node, tr.last, 1, False, kind="same")
            self.stats_same += 1
        if self.n == 0 or best_cos < self.threshold:
            e = np.asarray(emb, dtype=np.float32)
            explained = pred_mass >= 0.5 and self.n > 0
            if still_here and node < 0:
                # standing where we were, seeing it from a new angle: a view of that place, not a new place
                node = tr.last
                self.add_view(node, e, self.STATIONARY_MIN_CENT, pose)
                tr.b_nodes, tr.b_prob = np.array([node]), np.array([1.0])
                bmax = 1.0
                tr.cand, tr.cand_n, tr.low_n = None, 0, 0
                self.stats_still += 1
            elif explained:
                tr.cand, tr.cand_n, tr.low_n = None, 0, 0
            else:
                if tr.cand is None:
                    tr.cand, tr.cand_n = e.copy(), 1
                else:
                    tr.cand += e
                    tr.cand_n += 1
                tr.low_n += 1
                if tr.low_n >= self.dwell and self.n < self.max_nodes:
                    node = self.add_node(tr.cand / tr.cand_n, frame, pose)
                    minted = True
                    bmax = 1.0
                    tr.b_nodes, tr.b_prob = np.array([node]), np.array([1.0])
                    tr.cand, tr.cand_n, tr.low_n = None, 0, 0
                    if tr.last >= 0:
                        self.fruitless[tr.last] = 0     # the visit that led here found something new
        else:
            tr.cand, tr.cand_n, tr.low_n = None, 0, 0
        tr.belief_max = float(bmax)
        changed = node != prev
        if node >= 0:
            if node != tr.last or tr.cut_pending:
                if tr.last >= 0 and node != tr.last:      # no self loops (a cut that lands where it left)
                    self._traverse(tr.last, node, max(1, tr.t - tr.t_last), tr.cut_pending)
                tr.cut_pending = False
                tr.since = 0
            elif changed:
                tr.since = 0
            else:
                tr.since += 1
            tr.last, tr.t_last = node, tr.t
            tr.hist.append((node, tr.t))
            self.visits[node] += 1
            self.last_seen[node] = self.step
            if not minted and bmax > self.VIEW_ADD:
                if best_cos >= self.threshold and best_j == node:
                    self._update_centroid(node, emb)
                    if pose is not None and self.view_frame[node, 0] < 0:
                        self.view_frame[node, 0], self.view_yaw[node, 0] = int(pose[0]), float(pose[1])
                elif float(sims[node]) < self.threshold:
                    self.add_view(node, emb, self.STATIONARY_MIN_CENT if stationary else None, pose)
                if pose is not None:
                    self.link_frames(node, emb, pose, inst)
            if changed and self.thumbs[node] is None and frame is not None:
                self.thumbs[node] = self._thumb(frame)
        else:
            tr.since += 1
        tr.node = node
        return node, changed, minted

    def _reset_after_cut(self, tr: "Atlas.Tracker") -> None:
        """The belief after a cut is where cuts from the last node led before; failing that, nothing
        (the picture decides). A global "anywhere a cut has ever led" prior put a death's respawn
        onto the castle lobby node, because the lobby was where the door cut had led (live, 2026-09-05)."""
        u = tr.last
        tr.cut_pending = True
        tr.cut_from = u
        tr.cut_t = tr.t
        tr.pre_cut_hist = list(tr.hist)
        targets = {v: float(e.count) for v, e in self.edges.get(u, {}).items() if e.kind == "cut"} if u >= 0 else {}
        if targets:
            tr.b_nodes = np.array(list(targets), dtype=np.int64)
            p = np.array(list(targets.values()), dtype=np.float64)
            tr.b_prob = p / p.sum()
        else:
            tr.b_nodes, tr.b_prob = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        tr.node = -1

    def _neighbourhood(self, u: int) -> list[int]:
        """Nodes within HOPS out-steps of u (u excluded, nearest first, capped),
        skipping death edges. Cached until the graph gains an edge."""
        hood = self._hood.get(u)
        if hood is None:
            hood = []
            seen = {u}
            ring = [u]
            for _ in range(self.HOPS):
                nxt = []
                for a in ring:
                    for v, e in self.edges.get(a, {}).items():
                        if e.kind != "death" and v not in seen:
                            seen.add(v)
                            hood.append(v)
                            nxt.append(v)
                if len(hood) >= self.MAX_CAND:
                    break
                ring = nxt
            self._hood[u] = hood = hood[:self.MAX_CAND]
        return hood

    def _candidates(self, tr: "Atlas.Tracker", sims: np.ndarray) -> tuple[list[int], list[int]]:
        """Candidate nodes for this decision. Only nodes the emission pass knew
        about (index < len(sims)): another instance may have minted one since."""
        n_s = sims.shape[0]
        cand: dict[int, None] = {}           # an ordered set
        supp: list[int] = []
        if tr.b_nodes.size:
            order = np.argsort(-tr.b_prob)[:self.MAX_SUPPORT] if tr.b_nodes.size > 1 else [0]
            for k in order:
                j = int(tr.b_nodes[k])
                if tr.b_prob[k] > 0.02 and j < n_s:
                    supp.append(j)
                    cand[j] = None
        cand[int(np.argmax(sims))] = None    # the best match anywhere always competes
        high = np.flatnonzero(sims > self.HIGH)
        if high.size:
            for j in high[np.argsort(-sims[high])][:32]:
                cand[int(j)] = None
        for u in supp:
            for v in self._neighbourhood(u):
                if v < n_s:
                    cand[v] = None
            if len(cand) >= self.MAX_CAND:
                break
        return list(cand)[:self.MAX_CAND], supp

    def _filter(self, tr: "Atlas.Tracker", sims: np.ndarray) -> tuple[int, float, float, float, int]:
        """One belief update. Returns (node or -1, top belief, posterior mass on
        the predicted set, best cosine anywhere, its node)."""
        if sims.shape[0] == 0:               # no node existed when the emission was computed
            return -1, 0.0, 0.0, 0.0, -1
        cand, _ = self._candidates(tr, sims)
        m = len(cand)
        pos = {j: i for i, j in enumerate(cand)}
        # the prior is built in plain Python: a few dozen entries, where numpy's per-call overhead dominates
        prior = [self.UNIFORM / m] * m
        pred = [False] * m
        for j, b in zip(tr.b_nodes.tolist(), tr.b_prob.tolist()):
            i = pos.get(j)
            if i is None:
                continue                      # fell out of the candidate set: its mass is dropped
            pred[i] = True
            out = [(pos[v], e.ema) for v, e in self.edges.get(j, {}).items() if e.kind != "death" and v in pos]
            ws = sum(w for _, w in out)
            if ws <= 0:
                prior[i] += (self.STAY + self.SPREAD) * b
            else:
                prior[i] += self.STAY * b
                for k, w in out:
                    prior[k] += self.SPREAD * b * w / ws
                    pred[k] = True
        cand_a = np.array(cand, dtype=np.int64)
        c = sims[cand_a]
        floor = self.threshold - self.NEW_MARGIN
        top = max(float(c.max()), floor)
        post = np.array(prior, dtype=np.float32) * np.exp((c - top) * (1.0 / self.TEMP))
        ps = sum(prior)
        new = ps * self.NEW * np.exp((floor - top) / self.TEMP)   # the prior above sums to ps, not 1
        post *= 1.0 / (float(post.sum()) + new)
        k = int(post.argmax())
        bmax = float(post[k])
        pred_mass = float(post[np.array(pred, dtype=bool)].sum())
        node = cand[k] if bmax > self.LOCALISED else -1
        keep = post > 1e-4
        if keep.any():
            kept = post[keep]
            tr.b_nodes = cand_a[keep]
            tr.b_prob = kept * (1.0 / float(kept.sum()))
        best_j = int(sims.argmax())
        return node, bmax, pred_mass, float(sims[best_j]), best_j

    # -- edges ---------------------------------------------------------------------
    def add_edge(self, u: int, v: int, kind: str = "walk", steps: int = 1, count: int = 1) -> Edge:
        """Record (or reinforce) a transition u -> v of the given kind."""
        return self._traverse(u, v, steps, kind == "cut", kind=kind, count=count)

    def _traverse(self, u: int, v: int, steps: int, cut: bool, *, kind: str | None = None, count: int = 1) -> Edge:
        kind = kind or ("cut" if cut else "walk")
        d = self.edges.setdefault(u, {})
        e = d.get(v)
        if e is None:
            e = d[v] = Edge(kind, count, int(steps) * count)
            self.rev.setdefault(v, set()).add(u)
            self._hood.clear()                # neighbourhoods changed shape
        else:
            e.count += count
            e.steps += int(steps) * count
            # a fresh traversal is the strongest evidence a leg works
            e.ema += 0.2 * (1.0 - e.ema)
            e.fails, e.closed = 0, False
            # the kind is fixed by the first observation; death and drop override it (they are what
            # the planner must respect, and a place you fell or died from is not a place you walked from)
            if kind in ("death", "drop"):
                e.kind = kind
        return e

    def set_kind(self, u: int, v: int, kind: str) -> None:
        assert kind in KINDS, kind
        e = self.edges.get(u, {}).get(v)
        if e is None:
            self.add_edge(u, v, kind, steps=1, count=0)
        else:
            e.kind = kind

    def mark_drop(self, u: int, v: int, steps: int = 1) -> None:
        """A one-way transition the caller saw (a big fall without a death)."""
        self.add_edge(u, v, "drop", steps)

    def leg_result(self, u: int, v: int, success: bool) -> None:
        """The pilot tried to walk u -> v. Success pulls ema_success toward 1,
        failure toward 0 (rate 0.2 after a 0.98 fade); three straight failures
        close the edge until something succeeds or an instance walks it."""
        e = self.edges.get(u, {}).get(v)
        if e is None:
            back = self.edges.get(v, {}).get(u)
            if back is not None and back.kind == "walk":
                e = back                                   # a hop planned backwards: the evidence is about that edge
            else:
                e = self.add_edge(u, v, "walk", steps=1, count=0)
        e.attempts += 1
        e.ema *= 0.98
        e.ema += 0.2 * ((1.0 if success else 0.0) - e.ema)
        if success:
            e.successes += 1
            e.fails, e.closed = 0, False
        else:
            e.fails += 1
            if e.fails >= 3:
                e.closed = True

    def mark_death(self, tr: "Atlas.Tracker") -> bool:
        """The instance died at the last cut and has re-localised: a death edge
        from where it died to where it woke, and danger 0.97**k on the node
        it stood at k decisions before the cut (last 60). Returns whether the
        edge could be written (the instance must be localised)."""
        u, v = tr.cut_from, tr.node
        for node, t in tr.pre_cut_hist:
            if t <= tr.cut_t and 0 <= node < self.n:
                self.danger[node] = max(self.danger[node], self.DANGER_DECAY ** (tr.cut_t - t))
        if u >= 0:
            self.deaths[u] += 1
        if u < 0 or v < 0:
            return False
        self.set_kind(u, v, "death")
        return True

    def note_death(self, j: int) -> None:
        if 0 <= j < self.n:
            self.deaths[j] += 1

    # -- places: nodes joined by "same" edges are one place -------------------------------------
    def _same(self, a: int, b: int) -> bool:
        e = self.edges.get(a, {}).get(b)
        return e is not None and e.kind == "same"

    def place_nodes(self, j: int) -> list[int]:
        """j and every node reachable from it over "same" edges (a place's headings)."""
        if j < 0 or j >= self.n:
            return []
        out = [j]
        seen = {j}
        k = 0
        while k < len(out) and len(out) < 16:
            for v, e in self.edges.get(out[k], {}).items():
                if e.kind == "same" and v not in seen:
                    seen.add(v)
                    out.append(v)
            k += 1
        return out

    def hop_kind(self, a: int, b: int) -> int:
        """1: a recorded edge a -> b (walk/cut/drop); 2: only the reverse b -> a exists (planned backwards);
        3: b is another heading of a's place; 0: nothing known."""
        if a < 0 or b < 0:
            return 0
        e = self.edges.get(a, {}).get(b)
        if e is not None and e.kind == "same":
            return 3
        if e is not None:
            return 1
        back = self.edges.get(b, {}).get(a)
        return 2 if back is not None else 0

    def same_place(self, a: int, b: int) -> bool:
        return a == b or (a >= 0 and b >= 0 and b in self.place_nodes(a))

    # -- planning ------------------------------------------------------------------
    def traversable(self, e: Edge) -> bool:
        return e.kind != "death" and not e.closed

    def edge_cost(self, u: int, v: int) -> float:
        e = self.edges[u][v]
        if e.kind == "same":
            return 1.0                                # a turn of the head
        if e.kind == "cut":
            return e.mean_steps                       # a load costs what it costs
        cost = e.mean_steps / max(e.ema, 0.1) + 50.0 * self.danger[v]
        return cost * (2.0 if e.count < 3 else 1.0)  # rarely taken edges are less trusted

    REVERSE_WALK = 1.5   # a walk edge may be planned backwards at this cost factor: in a 3D world most walks are
                         # reversible, and a fine-grained atlas records each direction only where the agent
                         # happened to go (live: 146 of 177 legs died with "no plan" from the node just entered)

    def _dijkstra(self, src: int, dst: int | None, max_cost: float) -> tuple[dict[int, float], dict[int, int]]:
        dist = {src: 0.0}
        prev: dict[int, int] = {}
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == dst:
                break
            if d > dist.get(u, 1e18) or d > max_cost:
                continue
            for v, e in self.edges.get(u, {}).items():
                if not self.traversable(e):
                    continue
                nd = d + self.edge_cost(u, v)
                if nd < dist.get(v, 1e18):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
            for w in self.rev.get(u, ()):                      # walk edges w -> u, taken backwards
                e = self.edges.get(w, {}).get(u)
                if e is None or e.kind != "walk" or not self.traversable(e):
                    continue
                nd = d + self.REVERSE_WALK * self.edge_cost(w, u)
                if nd < dist.get(w, 1e18):
                    dist[w] = nd
                    prev[w] = u
                    heapq.heappush(pq, (nd, w))
        return dist, prev

    def near_start(self, j: int, hops: int = 2) -> bool:
        """Is node j a start node or within ``hops`` walk edges (either direction) of one? Where the game puts
        the avatar back is a small region, and a fine atlas has several nodes in it."""
        if j < 0 or j >= self.n:
            return False
        if self.start[j]:
            return True
        frontier = {j}
        seen = {j}
        for _ in range(int(hops)):
            nxt = set()
            for u in frontier:
                for v, e in self.edges.get(u, {}).items():
                    if e.kind in ("walk", "same") and v not in seen:
                        nxt.add(v)
                for w in self.rev.get(u, ()):
                    e = self.edges.get(w, {}).get(u)
                    if e is not None and e.kind in ("walk", "same") and w not in seen:
                        nxt.add(w)
            for v in nxt:
                if self.start[v]:
                    return True
            seen |= nxt
            frontier = nxt
            if not frontier:
                break
        return False

    def hop_cost(self, a: int, b: int) -> float:
        """Cost of the hop a -> b as the planner sees it: the edge, or a walk edge b -> a taken backwards."""
        if b in self.edges.get(a, {}):
            return self.edge_cost(a, b)
        back = self.edges.get(b, {}).get(a)
        if back is not None and back.kind == "walk":
            return self.REVERSE_WALK * self.edge_cost(b, a)
        return 1e9

    def path_cost(self, path: list[int]) -> float:
        return float(sum(self.hop_cost(a, b) for a, b in zip(path[:-1], path[1:])))

    def plan(self, src: int, dst: int, max_cost: float = 1e9) -> list[int] | None:
        """Cheapest expected-decisions path src -> dst over open, non-deadly edges."""
        if src < 0 or dst < 0:
            return None
        if src == dst:
            return [src]
        dist, prev = self._dijkstra(src, dst, max_cost)
        if dst not in dist:
            return None
        path = [dst]
        while path[-1] != src:
            path.append(prev[path[-1]])
        return path[::-1]

    def reachable_from(self, src: int) -> dict[int, float]:
        """Expected cost to every node reachable from src."""
        return self._dijkstra(src, None, 1e18)[0]

    @staticmethod
    def waypoints(path: list[int] | None, n: int = 3) -> list[int]:
        """The next n nodes after the current one (path[0]), padded with the last."""
        if not path:
            return []
        nxt = list(path[1:1 + n]) if len(path) > 1 else [path[0]]
        while len(nxt) < n:
            nxt.append(nxt[-1])
        return nxt

    def goal_views(self, node_ids, cur_emb) -> np.ndarray:
        """(len(node_ids), D) float32: per node the stored view most like ``cur_emb`` over the node and the
        other headings of its place, so the pilot's goal is the angle it will actually recognise."""
        cur = self._unit(cur_emb)
        out = np.zeros((len(node_ids), self.D), dtype=np.float32)
        for i, j in enumerate(node_ids):
            if 0 <= j < self.n:
                vs = np.concatenate([self.node_views(int(k)) for k in self.place_nodes(int(j))], axis=0)
                out[i] = vs[int(np.argmax(vs @ cur))]
        return out

    # -- frontier ------------------------------------------------------------------
    def frontier_scores(self, src: int | None = None, *, weights: dict | None = None) -> np.ndarray:
        """A score per node: few visits, few known ways onward, seen recently,
        good valence, safe, not returned to in vain, cheap to reach from src.
        The cortex adds per-node weights (its bonus)."""
        n = self.n
        if n == 0:
            return np.zeros(0)
        visits = np.array(self.visits[:n], dtype=np.float64)
        outdeg = np.array([len(self.edges.get(j, {})) for j in range(n)], dtype=np.float64)
        age = (self.step - np.array(self.first_seen[:n], dtype=np.float64)) / max(1.0, float(self.step))
        val = np.array(self.valence[:n], dtype=np.float64)
        deaths = np.array(self.deaths[:n], dtype=np.float64)
        danger = np.clip(np.array(self.danger[:n], dtype=np.float64), 0.0, 1.0)
        fruitless = np.array(self.fruitless[:n], dtype=np.float64)
        explore = np.array(self.explore[:n], dtype=np.float64)
        # slow places (water, ledges: many decisions per hop into them) are discounted - a large, slow,
        # self-similar region otherwise wins every frontier draw by minting endless near-duplicates
        slow = np.ones(n, dtype=np.float64)
        for j in range(n):
            ins = [self.edges[u][j].mean_steps for u in self.rev.get(j, ()) if j in self.edges.get(u, {})]
            if ins:
                slow[j] = 1.0 + max(0.0, float(np.mean(ins)) - 6.0) / 8.0
        score = 1.0 / np.sqrt(1.0 + visits) * 1.0 / (1.0 + 0.5 * outdeg) * (1.0 + 0.5 * (1.0 - age)) \
            * np.exp(np.clip(val, -3, 3)) / (1.0 + deaths) * (1.0 - danger) * 0.3 ** fruitless / slow * explore
        if src is not None and src >= 0:
            reach = self.reachable_from(src)
            cost = np.array([reach.get(j, np.inf) for j in range(n)])
            score = score / (1.0 + cost / 60.0)      # nearer frontiers first: a trip is paid in decisions
            score[np.isinf(cost)] = 0.0
        if weights:
            for j, w in weights.items():
                if 0 <= int(j) < n:
                    score[int(j)] *= float(w)
        return score

    def frontier(self, k: int, src: int | None = None, *, weights: dict | None = None, rng=None) -> list[int]:
        s = self.frontier_scores(src, weights=weights)
        if s.size == 0 or s.sum() <= 0:
            return []
        if rng is None:
            return [int(j) for j in np.argsort(-s)[:k]]
        p = s / s.sum()
        k = min(k, int((p > 0).sum()))
        return [int(j) for j in rng.choice(len(p), size=k, replace=False, p=p)]

    # -- valence / events -------------------------------------------------------------
    def credit(self, path_nodes: list[int], value: float, decay: float = 0.8) -> None:
        """Credit the nodes leading to an event, nearest first."""
        v = float(value)
        for j in reversed(path_nodes):
            if 0 <= j < self.n:
                self.valence[j] = float(np.clip(self.valence[j] + v, -5.0, 5.0))
            v *= decay

    # -- persistence -------------------------------------------------------------------
    def save(self) -> None:
        if self.path is None:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        n = self.n
        thumbs = np.stack([t if t is not None else np.zeros((*self.THUMB_HW, 3), np.uint8) for t in self.thumbs[:n]]) \
            if n else np.zeros((0, *self.THUMB_HW, 3), np.uint8)
        has_thumb = np.array([t is not None for t in self.thumbs[:n]], dtype=bool)
        np.savez(self.path / "atlas.npz", views=self.views[:n].astype(np.float16), n_views=np.array(self.n_views[:n]),
                 view_yaw=self.view_yaw[:n], view_frame=self.view_frame[:n],
                 thumbs=thumbs, has_thumb=has_thumb,
                 visits=np.array(self.visits[:n]), first_seen=np.array(self.first_seen[:n]),
                 last_seen=np.array(self.last_seen[:n]), valence=np.array(self.valence[:n], dtype=np.float32),
                 deaths=np.array(self.deaths[:n]), danger=np.array(self.danger[:n], dtype=np.float32),
                 start=np.array(self.start[:n], dtype=bool), fruitless=np.array(self.fruitless[:n]),
                 explore=np.array(self.explore[:n], dtype=np.float32))
        edges = {str(u): {str(v): e.to_list() for v, e in d.items()} for u, d in self.edges.items() if d}
        (self.path / "atlas.json").write_text(json.dumps({"n": n, "step": self.step, "threshold": self.threshold,
                                                          "views": self.VIEWS, "edges": edges,
                                                          "events": self.events[-2000:]}))

    def load(self) -> None:
        z = np.load(self.path / "atlas.npz")
        meta = json.loads((self.path / "atlas.json").read_text())
        n = int(meta["n"])
        self._grow(max(n, 1))
        self.n = 0
        self.n_views = []
        self.visits, self.first_seen, self.last_seen, self.valence, self.deaths, self.thumbs = [], [], [], [], [], []
        self.danger, self.start, self.fruitless, self.explore = [], [], [], []
        self.edges, self.rev = {}, {}
        self._hood.clear()
        self._dirty.clear()
        views = z["views"].astype(np.float32)
        for j in range(n):
            self.add_node(views[j, 0], None)
            self.thumbs[j] = z["thumbs"][j] if bool(z["has_thumb"][j]) else None
        if n:
            s = min(views.shape[1], self.S)
            self.views[:n, :s] = views[:, :s]
            self.n_views = [int(min(k, self.S)) for k in z["n_views"]]
            if "view_yaw" in z.files:
                self.view_yaw[:n, :s] = z["view_yaw"][:, :s]
                self.view_frame[:n, :s] = z["view_frame"][:, :s]
            self._dirty.clear()
            self._views[:n] = torch.from_numpy(self.views[:n]).to(self.device, torch.float16)
        self.visits = [int(v) for v in z["visits"]]
        self.first_seen = [int(v) for v in z["first_seen"]]
        self.last_seen = [int(v) for v in z["last_seen"]]
        self.valence = [float(v) for v in z["valence"]]
        self.deaths = [int(v) for v in z["deaths"]]
        self.danger = [float(v) for v in z["danger"]] if "danger" in z else [0.0] * n
        self.start = [bool(v) for v in z["start"]] if "start" in z else [False] * n
        self.fruitless = [int(v) for v in z["fruitless"]] if "fruitless" in z else [0] * n
        self.explore = [float(v) for v in z["explore"]] if "explore" in z else [1.0] * n
        self.step = int(meta.get("step", 0))
        self.threshold = float(meta.get("threshold", self.threshold))
        for u, d in meta.get("edges", {}).items():
            for v, e in d.items():
                self.edges.setdefault(int(u), {})[int(v)] = Edge.from_list(e)
                self.rev.setdefault(int(v), set()).add(int(u))
        self.events = list(meta.get("events", []))

    # -- summaries ----------------------------------------------------------------------
    def summary(self) -> dict:
        n = self.n
        kinds = {k: 0 for k in KINDS}
        closed = 0
        for d in self.edges.values():
            for e in d.values():
                kinds[e.kind] += 1
                closed += int(e.closed)
        tagged = int((self.view_frame[:n, 0] >= 0).sum()) if n else 0
        return {"nodes": n, "tagged": tagged, "edges": sum(kinds.values()), "cut_edges": kinds["cut"], "death_edges": kinds["death"],
                "drop_edges": kinds["drop"], "same_edges": kinds["same"], "closed_edges": closed,
                "views": int(sum(self.n_views[:n])), "still_views": self.stats_still,
                "step": self.step, "visits_total": int(sum(self.visits[:n])),
                "valued": int(sum(1 for v in self.valence[:n] if v > 0.5)),
                "discouraged": int(sum(1 for w in self.explore[:n] if w < 1.0)),
                "deadly": int(sum(1 for d in self.deaths[:n] if d > 0)),
                "dangerous": int(sum(1 for d in self.danger[:n] if d > 0.5))}

    def components(self) -> list[int]:
        """Component id per node under walk/drop edges (undirected): a rough
        'scene' label with no level ids."""
        parent = list(range(self.n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for u, d in self.edges.items():
            for v, e in d.items():
                if e.kind in ("walk", "drop", "same"):
                    ra, rb = find(u), find(v)
                    if ra != rb:
                        parent[ra] = rb
        roots = {}
        out = []
        for j in range(self.n):
            r = find(j)
            out.append(roots.setdefault(r, len(roots)))
        return out

    def record_event(self, ev: dict) -> None:
        self.events.append({**ev, "step": self.step, "wall": time.time()})


__all__ = ["Atlas", "Edge", "KINDS"]
