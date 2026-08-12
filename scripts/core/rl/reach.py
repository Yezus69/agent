"""A LEARNED REACHABILITY METRIC: expected DECISIONS from one state to another.

Read this header before touching anything below it. It carries the law
this module obeys and the reason every earlier progress signal in this
program failed.

WHAT THIS REPLACES, AND WHY.
Three dense progress signals were built here before this one, and each
one was a special case of "walk toward a thing someone named":

  * VISUAL PROMINENCE (rl.field). Phi = how big the referent looks.
    REFUTED at range: |corr(phi, position)| <= .095 over 1741 of the
    agent's own frames. A visual signal at distance is an ORIENTATION
    signal, and an agent satisfies it by AIMING rather than travelling.
  * THE DISPLACEMENT RATCHET (rl.reward). Pay for getting far from the
    start. REFUTED as a directed signal: an undirected locomotion bonus
    is satisfied by the CHEAPEST locomotion available, and in a 3D game
    that is FALLING. Five hours of it taught the agent to live in the
    moat, 964 units BELOW the door it was supposed to reach.
  * PORTALS (rl.portals). Phi = -||pos - pos(a place the scene channel
    was seen to change)||. This one WORKS -- 8079 -> 235 units in 22
    minutes -- and it is CEILINGED, because a scene-transition potential
    is a scene-graph climber and carries exactly zero information about
    anything that happens INSIDE a scene. The first star is at the top
    of a mountain with the scene channel constant the whole way up.

The shared defect is not any of the three quantities. It is that the
POLICY HAS NO GOAL INPUT, so every new objective needed new reward code.
The general thing all three are special cases of is: GIVEN A GOAL STATE,
HOW FAR AM I FROM IT, IN THE ONLY UNIT THAT MATTERS -- DECISIONS.

WHY EUCLIDEAN DISTANCE IS NOT THAT.
The castle moat sits about 964 units directly BELOW the castle door and
about 1500 out horizontally: Euclidean-NEAR (~1783) and temporally FAR
(swim out, climb the shore, run up the steps). Any potential built on
||pos - pos(target)|| tells an agent in the water that it is nearly
there. A metric that counts DECISIONS tells it the truth. Traversability
is not something this module is taught; it is a consequence of the only
thing it is taught, which is which states the game actually connects.

THE CONSTRUCTION (Wang, Isola et al.'s quasimetric RL, adapted).
  * d_theta is a QUASIMETRIC BY CONSTRUCTION: an encoder into a latent
    space and an Interval Quasimetric Embedding head, which satisfies
    d(x,x) = 0, d >= 0, the TRIANGLE INEQUALITY, and asymmetry (a fall
    is cheap in one direction and expensive in the other) for every
    parameter setting, not just at the optimum.
  * The only thing the data is asked for is LOCAL: for every pair of
    consecutive decisions, d(s_t, s_t+1) <= 1. One decision of cost.
  * The objective then PUSHES EVERY OTHER PAIR AS FAR APART AS THE
    TRIANGLE INEQUALITY ALLOWS. Since the triangle inequality is baked
    into the architecture, the largest value it can give a pair is the
    length of the shortest observed path between them. Maximising under
    the local constraint therefore RECOVERS SHORTEST-PATH DISTANCE from
    single transitions alone.

That last property is why this and not regression. The corpus this is
trained on has path efficiency 0.238 -- it WANDERS -- so regressing "how
many decisions actually elapsed between s_t and s_t+k" onto k learns the
wandering, not the distance. QRL never asks how long anything took.

WHAT IS GAME-SPECIFIC HERE: NOTHING. The metric consumes the adapter's
declared position channels and its opaque discrete scene tuple, and it
does not know what any of them mean. Scene ids are looked up in a table
that grows as scenes are discovered, so a state in a scene the metric
has never seen is handled (as maximally-unknown) rather than crashing.

COLD START (rule: a component that silently requires history is
rejected). With no data at all, `ReachMetric.ready` is False and callers
must fall back -- rl.reward falls back to Euclidean shaping, which is
exactly the mechanism this replaces, so an untrained metric degrades to
the previous state of the art rather than to nothing. The metric then
trains ONLINE on the agent's own transitions as they arrive. A corpus is
an ACCELERANT (pretraining), never a dependency.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# The unit of the metric is one DECISION, so a transition between two
# consecutive decisions costs exactly this.
STEP_COST = 1.0


# --------------------------------------------------------------------------
# the quasimetric head
# --------------------------------------------------------------------------
def interval_quasimetric(x: torch.Tensor, y: torch.Tensor,
                         alpha: float = 0.5) -> torch.Tensor:
    """Interval Quasimetric Embedding distance between two latents.

    `x`, `y` are [..., K, D]: K independent components, each a set of D
    interval left-endpoints. Component k's value is the Lebesgue measure
    of the union over d of the intervals [x_kd, max(x_kd, y_kd)]. The K
    values are combined as `alpha * max + (1 - alpha) * mean`.

    Every part of that is a quasimetric, and a convex combination of
    quasimetrics is a quasimetric, so d(x,x) = 0, d >= 0 and the
    triangle inequality hold for ANY parameters. Asymmetry is real and
    load-bearing: falling off a wall is one decision down and many
    decisions back up.

    The measure is computed by sweeping the sorted left endpoints. For
    the segment between the j-th and (j+1)-th smallest left endpoint,
    the intervals that have opened are exactly the first j, so the
    covered part of that segment ends at the running maximum of their
    right endpoints.
    """

    if x.shape != y.shape:
        raise ValueError(f"latents differ in shape: {x.shape} vs {y.shape}")
    if x.ndim < 2:
        raise ValueError("latents must be [..., K, D]")
    left, order = torch.sort(x, dim=-1)
    right = torch.maximum(left, torch.gather(y, -1, order))
    covered_to = torch.cummax(right, dim=-1).values
    # The right edge of each sweep segment is the next left endpoint; the
    # last segment runs to infinity, where the running maximum wins.
    tail = torch.full_like(left[..., :1], float("inf"))
    segment_end = torch.cat([left[..., 1:], tail], dim=-1)
    covered = torch.clamp(torch.minimum(segment_end, covered_to) - left,
                          min=0.0)
    component = covered.sum(-1)
    return alpha * component.max(-1).values \
        + (1.0 - alpha) * component.mean(-1)


# --------------------------------------------------------------------------
# featurisation
# --------------------------------------------------------------------------
class SceneTable:
    """Opaque discrete scene ids -> dense indices, growing on demand.

    Index 0 is reserved for a scene the table has never seen. Nothing
    here knows what a scene IS; the adapter declares the tuple.
    """

    __slots__ = ("capacity", "index", "order")

    UNKNOWN = 0

    def __init__(self, capacity: int = 64) -> None:
        self.capacity = int(capacity)
        self.index: dict[tuple, int] = {}
        self.order: list[tuple] = []

    def __len__(self) -> int:
        return len(self.index)

    def lookup(self, scene) -> int:
        """The dense index of `scene`, or UNKNOWN if it is not in the table."""

        return self.index.get(tuple(int(v) for v in scene), self.UNKNOWN)

    def add(self, scene) -> int:
        scene = tuple(int(v) for v in scene)
        known = self.index.get(scene)
        if known is not None:
            return known
        if len(self.index) + 1 >= self.capacity:
            return self.UNKNOWN
        slot = len(self.index) + 1
        self.index[scene] = slot
        self.order.append(scene)
        return slot

    def state(self) -> dict:
        return {"capacity": self.capacity,
                "order": [list(s) for s in self.order]}

    @classmethod
    def from_state(cls, state: dict) -> "SceneTable":
        table = cls(int(state.get("capacity", 64)))
        for scene in state.get("order", []):
            table.add(tuple(int(v) for v in scene))
        return table


class Normalizer:
    """Running per-channel mean/std over the state vector.

    Fitted from data, never typed. Frozen once `fitted` so a metric's
    inputs cannot drift under a checkpoint.
    """

    __slots__ = ("mean", "scale", "count")

    def __init__(self, channels: int) -> None:
        self.mean = np.zeros(channels, dtype=np.float64)
        self.scale = np.ones(channels, dtype=np.float64)
        self.count = 0

    def fit(self, positions: np.ndarray) -> "Normalizer":
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[0] < 2:
            return self
        self.mean = positions.mean(axis=0)
        spread = positions.std(axis=0)
        # A channel with no spread in the data so far must not blow up.
        self.scale = np.where(spread > 1e-6, spread, 1.0)
        self.count = int(positions.shape[0])
        return self

    def apply(self, positions: np.ndarray) -> np.ndarray:
        return (np.asarray(positions, dtype=np.float64) - self.mean) \
            / self.scale

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "count": self.count}

    @classmethod
    def from_state(cls, state: dict) -> "Normalizer":
        mean = np.asarray(state["mean"], dtype=np.float64)
        norm = cls(len(mean))
        norm.mean = mean
        norm.scale = np.asarray(state["scale"], dtype=np.float64)
        norm.count = int(state.get("count", 0))
        return norm


@dataclass(frozen=True)
class ReachSpec:
    """Every knob of the metric, in one place."""

    channels: int = 3               # adapter-declared position channels
    scene_capacity: int = 64
    scene_dim: int = 8
    fourier_features: int = 64      # per scale; 0 disables
    fourier_scales: tuple = (0.5, 1.0, 2.0, 4.0, 8.0)
    units: int = 256
    layers: int = 3
    latent_k: int = 16              # IQE components
    latent_d: int = 16              # intervals per component
    alpha: float = 0.5              # max/mean mixture inside IQE
    # The maximisation saturates past this many decisions. It is what
    # keeps "push everything apart" bounded, and it should be about the
    # length of the longest journey the metric needs to resolve.
    horizon: float = 400.0
    # The local constraint's tolerance and the dual step. QRL's
    # constrained form: maximise the spread subject to
    # E[relu(d(s,s') - 1)^2] <= tolerance.
    #
    # THE TOLERANCE MUST BE ACHIEVABLE. Measured 2026-08-12 on 3.2M
    # decisions: at 0.01 the constraint is never met, so dual ascent
    # raises the multiplier every single step and never lowers it. Past
    # ~30k steps the penalty dominates the objective and the metric
    # SHRINKS -- mean random-pair distance fell 544 -> 329 and the mean
    # one-decision distance fell 1.06 -> 0.59 between 6k and 48k steps,
    # while the multiplier climbed 58 -> 299. A metric that gets worse the
    # longer it trains is a runaway dual, not a modelling failure, and the
    # symptom to watch for live is `reach_lambda` rising without bound.
    constraint_tolerance: float = 0.25
    lagrange_lr: float = 0.01
    lagrange_init: float = 1.0
    # A ceiling on the price of violating the constraint. Belt and braces
    # for the runaway above: even a mis-set tolerance can then only bias
    # the scale, never collapse the metric over a long run.
    lagrange_max: float = 100.0
    lr: float = 3e-4
    weight_decay: float = 0.0
    # Steps before the metric will call itself READY. Measured
    # 2026-08-12 in the first live smoke: `ready` flipped True after ONE
    # train step, and the goal potential immediately swapped rulers --
    # world units for decisions -- on a network whose mean one-decision
    # distance was 0.10. An untrained metric that says it is ready is
    # worse than no metric, because the caller stops falling back.
    ready_after_steps: int = 2_000
    seed: int = 0

    def to_dict(self) -> dict:
        row = asdict(self)
        row["fourier_scales"] = list(self.fourier_scales)
        return row

    @classmethod
    def from_dict(cls, row: dict) -> "ReachSpec":
        row = dict(row)
        row["fourier_scales"] = tuple(row.get("fourier_scales", ()))
        allowed = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in row.items() if k in allowed})


class ReachNet(nn.Module):
    """State -> latent, with a quasimetric head over pairs of latents.

    RANDOM FOURIER FEATURES are not decoration. A plain MLP over three
    normalised coordinates is smooth, and the whole point of the metric
    is that two points 200 units apart -- one in the water, one on the
    step above it -- must be able to get very different values. Fixed
    random projections at several bandwidths give the network the
    high-frequency capacity to separate them; the objective decides
    whether to use it.
    """

    def __init__(self, spec: ReachSpec) -> None:
        super().__init__()
        self.spec = spec
        generator = torch.Generator().manual_seed(int(spec.seed))
        rows = []
        for scale in spec.fourier_scales:
            if int(spec.fourier_features) <= 0:
                break
            rows.append(torch.randn(spec.channels, int(spec.fourier_features),
                                    generator=generator) * float(scale))
        if rows:
            self.register_buffer("fourier", torch.cat(rows, dim=1))
            feature_dim = spec.channels + 2 * self.fourier.shape[1]
        else:
            self.register_buffer("fourier", torch.zeros(spec.channels, 0))
            feature_dim = spec.channels
        self.scene_embed = nn.Embedding(int(spec.scene_capacity),
                                        int(spec.scene_dim))
        nn.init.normal_(self.scene_embed.weight, std=0.1)
        blocks: list[nn.Module] = []
        dim = feature_dim + int(spec.scene_dim)
        for _ in range(int(spec.layers)):
            blocks.append(nn.Linear(dim, int(spec.units)))
            blocks.append(nn.LayerNorm(int(spec.units), eps=1e-3))
            blocks.append(nn.SiLU())
            dim = int(spec.units)
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(dim, int(spec.latent_k) * int(spec.latent_d))

    def encode(self, position: torch.Tensor,
               scene: torch.Tensor) -> torch.Tensor:
        features = [position]
        if self.fourier.shape[1] > 0:
            projected = 2.0 * math.pi * (position @ self.fourier)
            features.append(torch.sin(projected))
            features.append(torch.cos(projected))
        features.append(self.scene_embed(scene))
        latent = self.head(self.body(torch.cat(features, dim=-1)))
        return latent.reshape(*latent.shape[:-1], int(self.spec.latent_k),
                              int(self.spec.latent_d))

    def distance(self, from_position: torch.Tensor, from_scene: torch.Tensor,
                 to_position: torch.Tensor,
                 to_scene: torch.Tensor) -> torch.Tensor:
        return interval_quasimetric(
            self.encode(from_position, from_scene),
            self.encode(to_position, to_scene),
            float(self.spec.alpha))


# --------------------------------------------------------------------------
# the data side
# --------------------------------------------------------------------------
class TransitionStore:
    """Consecutive decisions, kept as flat arrays with segment breaks.

    A "segment" is a stretch of decisions that really were consecutive.
    Anything that breaks continuity -- an episode boundary, a savestate
    load, a gap in a log -- ends one. The local constraint is only
    sampled across a real edge, because that is the only place the data
    says one decision separates two states.

    Some edges are not contiguity. A scene change is a REAL transition
    that the log records badly: the decision a scene tears down already
    has its position channel reset, so the honest edge runs from the last
    continuous sample before the change to the first stable one after it.
    Callers add those with `add_edge`, and they are what lets one metric
    span a whole scene graph -- which is how this construct SUBSUMES the
    portal potential rather than sitting beside it.

    Two modes, one class.

      capacity = 0   GROW. `add_segment` / `add_edge`, arrays concatenated.
                     For offline work over a fixed corpus.
      capacity > 0   RING. `push` one decision at a time into preallocated
                     arrays, oldest overwritten. For a live run, where
                     concatenating once per decision would be quadratic.
    """

    __slots__ = ("channels", "capacity", "position", "scene", "segment",
                 "follows", "pointer", "count", "_edges", "_edge_from",
                 "_edge_to")

    def __init__(self, channels: int, capacity: int = 0) -> None:
        self.channels = int(channels)
        self.capacity = int(capacity)
        if self.capacity > 0:
            self.position = np.zeros((self.capacity, self.channels),
                                     dtype=np.float32)
            self.scene = np.zeros(self.capacity, dtype=np.int64)
            self.follows = np.zeros(self.capacity, dtype=bool)
            self.segment = np.zeros(0, dtype=np.int64)
        else:
            self.position = np.zeros((0, self.channels), dtype=np.float32)
            self.scene = np.zeros(0, dtype=np.int64)
            self.segment = np.zeros(0, dtype=np.int64)
            self.follows = np.zeros(0, dtype=bool)
        self.pointer = 0
        self.count = 0
        self._edges: list[tuple[int, int]] = []
        self._edge_from: np.ndarray | None = None
        self._edge_to: np.ndarray | None = None

    def __len__(self) -> int:
        if self.capacity > 0:
            return int(self.count)
        return int(self.position.shape[0])

    # -- the live path ----------------------------------------------------
    def push(self, position, scene_id: int, follows: bool) -> int:
        """Store one decision. `follows` = one decision after the last push.

        The caller owns that judgement, because only it knows whether the
        instance was teleported by a savestate load, lost its frame, or
        genuinely walked. A scene crossing IS a follow: it is one decision
        and it is the edge that lets the metric span a scene graph.
        """

        if self.capacity <= 0:
            raise ValueError("push needs a ring; construct with a capacity")
        slot = int(self.pointer)
        self.position[slot] = np.asarray(position,
                                         dtype=np.float32)[:self.channels]
        self.scene[slot] = int(scene_id)
        self.follows[slot] = bool(follows) and self.count > 0
        # The row AFTER this one now holds data from a previous lap, so
        # nothing may claim to follow this decision until it is rewritten.
        self.follows[(slot + 1) % self.capacity] = False
        self.pointer = (slot + 1) % self.capacity
        self.count = min(self.capacity, self.count + 1)
        self._edge_from = None
        return slot

    @property
    def segments(self) -> int:
        return 0 if len(self) == 0 else int(len(np.unique(self.segment)))

    @property
    def extra_edges(self) -> int:
        return len(self._edges)

    def add_segment(self, positions, scenes) -> int:
        """Append one contiguous run of decisions.

        Returns the index the run STARTS at, so a caller that knows about
        an out-of-order edge (a scene change) can name its endpoints.
        """

        positions = np.asarray(positions, dtype=np.float32)
        scenes = np.asarray(scenes, dtype=np.int64)
        if positions.ndim != 2 or positions.shape[1] != self.channels:
            raise ValueError(
                f"positions must be [n, {self.channels}], got {positions.shape}")
        if scenes.shape[0] != positions.shape[0]:
            raise ValueError("scene ids and positions differ in length")
        base = len(self)
        if positions.shape[0] < 1:
            return base
        segment_id = 0 if self.segment.size == 0 else int(self.segment[-1]) + 1
        self.position = np.concatenate([self.position, positions], axis=0)
        self.scene = np.concatenate([self.scene, scenes], axis=0)
        self.segment = np.concatenate([
            self.segment,
            np.full(positions.shape[0], segment_id, dtype=np.int64)], axis=0)
        self._edge_from = None
        return base

    def add_edge(self, source: int, target: int) -> None:
        """One decision separates these two stored states, out of order."""

        if not (0 <= source < len(self) and 0 <= target < len(self)):
            raise IndexError("edge endpoints must be stored states")
        self._edges.append((int(source), int(target)))
        self._edge_from = None

    def _build_edges(self) -> None:
        if self.capacity > 0:
            if self.count < 2:
                self._edge_from = np.zeros(0, dtype=np.int64)
                self._edge_to = np.zeros(0, dtype=np.int64)
                return
            target = np.flatnonzero(self.follows[:self.count]
                                    if self.count < self.capacity
                                    else self.follows).astype(np.int64)
            source = (target - 1) % self.capacity
            # A row whose predecessor has already been overwritten is not
            # an edge any more: the ring wrapped between them.
            live = source != self.pointer
            self._edge_from = source[live]
            self._edge_to = target[live]
            return
        if len(self) < 2:
            contiguous = np.zeros(0, dtype=np.int64)
        else:
            same = self.segment[:-1] == self.segment[1:]
            contiguous = np.flatnonzero(same).astype(np.int64)
        extra = np.array(self._edges, dtype=np.int64).reshape(-1, 2)
        self._edge_from = np.concatenate([contiguous, extra[:, 0]])
        self._edge_to = np.concatenate([contiguous + 1, extra[:, 1]])

    def edges(self) -> tuple:
        """(from, to) index arrays over every one-decision edge. Cached."""

        if self._edge_from is None:
            self._build_edges()
        return self._edge_from, self._edge_to

    def pairs(self) -> np.ndarray:
        """Backwards-compatible view: the `from` side of every edge."""

        return self.edges()[0]

    def sample_transitions(self, count: int, rng) -> tuple:
        source, target = self.edges()
        if source.size == 0:
            raise ValueError("no consecutive transitions in the store")
        picked = rng.integers(0, source.size, size=int(count))
        return source[picked], target[picked]

    def sample_pairs(self, count: int, rng) -> tuple:
        """Independent random state pairs -- what the objective spreads."""

        total = len(self)
        if total < 2:
            raise ValueError("not enough states in the store")
        span = self.capacity if (self.capacity > 0
                                 and self.count >= self.capacity) else total
        return (rng.integers(0, span, size=int(count)),
                rng.integers(0, span, size=int(count)))


# --------------------------------------------------------------------------
# the metric
# --------------------------------------------------------------------------
class ReachMetric:
    """Train and query d(s, g) in decisions. Game-agnostic throughout."""

    def __init__(self, spec: ReachSpec | None = None,
                 device: str = "cpu") -> None:
        self.spec = spec or ReachSpec()
        self.device = torch.device(device)
        self.net = ReachNet(self.spec).to(self.device)
        self.scenes = SceneTable(int(self.spec.scene_capacity))
        self.normalizer = Normalizer(int(self.spec.channels))
        self.optimizer = torch.optim.Adam(
            self.net.parameters(), lr=float(self.spec.lr),
            weight_decay=float(self.spec.weight_decay))
        # The dual variable of the constrained problem, kept positive by
        # a softplus so it can never flip sign and reward violation.
        self.lagrange = torch.tensor(
            float(np.log(np.expm1(max(1e-4, self.spec.lagrange_init)))),
            device=self.device, requires_grad=True)
        self.lagrange_optimizer = torch.optim.Adam(
            [self.lagrange], lr=float(self.spec.lagrange_lr))
        self.train_steps = 0
        self.fitted = False
        # What `load` changed about the dual, for the run's report.
        self.retuned: dict = {}

    # -- readiness -------------------------------------------------------
    @property
    def ready(self) -> bool:
        """False until the metric has been fitted. Callers MUST check.

        A metric that has seen nothing returns numbers that mean nothing,
        and the honest behaviour of a caller is to fall back to whatever
        it did before this module existed. This is the cold-start
        contract, and tests/test_rl_reach.py enforces that a fresh metric
        reports False.
        """

        return self.fitted and self.train_steps >= int(
            getattr(self.spec, "ready_after_steps", 1))

    # -- encoding --------------------------------------------------------
    def _tensors(self, positions, scenes) -> tuple:
        normalized = self.normalizer.apply(np.asarray(positions,
                                                      dtype=np.float64))
        position = torch.as_tensor(normalized, dtype=torch.float32,
                                   device=self.device)
        scene = torch.as_tensor(np.asarray(scenes, dtype=np.int64),
                                device=self.device)
        return position, scene

    def scene_ids(self, scenes) -> np.ndarray:
        """Dense ids for a sequence of adapter scene tuples (no growth)."""

        return np.array([self.scenes.lookup(s) for s in scenes],
                        dtype=np.int64)

    def observe_scenes(self, scenes) -> None:
        for scene in scenes:
            self.scenes.add(scene)

    # -- fitting ---------------------------------------------------------
    def fit_inputs(self, store: TransitionStore) -> None:
        """Freeze the input normalisation from what the store holds.

        In ring mode the tail of the array is unwritten zeros until the
        first lap, and fitting on those would put the normaliser's mean
        somewhere the agent has never been.
        """

        if len(store) >= 2:
            self.normalizer.fit(store.position[:len(store)]
                                if store.capacity > 0 else store.position)
            self.fitted = True

    def train_step(self, store: TransitionStore, batch_size: int,
                   rng) -> dict:
        """One QRL step: spread random pairs, hold transitions at <= 1."""

        if not self.fitted:
            self.fit_inputs(store)
        source, target = store.sample_transitions(batch_size, rng)
        left, right = store.sample_pairs(batch_size, rng)

        transition_from = self._tensors(store.position[source],
                                        store.scene[source])
        transition_to = self._tensors(store.position[target],
                                      store.scene[target])
        pair_from = self._tensors(store.position[left], store.scene[left])
        pair_to = self._tensors(store.position[right], store.scene[right])

        local = self.net.distance(*transition_from, *transition_to)
        spread = self.net.distance(*pair_from, *pair_to)
        ceiling = float(getattr(self.spec, "lagrange_max", 100.0))

        # The maximisation, made bounded: -softplus(horizon - d) rises
        # with d and saturates at zero once d is well past the horizon, so
        # no pair can be pushed to infinity and dominate the batch.
        horizon = float(self.spec.horizon)
        objective = -torch.nn.functional.softplus(horizon - spread).mean()
        violation = torch.clamp(local - STEP_COST, min=0.0).pow(2).mean()
        multiplier = torch.nn.functional.softplus(self.lagrange)
        tolerance = float(self.spec.constraint_tolerance)
        priced = torch.clamp(multiplier, max=ceiling)

        loss = -objective + priced.detach() * (violation - tolerance)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

        # Dual ASCENT on the multiplier: a violated constraint raises the
        # price of violating it next step. Capped, because an unachievable
        # tolerance would otherwise raise it forever (see ReachSpec).
        dual_loss = -multiplier * (violation.detach() - tolerance)
        self.lagrange_optimizer.zero_grad(set_to_none=True)
        dual_loss.backward()
        self.lagrange_optimizer.step()
        with torch.no_grad():
            cap = float(np.log(np.expm1(ceiling))) if ceiling < 60 else ceiling
            self.lagrange.clamp_(max=cap)

        self.train_steps += 1
        return {
            "reach_loss": float(loss.detach()),
            "reach_spread": float(spread.mean().detach()),
            "reach_local": float(local.mean().detach()),
            "reach_violation": float(violation.detach()),
            # The runaway tripwire. If this sits at the ceiling while
            # `reach_spread` falls, the tolerance is unachievable and the
            # metric is being squeezed rather than learned.
            "reach_lambda": float(priced.detach()),
            "reach_steps": self.train_steps,
        }

    # -- querying ---------------------------------------------------------
    @torch.no_grad()
    def distance(self, from_positions, from_scenes, to_positions,
                 to_scenes) -> np.ndarray:
        """-> [n] expected decisions. Broadcasts a single goal over many."""

        from_positions = np.atleast_2d(np.asarray(from_positions,
                                                  dtype=np.float64))
        to_positions = np.atleast_2d(np.asarray(to_positions,
                                                dtype=np.float64))
        from_scenes = np.atleast_1d(np.asarray(from_scenes, dtype=np.int64))
        to_scenes = np.atleast_1d(np.asarray(to_scenes, dtype=np.int64))
        if to_positions.shape[0] == 1 and from_positions.shape[0] > 1:
            to_positions = np.repeat(to_positions, from_positions.shape[0], 0)
            to_scenes = np.repeat(to_scenes, from_positions.shape[0], 0)
        value = self.net.distance(*self._tensors(from_positions, from_scenes),
                                  *self._tensors(to_positions, to_scenes))
        return value.detach().cpu().numpy()

    def distance_one(self, from_state, to_state) -> float:
        """d(s, g) for two adapter GameStates. The reward side's entry point."""

        return float(self.distance(
            [from_state.position], [self.scenes.lookup(from_state.scene)],
            [to_state.position], [self.scenes.lookup(to_state.scene)])[0])

    # -- persistence -------------------------------------------------------
    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "spec": self.spec.to_dict(),
            "net": self.net.state_dict(),
            "scenes": self.scenes.state(),
            "normalizer": self.normalizer.state(),
            "lagrange": float(self.lagrange.detach().cpu()),
            "train_steps": self.train_steps,
            "fitted": self.fitted,
        }, path)
        return path

    @classmethod
    def load(cls, path: Path, device: str = "cpu",
             retune: bool = True) -> "ReachMetric":
        """Restore a metric, RETUNING ITS DUAL to this build's defaults.

        A saved metric carries the tolerance it was trained with, and the
        one on disk from 2026-08-12 carries 0.01 -- the value measured to
        be UNACHIEVABLE on this corpus. Loading it verbatim starts a live
        run with the multiplier already at its ceiling: over 30 minutes
        of online training `reach_local` fell 0.75 -> 0.40 while
        `reach_lambda` never moved off 100, which is the runaway dual
        recorded above, resumed rather than repeated. Only the DUAL's
        knobs are replaced -- tolerance, step, ceiling -- because every
        architectural field has to keep matching the weights. The
        multiplier itself is reset when the file's tolerance was tighter
        than this build's, since a multiplier learned under an
        unachievable constraint is a number about a constraint that no
        longer applies. `retune=False` reproduces the old behaviour
        exactly, for re-running an experiment as it was run.
        """

        blob = torch.load(Path(path), map_location=device, weights_only=False)
        spec = ReachSpec.from_dict(blob["spec"])
        default = ReachSpec()
        retuned: dict = {}
        if retune:
            for field in ("constraint_tolerance", "lagrange_lr",
                          "lagrange_init", "lagrange_max"):
                was, now = getattr(spec, field), getattr(default, field)
                if was != now:
                    retuned[field] = [was, now]
            spec = replace(spec, constraint_tolerance=default.constraint_tolerance,
                           lagrange_lr=default.lagrange_lr,
                           lagrange_init=default.lagrange_init,
                           lagrange_max=default.lagrange_max)
        metric = cls(spec, device=device)
        metric.net.load_state_dict(blob["net"])
        metric.scenes = SceneTable.from_state(blob["scenes"])
        metric.normalizer = Normalizer.from_state(blob["normalizer"])
        lagrange = float(blob["lagrange"])
        if "constraint_tolerance" in retuned:
            was, now = retuned["constraint_tolerance"]
            if was < now:
                lagrange = float(spec.lagrange_init)
        with torch.no_grad():
            metric.lagrange.copy_(torch.tensor(
                min(lagrange, float(spec.lagrange_max))))
        metric.train_steps = int(blob.get("train_steps", 0))
        metric.fitted = bool(blob.get("fitted", False))
        metric.retuned = retuned
        return metric

    def report(self) -> dict:
        return {
            "spec": self.spec.to_dict(),
            "train_steps": self.train_steps,
            "fitted": self.fitted,
            "scenes": [list(s) for s in self.scenes.order],
            "parameters": int(sum(p.numel() for p in self.net.parameters())),
        }


def euclidean_baseline(from_positions, to_positions) -> np.ndarray:
    """The thing the learned metric has to beat, in the same shape.

    This IS the portal potential's distance function. If the learned
    metric does not beat this on held-out transit times, it has bought
    nothing and the honest report says so.
    """

    from_positions = np.atleast_2d(np.asarray(from_positions,
                                              dtype=np.float64))
    to_positions = np.atleast_2d(np.asarray(to_positions, dtype=np.float64))
    if to_positions.shape[0] == 1 and from_positions.shape[0] > 1:
        to_positions = np.repeat(to_positions, from_positions.shape[0], 0)
    return np.linalg.norm(from_positions - to_positions, axis=1)


__all__ = [
    "Normalizer",
    "ReachMetric",
    "ReachNet",
    "ReachSpec",
    "STEP_COST",
    "SceneTable",
    "TransitionStore",
    "euclidean_baseline",
    "interval_quasimetric",
]
