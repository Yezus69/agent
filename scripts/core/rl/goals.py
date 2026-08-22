"""GOALS: the data type that replaces every hand-written reward mechanism.

Read this before touching anything below it.

THE FAILURE THIS EXISTS TO END. Three dense progress mechanisms were
built in this repo, each aimed at the obstacle in front of the agent at
the time: visual prominence for the lawn (refuted at range), a
displacement ratchet for locomotion (satisfied by falling in the moat),
and scene-transition portals for doorways (works, and carries exactly
zero information about anything inside a scene). They kept coming
because THE POLICY HAD NO GOAL INPUT: nothing about the agent's inputs
distinguished "get to the door" from "climb the mountain", so every new
objective needed new reward code. The acceptance test for this module is
one sentence: A NEW OBJECTIVE MUST COST DATA, NOT CODE.

WHAT A GOAL IS (L-79 form, 2026-08-22). Pixels, plus the VIEW STATE
those pixels reduce to, plus where it came from. The pixel half is the
only half the policy ever sees. The state half used to be telemetry
position — a number the next game will not hand us — and is now the
pooled view vector (rl.view) plus a DECK of views of the same place:
  * the VIEW is what the shaping metric (rl.reach) measures distances
    over, in expected DECISIONS;
  * the DECK is what arrival is judged against. L-2: two views of one
    place under different cameras are far apart in every raw visual
    metric, so single-view goal arrival is pose-poisoned (L-24's
    measured null, 0/40); a deck of views of one place is the recorded
    fix, and decks accumulate as the place is revisited.
Telemetry position may still RIDE on a goal as record metadata (L-41:
the record may read anything); nothing in this module measures with it.

HINDSIGHT IS WHAT MAKES THE DATA. The measured law is that
goal-conditioned behaviour never emerges without goal-dependent data,
five separate times. Hindsight MANUFACTURES that data: every window of
every trajectory is relabelled with a state the agent actually reached
inside it. Nothing is thrown away and no goal ever needs its own reward
function.

THE RING BOUNDARY, EXACTLY. The learner samples sequences and gets back
per-step rewards for a goal chosen in hindsight, through the injected
`HindsightRelabeler`. The learner never sees a view vector's meaning
and never learns what the numbers are.

COLD START. On a fresh game there is no history and no metric. The
relabeller works from the first window the agent stores; the potential
is FLAT until rl.reach is trained (an unmeasurable pair returns NaN and
pays nothing — the potential goes flat rather than lying), and the
metric trains online from the same replay within minutes. Events, the
step cost and imagination novelty carry exploration until then.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rl.adapter import GameState
from rl.view import VIEW_DIM, as_deck, deck_distance, deck_extend, view_vec

# Provenance strings. A goal must say where it came from, so a run can
# always report which of its goals it was given and which it invented.
GOAL_SOURCES = ("hindsight", "reasoner", "novelty", "portal", "ring",
                "frontier", "frontier-novelty", "frontier-reasoner",
                "replay", "claim")


#: Provenances the FIFO must not spend first: everything that was GIVEN
#: rather than minted from the agent's own play.
_SCARCE_GOAL_SOURCES = frozenset(
    {"reasoner", "frontier-reasoner", "replay"})

#: Views one goal's deck may hold. Small on purpose: a deck is poses of
#: ONE place, not an album.
DECK_MAX = 8

#: A new deck view must differ from every held view by this much, in
#: view units, or it is the same pose again.
DECK_MIN_GAP = 0.25

#: A deck member admitted at ARRIVAL time must also sit within this of
#: the goal's ORIGINAL lead view. Without the anchor, each arrival can
#: sit goal_tau from the previous member and the arrival region CREEPS
#: away from the pictured place, chain-link by chain-link (review,
#: 2026-08-22). Arrival-grown members are all within one goal_tau hop
#: of the existing deck anyway, so the anchor costs no genuine pose.
DECK_ANCHOR_GAP = 2.0


@dataclass(frozen=True, slots=True)
class Goal:
    """One goal: an image, the view state it reduces to, its provenance.

    `pixels` is the ONLY field the policy is ever given. `view` and
    `deck` are computed from pixels when not supplied, so every Goal —
    including ones minted by older tools that only know pixels — is
    view-bearing by construction. `position` is record metadata and is
    never measured with.
    """

    pixels: np.ndarray
    scene: tuple[int, ...]
    source: str
    view: np.ndarray | None = None
    deck: np.ndarray | None = None
    position: tuple[float, ...] = ()
    label: str = ""
    tick: int = 0

    def __post_init__(self) -> None:
        pixels = self.pixels
        if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8:
            raise TypeError("a goal's pixels must be a uint8 array")
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError(f"goal pixels must be [H, W, 3], got {pixels.shape}")
        if not self.source:
            raise ValueError("a goal must record its provenance")
        view = self.view
        if view is None:
            view = view_vec(pixels)
        view = np.asarray(view, dtype=np.float32).reshape(-1)
        if view.shape != (VIEW_DIM,):
            raise ValueError(f"a goal's view must be ({VIEW_DIM},)")
        object.__setattr__(self, "view", view)
        deck = self.deck
        deck = as_deck(deck) if deck is not None else view[None, :].copy()
        object.__setattr__(self, "deck", deck[:DECK_MAX])

    def meta(self) -> dict:
        return {"position": [float(v) for v in self.position],
                "scene": [int(v) for v in self.scene],
                "source": self.source, "label": self.label,
                "tick": int(self.tick)}


class GoalBank:
    """Goal images addressable by a STABLE REFERENCE, view states beside.

    The pixel array is kept CONTIGUOUS and separate so the learner can be
    handed it whole, as images and nothing else. Views and decks live in
    parallel arrays that never cross the learner boundary.

    L-59, PAID FOR AND NOW STRUCTURAL (2026-08-21). This bank used to
    hand out POSITIONAL indices and evict by shifting the list, so every
    reference above the dropped slot silently started naming a different
    picture the moment the bank saturated (run4 saturated 43% of the way
    through an hour, and every stored goal_ref in replay, in the
    hindsight mirror and in the mission's bindings had been aliasing
    since). References are monotone REF ids that never change meaning:
    eviction reuses one slot in place and RETIRES that slot's ref, so a
    stale reference resolves to None instead of to a lie.
    """

    __slots__ = ("obs_size", "capacity", "pixels", "goals", "refs",
                 "_slot_of", "_next_ref")

    def __init__(self, obs_size: int, capacity: int = 512) -> None:
        self.obs_size = int(obs_size)
        self.capacity = int(capacity)
        self.pixels = np.zeros(
            (self.capacity, self.obs_size, self.obs_size, 3), dtype=np.uint8)
        self.goals: list[Goal] = []
        self.refs: list[int] = []            # slot -> ref (parallel)
        self._slot_of: dict[int, int] = {}   # ref -> slot
        self._next_ref = 0

    def __len__(self) -> int:
        return len(self.goals)

    def add(self, goal: Goal) -> int:
        """File a goal; -> its REF (stable for as long as it is banked)."""

        if goal.pixels.shape[0] != self.obs_size:
            raise ValueError(
                f"goal image is {goal.pixels.shape[0]}px, bank is "
                f"{self.obs_size}px")
        if len(self.goals) < self.capacity:
            slot = len(self.goals)
            self.goals.append(goal)
            self.refs.append(-1)
        else:
            # Evict the oldest goal the agent MINTED FOR ITSELF. A goal
            # somebody proposed, or one replayed out of a corpus, is
            # scarce: the minter emits hundreds per hour and will
            # otherwise evict every seeded goal in the bank within about
            # an hour of a long run -- measured 2026-08-12, 215 minted in
            # 31 minutes against a 512 bank holding 96 replayed goals
            # that were the run's only objectives ahead of experience.
            slot, oldest = -1, None
            for i, banked in enumerate(self.goals):
                if banked.source in _SCARCE_GOAL_SOURCES:
                    continue
                if oldest is None or int(banked.tick) < oldest:
                    slot, oldest = i, int(banked.tick)
            if slot < 0:                     # every slot is scarce
                slot = 0
            self._slot_of.pop(self.refs[slot], None)
            self.goals[slot] = goal
        ref = self._next_ref
        self._next_ref += 1
        self.refs[slot] = ref
        self._slot_of[ref] = slot
        self.pixels[slot] = goal.pixels
        return ref

    def slot_of(self, ref: int) -> int:
        """-> the pixel row `ref` lives in, or -1 once it is retired."""

        return int(self._slot_of.get(int(ref), -1))

    def get(self, ref: int) -> Goal | None:
        slot = self.slot_of(ref)
        return self.goals[slot] if slot >= 0 else None

    def extend_deck(self, ref: int, view) -> bool:
        """Grow a banked goal's deck with a confirmed view of its place.

        Called by the reward side on ARRIVAL (the only moment the stack
        has pixel-grade evidence that this view shows that place). The
        Goal is frozen; the deck grows by replacement of the whole
        object, ref unchanged. A view farther than DECK_ANCHOR_GAP from
        the goal's LEAD view is refused: without the anchor, arrival
        evidence can creep away from the pictured place one goal_tau
        hop at a time.
        """

        slot = self.slot_of(ref)
        if slot < 0:
            return False
        goal = self.goals[slot]
        view = np.asarray(view, dtype=np.float32)
        if float(np.linalg.norm(view - goal.view)) > DECK_ANCHOR_GAP:
            return False
        deck = deck_extend(goal.deck, view, DECK_MIN_GAP, DECK_MAX)
        if deck.shape == goal.deck.shape and np.array_equal(deck, goal.deck):
            return False
        self.goals[slot] = Goal(
            pixels=goal.pixels, scene=goal.scene, source=goal.source,
            view=goal.view, deck=deck, position=goal.position,
            label=goal.label, tick=goal.tick)
        return True

    def image(self, ref: int) -> np.ndarray:
        """The goal's picture, or a black frame once its ref is retired.

        Black is the contract's "no goal" image, so a stale reference
        degrades to no-goal instead of to somebody else's place.
        """

        slot = self.slot_of(ref)
        if slot < 0:
            return np.zeros((self.obs_size, self.obs_size, 3),
                            dtype=np.uint8)
        return self.pixels[slot]

    def refs_by_slot(self):
        """(ref, goal) for every banked goal, in slot order."""

        return list(zip(self.refs, self.goals))

    def adopt(self, other: "GoalBank") -> None:
        """Take another bank's contents WHOLE, refs included.

        A loader builds a detached bank; the live stack has one already
        wired into the director, the minter and the relabeler. Copying
        only goals+pixels would leave the refs behind, and every stored
        goal_ref in replay would then name a picture at random.
        """

        count = len(other.goals)
        if count > self.capacity:
            raise ValueError(f"bank of {count} into capacity {self.capacity}")
        self.goals = list(other.goals)
        self.refs = list(other.refs)
        self.pixels[:count] = other.pixels[:count]
        self._slot_of = {int(ref): slot
                         for slot, ref in enumerate(self.refs)}
        self._next_ref = max([self._next_ref]
                             + [int(r) + 1 for r in self.refs])

    def by_source(self, source: str) -> list[int]:
        return [ref for ref, g in zip(self.refs, self.goals)
                if g.source == source]

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        count = len(self.goals)
        decks = np.zeros((count, DECK_MAX, VIEW_DIM), dtype=np.float32)
        deck_lens = np.zeros(count, dtype=np.int64)
        views = np.zeros((count, VIEW_DIM), dtype=np.float32)
        for i, goal in enumerate(self.goals):
            views[i] = goal.view
            deck_lens[i] = goal.deck.shape[0]
            decks[i, :goal.deck.shape[0]] = goal.deck
        np.savez_compressed(directory / "goals.npz",
                            pixels=self.pixels[:count],
                            views=views, decks=decks, deck_lens=deck_lens)
        (directory / "goals.jsonl").write_text(
            "".join(json.dumps({**g.meta(), "ref": int(ref)},
                               sort_keys=True) + "\n"
                    for ref, g in zip(self.refs, self.goals)),
            encoding="ascii")
        return directory

    @classmethod
    def load(cls, directory: Path, capacity: int = 512) -> "GoalBank | None":
        directory = Path(directory)
        blob = directory / "goals.npz"
        index = directory / "goals.jsonl"
        if not (blob.exists() and index.exists()):
            return None
        stored = np.load(blob)
        pixels = stored["pixels"]
        if pixels.shape[0] == 0:
            return None
        # Banks written before the view rebuild hold pixels only; the
        # Goal constructor recomputes views from them (a view is a FIXED
        # function of pixels, so this is exact, not approximate).
        views = stored["views"] if "views" in stored else None
        decks = stored["decks"] if "decks" in stored else None
        deck_lens = stored["deck_lens"] if "deck_lens" in stored else None
        bank = cls(int(pixels.shape[1]), max(capacity, int(pixels.shape[0])))
        for i, (row, line) in enumerate(zip(pixels, index.read_text(
                encoding="ascii").splitlines())):
            meta = json.loads(line)
            slot = len(bank.goals)
            deck = None
            if decks is not None and deck_lens is not None:
                deck = np.asarray(decks[i][:int(deck_lens[i])],
                                  dtype=np.float32)
            bank.add(Goal(pixels=np.asarray(row, dtype=np.uint8),
                          scene=tuple(int(v) for v in meta["scene"]),
                          source=str(meta["source"]),
                          view=(np.asarray(views[i], dtype=np.float32)
                                if views is not None else None),
                          deck=deck,
                          position=tuple(float(v)
                                         for v in meta.get("position", [])),
                          label=str(meta.get("label", "")),
                          tick=int(meta.get("tick", 0))))
            # REFS ARE AGENT STATE: a resumed run's stored goal_refs (in
            # replay, in the hindsight mirror, in the mission bindings)
            # must keep naming the same picture across the checkpoint.
            ref = meta.get("ref")
            if ref is not None:
                bank._slot_of.pop(bank.refs[slot], None)
                bank.refs[slot] = int(ref)
                bank._slot_of[int(ref)] = slot
                bank._next_ref = max(bank._next_ref, int(ref) + 1)
        return bank


# --------------------------------------------------------------------------
# the potential
# --------------------------------------------------------------------------
class GoalPotential:
    """Phi(s | g) = -d(s, g) / scale, d in EXPECTED DECISIONS (rl.reach).

    With a trained reachability metric d respects traversability: the
    moat is temporally far from the door it sits under, and two views of
    one place under different cameras are temporally near (L-2, learned
    away instead of engineered away). WITHOUT a trained metric the
    potential is FLAT — an unmeasurable pair returns NaN and pays
    nothing. The old fallback measured Euclidean distance in telemetry
    coordinates, which no next game will supply (L-79); a flat potential
    is the honest cold start, and the metric trains from the first
    windows the agent stores.

    Potential-based by construction, and the shaping discount is 1 (see
    rl.reward.RewardSpec.shaping_gamma): the sum telescopes, a loop is
    worth zero, standing still is worth zero, only net approach pays.
    """

    __slots__ = ("metric", "reach_scale")

    def __init__(self, metric=None, reach_scale: float = 60.0,
                 fallback_scale: float | None = None) -> None:
        # `fallback_scale` is accepted and ignored for one transition:
        # the Euclidean fallback it scaled is gone (L-79).
        del fallback_scale
        self.metric = metric
        self.reach_scale = float(reach_scale)

    @property
    def learned(self) -> bool:
        return self.metric is not None and getattr(self.metric, "ready", False)

    def raw_distance(self, views, scenes, goal_view, goal_scene) -> np.ndarray:
        """Distance from many view states to ONE goal, in decisions.

        NaN wherever the pair is unmeasurable: no trained metric, or
        different scenes (two scenes are not two views of one frame).
        """

        views = np.atleast_2d(np.asarray(views, dtype=np.float32))
        if not self.learned:
            return np.full(views.shape[0], np.nan, dtype=np.float64)
        metric = self.metric
        return metric.distance(
            views, np.array([metric.scenes.lookup(s) for s in scenes],
                            dtype=np.int64),
            [np.asarray(goal_view, dtype=np.float32)],
            [metric.scenes.lookup(goal_scene)])

    def value(self, state: GameState, goal: Goal) -> float:
        """Phi for one state. NaN-safe: an unmeasurable pair returns 0."""

        if goal is None or not state.valid or state.view is None:
            return 0.0
        raw = self.raw_distance([state.view], [state.scene],
                                goal.view, goal.scene)[0]
        if not np.isfinite(raw):
            return 0.0
        return -float(raw) / self.reach_scale

    def reached(self, state: GameState, goal: Goal, tau: float) -> bool:
        """Is the goal achieved? Judged against the goal's DECK, at a
        FIXED tolerance, never in the learned metric: a metric with a
        bug could declare arrival anywhere, and the success bit is what
        every posterior in the Director is built on. L-24's null and its
        recorded fix: one view is pose-poisoned; a deck is a place.
        """

        if not state.valid or goal is None or state.view is None:
            return False
        if tuple(state.scene) != tuple(goal.scene):
            return False
        return deck_distance(state.view, goal.deck) <= float(tau)


# --------------------------------------------------------------------------
# hindsight
# --------------------------------------------------------------------------

#: Rows either side of a hindsight pick whose views join its deck: the
#: agent WAS at the goal place for those decisions, so their views are
#: poses of it (temporal adjacency is the coordinate-free deck source).
HINDSIGHT_DECK_SPAN = 8


class HindsightRelabeler:
    """Ring-2 mirror of the learner's replay, and the relabelling callback.

    The learner stores pixels, actions and flags in its own ring. This
    holds ONE parallel array -- the VIEW state at each stored step --
    with exactly the same (env, slot) addressing, and answers the only
    question the learner asks: given the sequence you just sampled, what
    is the goal and what were the rewards?

    Nothing here is game-specific, and nothing here reads telemetry: the
    view state is a fixed function of the stored pixels (rl.view), and
    scenes are the adapter's opaque ids.
    """

    __slots__ = ("n_envs", "capacity", "channels", "view", "scene",
                 "valid", "goal_ref", "base", "terminated", "potential",
                 "spec", "bank", "fraction", "rng", "relabels", "calls",
                 "skipped", "_scene_ids", "_scene_next")

    def __init__(self, n_envs: int, capacity: int, channels: int = VIEW_DIM,
                 potential: GoalPotential | None = None,
                 bank: GoalBank | None = None,
                 goal_bonus: float = 10.0, goal_tau: float = 0.9,
                 progress_weight: float = 1.0, step_cost: float = 0.002,
                 clip: float = 20.0, fraction: float = 0.8,
                 min_separation_tau: float = 1.8,
                 seed: int = 0) -> None:
        self.n_envs = int(n_envs)
        self.capacity = int(capacity)
        self.channels = int(channels)
        shape = (self.n_envs, self.capacity)
        self.view = np.zeros(shape + (self.channels,), dtype=np.float32)
        self.scene = np.zeros(shape, dtype=np.int64)
        self.valid = np.zeros(shape, dtype=bool)
        self.goal_ref = np.full(shape, -1, dtype=np.int64)
        # WHAT THE ENVIRONMENT PAID THAT HAS NOTHING TO DO WITH THE GOAL:
        # the progress counter (the STAR), the death penalty, the scene
        # bonus, novelty, the step cost. Relabelling swaps the GOAL terms
        # and must leave these alone (measured 2026-08-12: without this a
        # star was worth zero to the reward head and dying cost nothing).
        self.base = np.zeros(shape, dtype=np.float32)
        self.terminated = np.zeros(shape, dtype=bool)
        self.potential = potential
        self.bank = bank
        self.spec = {"goal_bonus": float(goal_bonus),
                     "goal_tau": float(goal_tau),
                     "progress_weight": float(progress_weight),
                     "step_cost": float(step_cost),
                     "clip": float(clip),
                     # L-58 MIRRORED INTO HINDSIGHT (L-70): the director
                     # refuses a goal under the agent's feet; the
                     # relabeler must refuse a pick that is still the
                     # place the window started at. In view units now:
                     # a pick must sit clear of the start deck by the
                     # larger of the separation tau and twice arrival.
                     "min_separation": max(float(min_separation_tau),
                                           2.0 * float(goal_tau))}
        self.fraction = float(fraction)
        self.rng = np.random.default_rng(seed)
        self.relabels = 0
        self.calls = 0
        self.skipped = 0
        # Opaque scene tuples <-> dense ids, so the mirror can be a plain
        # integer array. Growing, never typed.
        self._scene_ids: dict[tuple, int] = {}
        self._scene_next: list[tuple] = []

    # -- writing ---------------------------------------------------------
    def scene_id(self, scene) -> int:
        key = tuple(int(v) for v in scene)
        known = self._scene_ids.get(key)
        if known is None:
            known = len(self._scene_next)
            self._scene_ids[key] = known
            self._scene_next.append(key)
        return known

    def scene_tuple(self, scene_id: int) -> tuple:
        scene_id = int(scene_id)
        if 0 <= scene_id < len(self._scene_next):
            return self._scene_next[scene_id]
        return ()

    def record(self, env_index: int, slot: int, state: GameState,
               goal_ref: int = -1, base_reward: float = 0.0,
               terminated: bool = False) -> None:
        """Mirror one stored step. Called with the learner's own slot.

        `base_reward` is this decision's reward MINUS its goal terms, and
        `terminated` is whether the environment ended the episode here for
        a reason that has nothing to do with a goal. Both are what
        relabelling must preserve.
        """

        env_index, slot = int(env_index), int(slot)
        live = bool(state.valid) and state.view is not None
        if live:
            self.view[env_index, slot] = np.asarray(
                state.view, dtype=np.float32)[:self.channels]
            self.scene[env_index, slot] = self.scene_id(state.scene)
        self.valid[env_index, slot] = live
        self.goal_ref[env_index, slot] = int(goal_ref)
        self.base[env_index, slot] = float(base_reward)
        self.terminated[env_index, slot] = bool(terminated)

    # -- reading ----------------------------------------------------------
    def _reward_series(self, views, scene_ids, goal_view, goal_deck,
                       goal_scene, is_first, valid=None, base=None,
                       terminated=None) -> tuple:
        """Per-step reward and terminal for one window against one goal.

        Starts from what the environment ALREADY PAID minus its goal
        terms, and adds this goal's. Anything that is not about a goal
        passes through untouched, because relabelling changes what the
        agent was TRYING to do and not what happened to it (L-61).
        Rows the mirror never saw (`valid` False — crash gaps) are
        unmeasurable: they pay no shaping and can never be an arrival.
        """

        length = views.shape[0]
        if valid is None:
            valid = np.ones(length, dtype=bool)
        scenes = [self.scene_tuple(int(s)) for s in scene_ids]
        raw = (self.potential.raw_distance(views, scenes, goal_view,
                                           goal_scene)
               if self.potential is not None
               else np.full(length, np.nan))
        scale = (self.potential.reach_scale
                 if self.potential is not None else 1.0)
        phi = np.where(np.isfinite(raw) & valid, -raw / scale, np.nan)
        reward = (np.array(base, dtype=np.float32).copy() if base is not None
                  else np.full(length, -self.spec["step_cost"],
                               dtype=np.float32))
        terminal = (np.array(terminated, dtype=bool).copy()
                    if terminated is not None
                    else np.zeros(length, dtype=bool))
        # Shaping telescopes: F_t = Phi_t - Phi_{t-1}. An episode boundary
        # inside the window is NOT a transition, so it pays nothing.
        for t in range(1, length):
            if is_first[t]:
                continue
            before, after = phi[t - 1], phi[t]
            if np.isfinite(before) and np.isfinite(after):
                reward[t] += self.spec["progress_weight"] * float(
                    after - before)
        # Arrival: judged against the goal's DECK at fixed tolerance,
        # once, at the first VALID step that matches (L-24's deck rule;
        # the learned metric never judges arrival).
        deck = as_deck(goal_deck)
        gaps = np.min(np.linalg.norm(
            views[:, None, :] - deck[None, :, :], axis=2), axis=1)
        same_scene = np.array([tuple(s) == tuple(goal_scene) for s in scenes])
        near = np.flatnonzero(same_scene & valid
                              & (gaps <= self.spec["goal_tau"]))
        if near.size:
            first = int(near[0])
            reward[first] += self.spec["goal_bonus"]
            # L-61, THE MOST EXPENSIVE DEFECT THIS PROGRAM HAS MEASURED
            # (2026-08-21): hindsight relabels what the agent was TRYING
            # to do; it may not invent what HAPPENED to it. Arrival is a
            # REWARD; only the environment ends an episode.
        clip = self.spec["clip"]
        return np.clip(reward, -clip, clip), terminal

    def relabel(self, envs: np.ndarray, rows: np.ndarray,
                is_first: np.ndarray) -> dict:
        """The learner's one question, answered.

        `envs` is [B], `rows` is [B, T] of slot indices into the learner's
        ring, `is_first` is [B, T]. Returns, for each sequence:

          goal_row   index inside the window whose frame IS the goal, or
                     -1 when the stored goal is kept (or none is honest)
          goal_bank  bank REF when goal_row is -1, else -1
          reward     [B, T] recomputed for whichever goal was chosen
          terminal   [B, T] the ENVIRONMENT'S OWN terminals, untouched
                     (L-61)
          relabelled [B] bool

        The learner gathers the goal PIXELS itself: for goal_row >= 0 it
        is that step's own stored observation, which is why hindsight
        costs no extra memory at all.
        """

        self.calls += 1
        batch, length = rows.shape
        goal_row = np.full(batch, -1, dtype=np.int64)
        goal_bank = np.full(batch, -1, dtype=np.int64)
        reward = np.zeros((batch, length), dtype=np.float32)
        terminal = np.zeros((batch, length), dtype=bool)
        relabelled = np.zeros(batch, dtype=bool)

        for b in range(batch):
            env = int(envs[b])
            slots = rows[b]
            views = self.view[env, slots]
            scene_ids = self.scene[env, slots]
            valid = self.valid[env, slots]
            if not valid.any():
                continue
            # HINDSIGHT: a state this window actually reached. Drawn from
            # the back half so most of the window is genuinely "before"
            # the goal and the shaping term has something to shape.
            use_hindsight = self.rng.random() < self.fraction
            stored = int(self.goal_ref[env, slots[0]])
            banked = self.bank.get(stored) if self.bank is not None else None
            if not use_hindsight and banked is not None:
                goal_bank[b] = stored
                goal_view = banked.view
                goal_deck = banked.deck
                goal_scene = banked.scene
            else:
                pick = self._draw_hindsight(views, scene_ids, valid, length)
                if pick < 0:
                    # Every state this window reached is under the
                    # agent's own feet: no goal beats a free one
                    # (L-25 / L-58 / L-70). The window still trains --
                    # on the no-goal distribution, which is exactly
                    # what a fresh boot with an empty bank looks like.
                    self.skipped += 1
                    if banked is not None:
                        goal_bank[b] = stored
                        goal_view = banked.view
                        goal_deck = banked.deck
                        goal_scene = banked.scene
                    else:
                        reward[b] = np.clip(
                            self.base[env, slots], -self.spec["clip"],
                            self.spec["clip"])
                        terminal[b] = self.terminated[env, slots]
                        continue
                else:
                    goal_row[b] = pick
                    relabelled[b] = True
                    self.relabels += 1
                    goal_view = views[pick]
                    goal_scene = self.scene_tuple(int(scene_ids[pick]))
                    goal_deck = self._neighborhood_deck(
                        views, scene_ids, valid, pick,
                        seam=np.cumsum(np.asarray(is_first[b], dtype=np.int64)),
                        start_deck=self._start_deck(views, scene_ids, valid))
            reward[b], terminal[b] = self._reward_series(
                views, scene_ids, goal_view, goal_deck, goal_scene,
                is_first[b], valid=valid, base=self.base[env, slots],
                terminated=self.terminated[env, slots])
        return {"goal_row": goal_row, "goal_bank": goal_bank,
                "reward": reward, "terminal": terminal,
                "relabelled": relabelled}

    def _neighborhood_deck(self, views, scene_ids, valid, pick: int,
                           seam, start_deck) -> np.ndarray:
        """The pick's deck: temporally adjacent same-scene, SAME-LEG
        views, each as clear of the window's start as the pick itself.

        The agent WAS at the goal place for the decisions around the
        pick, so their views are poses of it — temporal adjacency is the
        coordinate-free deck source (L-24's fix without a radius). Two
        guards, both paid for by the 2026-08-22 adversarial review with
        reproductions:
          * `seam` (cumsum of is_first): a neighbor on the other side of
            an episode boundary is a different LEG — often the restore
            anchor — and admitting it paid the +10 arrival bonus for
            standing at the spawn (the L-58 farm rebuilt inside
            hindsight).
          * `start_deck`: every member must honor the same
            min_separation the pick honored, or the arrival scan is
            judged against views the L-70 guard never checked.
        """

        length = views.shape[0]
        lo = max(0, pick - HINDSIGHT_DECK_SPAN)
        hi = min(length, pick + HINDSIGHT_DECK_SPAN + 1)
        deck = views[pick][None, :].copy()
        for t in range(lo, hi):
            if t == pick or not valid[t]:
                continue
            if scene_ids[t] != scene_ids[pick]:
                continue
            if seam[t] != seam[pick]:
                continue
            if start_deck is not None and float(np.min(np.linalg.norm(
                    start_deck - views[t][None, :], axis=1))) \
                    < self.spec["min_separation"]:
                continue
            deck = deck_extend(deck, views[t], DECK_MIN_GAP, cap=4)
        return deck

    @staticmethod
    def _start_deck(views, scene_ids, valid) -> np.ndarray | None:
        """The window's first few valid same-scene views — the ONE
        definition of "where the window started" that the pick guard
        (_draw_hindsight) and the deck guard (_neighborhood_deck) both
        measure separation against."""

        live = np.flatnonzero(valid)
        if live.size == 0:
            return None
        start = int(live[0])
        origin_scene = int(scene_ids[start])
        rows = [int(r) for r in live[:3]
                if int(scene_ids[r]) == origin_scene]
        return views[rows] if rows else views[start][None, :]

    def _draw_hindsight(self, views, scene_ids, valid, length: int) -> int:
        """A hindsight goal clear of the window's start, or -1 (L-70).

        Candidates are states this window actually reached, in the
        window's OWN starting scene, from the back half so most of the
        window is genuinely "before" the goal, and at least
        `min_separation` of VIEW distance clear of where the window
        started (a pick still matching the start deck is the L-58
        arrival farm in miniature). With nothing that far, the FARTHEST
        candidate is taken provided it is outside the arrival tolerance;
        otherwise there is no honest goal in this window at all.
        """

        live = np.flatnonzero(valid)
        if live.size == 0:
            return -1
        start = int(live[0])
        origin_scene = int(scene_ids[start])
        # The start DECK: the window's first few valid views. One start
        # view is a pose, not a place (L-2); three cover the launch.
        start_deck = self._start_deck(views, scene_ids, valid)
        half = max(1, length // 2)
        same = valid & (scene_ids == origin_scene)
        pool = np.flatnonzero(same)
        pool = pool[pool >= half]
        if pool.size == 0:
            pool = np.flatnonzero(same)
            pool = pool[pool > start]
        if pool.size == 0:
            return -1
        gaps = np.min(np.linalg.norm(
            views[pool][:, None, :] - start_deck[None, :, :], axis=2),
            axis=1)
        far = pool[gaps >= self.spec["min_separation"]]
        if far.size:
            return int(far[self.rng.integers(0, far.size)])
        best = int(np.argmax(gaps))
        if float(gaps[best]) <= self.spec["goal_tau"]:
            return -1
        return int(pool[best])

    def report(self) -> dict:
        return {"calls": self.calls, "relabels": self.relabels,
                "skipped": self.skipped,
                "fraction": self.fraction,
                "learned_metric": bool(self.potential is not None
                                       and self.potential.learned),
                "bank": len(self.bank) if self.bank is not None else 0,
                "scenes": len(self._scene_next)}


__all__ = [
    "DECK_MAX",
    "GOAL_SOURCES",
    "Goal",
    "GoalBank",
    "GoalPotential",
    "HindsightRelabeler",
]
