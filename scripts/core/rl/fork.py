"""THE FORK: small controlled experiments, so the reasoner can judge them.

Read this before touching anything below it.

WHY THIS EXISTS AT ALL. In two copies of a game whose stick-left and
stick-right controller codes are swapped, a reasoner's pixels, prompt,
hidden states and embeddings are identical and the correct controller
action is different. So NO static quantity computed from the current
frame -- no embedding, no heatmap, no goal image, no dense per-frame
score -- can determine a raw controller action, and this repo's record
is a list of four separate attempts to get one out of a frame anyway.
Action grounding requires ACTION-CONDITIONED INTERACTION DATA. That part
is information-theoretically irreducible.

What is NOT irreducible is the SCALE of the experimentation. The failure
mode this stack has paid for five times is blind episode-scale
exploration: a signal is defined, the agent finds the cheapest behaviour
that moves it, and five hours later the numbers say the agent lives in
the moat. This module replaces that with experiments a human would
recognise as experiments -- identical start state, K different action
chunks, K continuations, all other things equal -- whose CONSEQUENCES a
frozen reasoner can compare (`rl.judge`).

  h_t  --SAVEB-->  fork state
                     |-- u_0 (sampled from the policy)      --> clip v_0
                     |-- u_1 (sampled from the policy)      --> clip v_1
                     |-- u_2 (structured perturbation)      --> clip v_2
                     |-- u_3 (structured perturbation)      --> clip v_3

THE THREE PROPERTIES THAT MAKE THE PAIRS USABLE, and each of them is why
a wall this repo already hit does not apply here:

  SIBLINGS SHARE h. Every branch is restored from ONE savestate, so the
  pre-branch history, the position and the CAMERA STATE are common to
  all of them. findings.md's pose-domination law -- two frames from one
  spot, camera swung round, scored 0.26 and 0.00 -- is a statement about
  comparing frames from different states. A difference between siblings
  cannot contain it.
  SIBLINGS SHARE EVERYTHING BUT THE ACTIONS. So a preference between
  them is attributable to the actions and to nothing else, which is the
  only thing policy optimisation can consume.
  THE MASKED HEADS STAY MASKED. A perturbation chunk is passed through
  the adapter's `policy_action_mask` exactly as `rl.vecenv` does in its
  PLAY branch. Without this, a random branch presses the menu button --
  measured 2026-08-12: a random action stream leaves a course through
  the pause menu in 52-398 decisions -- and the reasoner spends two
  minutes of thinking comparing a pause screen to a pause screen.

GAME-AGNOSTIC. This module knows: a pool of native instances, an
adapter's reset script and state projection, an action spec with
independent categorical heads. It contains no game name, no route, no
waypoint and no objective.

  .venv/Scripts/python.exe scripts/core/rl/fork.py harvest \\
      --out runs/v3/forks/<name> --minutes 20 \\
      --ring runs/v3/replay/deep/ring \\
      --policy runs/v3/long-novelty/checkpoints/latest.pt
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl import REPO  # noqa: E402
from rl.actions import (  # noqa: E402
    N64_ACTION_SPEC, factored_to_indices, indices_to_factored)
from rl.adapter import GameAdapter, GameState, load_adapter  # noqa: E402
from rl.config import Config, parse_set_args  # noqa: E402
from rl.ring2 import PolicyObservation, Ring2Sample  # noqa: E402
from rl.vecenv import downscale  # noqa: E402
from sm64rl.env.env_pool import (  # noqa: E402
    MAX_ENVIRONMENTS, ControllerState)
from sm64rl.env.eval_process_factory import (  # noqa: E402
    EvalSavestateEnvironmentPool, EvalSavestateSm64ProcessFactory)
from sm64rl.env.process_factory import BootLineageLedger  # noqa: E402
from sm64rl.env.telemetry import parse_telem_v1  # noqa: E402

NEUTRAL = ControllerState(0, 0, 0)

#: Judge frames keep the native 4:3 aspect at half resolution. The
#: reasoner upscales anything whose short side is under 224 anyway, and a
#: square crop would throw away a third of the screen the game draws.
JUDGE_SIZE = (160, 120)          # (width, height)


def log(message: str) -> None:
    print(f"[fork {time.strftime('%H:%M:%S')}] {message}", flush=True)


def resize(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    return np.asarray(image.resize(size, Image.BILINEAR), dtype=np.uint8)


# ---------------------------------------------------------------- settings


@dataclass(frozen=True)
class ForkSettings:
    """The experiment's shape. Every field is swept, none is a guess.

    `horizon` is in DECISIONS, and a decision is 100 ms of game time, so
    10 / 20 / 40 are 1 / 2 / 4 seconds. The sweep is deliberately at the
    SEMANTIC scale: this program's own record says a reasoner cannot rank
    frames, and a 100 ms twitch produces two frames a human could not
    rank either. What it can do is say which of two SITUATIONS is better,
    and a situation takes seconds to become one.
    """

    horizon: int = 20              # decisions per branch
    branches: int = 4              # K
    policy_branches: int = 2       # of which, sampled from mu
    prefix_min: int = 30           # decisions of history before a fork
    prefix_max: int = 90
    context_frames: int = 3        # frames of shared pre-branch context
    clip_frames: int = 4           # frames of each continuation
    obs_size: int = 96
    #: A branch is refused if the fork state is not in the world (a death
    #: animation or a load screen is not a decision worth an experiment)
    #: or if the agent is ALREADY DYING there. Measured on the first live
    #: smoke: 8 dead branches in 1056, and all 8 were in the two forks
    #: where ALL FOUR branches died -- i.e. the death had already happened
    #: before the fork and no chunk caused it. Those forks cost four
    #: savestate restores and produce nothing comparable, and worse, a
    #: sibling set with no contrast is exactly what wastes a two-minute
    #: judge call.
    require_alive: bool = True
    require_in_world: bool = True

    def validate(self) -> None:
        if self.branches < 2:
            raise ValueError("a fork needs at least two branches to compare")
        if not 0 <= self.policy_branches <= self.branches:
            raise ValueError("policy_branches must be within branches")
        if self.clip_frames < 1 or self.clip_frames > self.horizon:
            raise ValueError("clip_frames must be in [1, horizon]")
        if self.context_frames < 1:
            raise ValueError("a fork needs at least one context frame")
        if self.prefix_min < 1 or self.prefix_max < self.prefix_min:
            raise ValueError("prefix range must be positive and ordered")


# ------------------------------------------------------------ chunk supply


class ChunkSampler:
    """Where the K candidate action chunks come from.

    TWO SOURCES, ON PURPOSE. Chunks sampled from the policy keep the
    experiment ON THE SUPPORT the agent actually visits, which is what
    makes the distilled prior conservative later (`rl.advantage`: the
    steering prior is mu * exp(A/tau), and a prior with no mu factor is
    an invitation to optimise a reward model into its own blind spot).
    Structured perturbations supply the CONTRAST -- without them every
    branch is a draw from one nearly-deterministic actor and the
    reasoner is asked to compare four copies of the same thing.

    Every perturbation is TEMPORALLY COHERENT: one action held for a
    segment, never a fresh draw per decision. A per-decision random walk
    on a factored controller produces a body that vibrates in place,
    which is not a continuation of anything.
    """

    def __init__(self, action_spec, rng: np.random.Generator,
                 mask: dict | None = None) -> None:
        self.spec = action_spec
        self.rng = rng
        self.mask = dict(mask or {})
        self._mask_indices = {
            self.spec.head_names.index(name): int(value)
            for name, value in self.mask.items()
            if name in self.spec.head_names}

    def apply_mask(self, chunk: np.ndarray) -> np.ndarray:
        """Pin the heads a POLICY may not vary, in the chunk itself.

        The measured reason (findings.md, 2026-08-12): the cheapest scene
        change in this game is not in the game -- it is the pause menu,
        available from any position, and a random stream reaches it in
        52-398 decisions. A perturbation branch that presses it is not an
        alternative way of playing, and two minutes of a reasoner's
        thinking spent comparing menu screens is two minutes gone.
        """

        if not self._mask_indices:
            return chunk
        chunk = np.array(chunk, dtype=np.int64, copy=True)
        for head, value in self._mask_indices.items():
            chunk[:, head] = value
        return chunk

    def held(self, horizon: int, segments: int = 1) -> np.ndarray:
        """`segments` uniformly sampled actions, each held for a stretch."""

        chunk = np.zeros((horizon, self.spec.n_heads), dtype=np.int64)
        cuts = sorted(self.rng.choice(np.arange(1, horizon), size=segments - 1,
                                      replace=False).tolist()) \
            if segments > 1 and horizon > segments else []
        bounds = [0, *cuts, horizon]
        for start, stop in zip(bounds[:-1], bounds[1:]):
            chunk[start:stop] = self.spec.uniform(self.rng)
        return self.apply_mask(chunk)

    def graft(self, base: np.ndarray, horizon: int) -> np.ndarray:
        """A policy chunk with one contiguous stretch overwritten.

        The nearest counterfactual there is: same intent, one decision
        window done differently. This is the pair a policy-gradient step
        is most able to use, because the two chunks agree everywhere else.
        """

        chunk = np.array(base, dtype=np.int64, copy=True)
        span = max(2, horizon // 3)
        start = int(self.rng.integers(0, max(1, horizon - span + 1)))
        chunk[start:start + span] = self.spec.uniform(self.rng)
        return self.apply_mask(chunk)

    def perturbations(self, base: np.ndarray, horizon: int,
                      count: int, offset: int = 0) \
            -> list[tuple[str, np.ndarray]]:
        """`count` perturbations, ROTATING THROUGH THE KINDS.

        `offset` exists because the fork loop asks for one perturbation
        at a time, once per branch. Without it every branch got kind
        index 0 and a whole harvest came back as grafts -- measured on
        the first live smoke, 528 grafts and 0 holds in 264 forks. A
        graft is a near-copy of the policy's own chunk, so a sibling set
        made only of grafts has almost no behavioural contrast, and a
        reasoner asked to compare two near-copies is being paid two
        minutes to say "tie".
        """

        out: list[tuple[str, np.ndarray]] = []
        for index in range(int(offset), int(offset) + int(count)):
            kind = ("hold", "graft", "segments")[index % 3]
            if kind == "graft" and base is not None:
                out.append((kind, self.graft(base, horizon)))
            elif kind == "segments":
                out.append((kind, self.held(horizon, segments=2)))
            else:
                out.append(("hold", self.held(horizon, segments=1)))
        return out


# -------------------------------------------------------------- the policy


class BabblePolicy:
    """Temporally coherent uniform actions. The no-checkpoint arm.

    Not a baseline for scoring -- it is how a fork corpus is harvested on
    a game where no policy exists yet, which is the cold-start case the
    whole design has to keep working in.
    """

    def __init__(self, action_spec, rng: np.random.Generator,
                 hold_ticks: int = 6) -> None:
        self.spec = action_spec
        self.rng = rng
        self.hold = int(hold_ticks)
        self._held: dict[int, np.ndarray] = {}
        self._left: dict[int, int] = {}

    def act(self, observations, valid, is_first) -> np.ndarray:
        out = np.zeros((len(observations), self.spec.n_heads), dtype=np.int64)
        for index in range(len(observations)):
            if self._left.get(index, 0) <= 0 or bool(is_first[index]):
                self._held[index] = self.spec.uniform(self.rng)
                self._left[index] = self.hold
            out[index] = self._held[index]
            self._left[index] -= 1
        return out

    # The fork loop snapshots and restores the actor's memory around a
    # branch; a memoryless policy has nothing to keep, and saying so
    # explicitly keeps the loop free of isinstance checks.
    def snapshot(self, index: int):
        return None

    def restore(self, index: int, snap) -> None:
        return None

    def reset_latent(self, index: int) -> None:
        self._left[index] = 0


class AgentPolicy:
    """A DreamerV3 checkpoint, with its recurrent state made forkable.

    The actor is recurrent, so restoring the EMULATOR to the fork state
    without restoring the ACTOR's memory would give branch 2 a different
    policy from branch 1 -- the experiment would vary two things. The
    latent is a public tensor on the agent; snapshotting one row of it is
    the whole of what this class adds.
    """

    def __init__(self, agent) -> None:
        self.agent = agent

    def act(self, observations, valid, is_first) -> np.ndarray:
        return self.agent.act(observations, valid, is_first)

    def snapshot(self, index: int) -> dict:
        state = {key: value[index].clone()
                 for key, value in self.agent.state.items()}
        state["__prev_action"] = self.agent.prev_action[index].clone()
        return state

    def restore(self, index: int, snap: dict) -> None:
        if snap is None:
            return
        for key, value in snap.items():
            if key == "__prev_action":
                self.agent.prev_action[index] = value
            else:
                self.agent.state[key][index] = value

    def reset_latent(self, index: int) -> None:
        self.agent.reset_latent(index)


# ------------------------------------------------------------- the records


@dataclass
class BranchRecord:
    """One branch of one fork: what was pressed and what became of it."""

    key: str
    source: str                   # policy | graft | hold | segments
    chunk: list                   # [H, n_heads] action indices
    end_position: list
    end_scene: list
    end_counters: list
    alive: bool
    in_world: bool
    displacement: float           # |end - fork| in the adapter's state space
    path_length: float            # summed per-decision motion
    counter_delta: int
    scene_changed: bool
    frames_missing: int


@dataclass
class ForkRecord:
    """One controlled experiment, joinable to its pixels by `index`."""

    fork_id: str
    index: int
    instance: int
    round: int
    horizon: int
    prefix: int
    ring_id: str
    fork_position: list
    fork_scene: list
    fork_counters: list
    branches: list = field(default_factory=list)

    def meta(self) -> dict:
        row = asdict(self)
        return row


# --------------------------------------------------------------- the fleet


class _Tap:
    """Sealed-telemetry sink. `parse` is injected only by golden tests."""

    def __init__(self, parse=None) -> None:
        self._pending: dict[int, object] = {}
        self._parse = parse or parse_telem_v1

    def __call__(self, instance_id: int, boot_lineage_id: object,
                 payload: bytes) -> None:
        self._pending[instance_id] = self._parse(payload)

    def drain(self) -> dict[int, object]:
        pending, self._pending = self._pending, {}
        return pending


class ForkHarvester:
    """Drives a native fleet through rounds of the fork protocol.

    Deliberately NOT built on `rl.vecenv`: that module owns an episode
    phase machine whose whole job is to end episodes and load the next
    start state, and a fork is the opposite -- one state, replayed K
    times, with no episode boundary anywhere in it. Modelled on
    `rl.replay.ReplayFleet`, which is the proven pattern here for driving
    the pool directly.
    """

    def __init__(self, config: Config, adapter: GameAdapter, root: Path,
                 settings: ForkSettings, policy, n_envs: int,
                 ring=None, seed: int = 0, pool_factory=None,
                 telemetry_parser=None) -> None:
        settings.validate()
        self.config = config
        self.adapter = adapter
        self.root = Path(root)
        self.settings = settings
        self.policy = policy
        self.n = int(min(n_envs, MAX_ENVIRONMENTS))
        self.ring = ring
        self.rng = np.random.default_rng(seed)
        self.spec = N64_ACTION_SPEC
        self.sampler = ChunkSampler(
            self.spec, self.rng,
            mask=(dict(getattr(adapter, "policy_action_mask", {}) or {})
                  if bool(getattr(config, "mask_policy_actions", True))
                  else {}))
        self.scripts = [adapter.new_reset_script(config) for _ in range(self.n)]
        for index, script in enumerate(self.scripts):
            script.seed = seed * 131 + index
            script.reset()
        self._tap = _Tap(telemetry_parser)
        # Swapped out only by golden tests, exactly as `rl.vecenv` does:
        # the fork protocol is the part of this module that can be wrong
        # in ways no live run would make obvious, so it has to be
        # testable without an emulator.
        self.pool_factory = pool_factory or self._native_pool
        self._pool: EvalSavestateEnvironmentPool | None = None
        self.anchors: list[bytes | None] = [None] * self.n
        self.states: list[GameState] = [GameState.invalid()] * self.n
        self.natives: list[np.ndarray | None] = [None] * self.n
        self.rounds = 0
        self.refused = {"not_in_world": 0, "already_dying": 0, "no_frame": 0,
                        "capture": 0, "restore": 0, "restarted": 0}
        self.decisions = 0

    # -- lifecycle ----------------------------------------------------
    def _native_pool(self):
        factory = EvalSavestateSm64ProcessFactory(
            REPO, connect_timeout_seconds=float(self.config.connect_timeout_s))
        ledger = BootLineageLedger(self.root / "boot-lineages.jsonl")
        return EvalSavestateEnvironmentPool.for_size(
            self.root / "instances", size=self.n, process_factory=factory,
            lineage_factory=ledger.mint,
            receive_timeout_seconds=float(self.config.transport_watchdog_s),
            sealed_telemetry_callback=self._tap)

    def start(self) -> "ForkHarvester":
        self.root.mkdir(parents=True, exist_ok=True)
        pool = self.pool_factory()
        pool.start()
        self._pool = pool
        return self

    def close(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()

    def __enter__(self) -> "ForkHarvester":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def pool(self):
        if self._pool is None:
            raise RuntimeError("fork harvester is not started")
        return self._pool

    # -- primitives ---------------------------------------------------
    def _step(self, actions) -> None:
        """One lockstep decision across the fleet; refresh cached state."""

        controls = [ControllerState.from_factored_action(a.as_dict())
                    for a in actions]
        results = self.pool.step(controls)
        telemetry = self._tap.drain()
        self.decisions += 1
        for index, result in enumerate(results):
            if result.restarted:
                self.refused["restarted"] += 1
            parsed = telemetry.get(result.instance_id)
            if result.loss_mask != 1.0 or parsed is None or result.pixels is None:
                self.states[index] = GameState.invalid()
                self.natives[index] = None
                continue
            self.states[index] = self.adapter.read(
                Ring2Sample.from_telem_v1(parsed))
            self.natives[index] = np.asarray(result.pixels, dtype=np.uint8)

    def _observations(self, is_first) -> tuple:
        """PolicyObservation per instance, plus a validity mask.

        A goal is deliberately NOT attached. A fork asks what an action
        chunk does, and conditioning the sampler on an objective would
        make the branches answer a question the judge is not being asked.
        """

        obs, valid = [], np.zeros(self.n, dtype=bool)
        for index in range(self.n):
            native = self.natives[index]
            if native is None:
                obs.append(None)
                continue
            obs.append(PolicyObservation(
                downscale(native, int(self.settings.obs_size))))
            valid[index] = True
        return tuple(obs), valid

    def _policy_actions(self, is_first: np.ndarray) -> tuple:
        """The policy's own chunk, through the SAME mask a run applies.

        `rl.vecenv` pins the adapter's declared heads in its PLAY branch,
        so a policy in practice never presses them. A harvester that did
        not would be sampling from a DIFFERENT policy than the one being
        steered, and the measured consequence is not subtle: the first
        live smoke put 42 of 264 forks in the wrong scene entirely,
        because the prefix pressed the menu button and left the course.
        Masking here also keeps the recorded chunk equal to the chunk
        played, which everything downstream assumes.
        """

        obs, valid = self._observations(is_first)
        indices = self.sampler.apply_mask(self.policy.act(obs, valid, is_first))
        return indices, [indices_to_factored(indices[i]) for i in range(self.n)]

    def anchor_all(self, max_steps: int = 20_000) -> None:
        """Power-on to standing-in-world on every instance (plumbing)."""

        for step in range(max_steps):
            actions = [self.scripts[i].act(self.states[i])
                       for i in range(self.n)]
            self._step(actions)
            if all(s.done or s.failed for s in self.scripts):
                break
        else:
            raise RuntimeError(
                f"reset script did not finish within {max_steps} decisions")
        failed = [i for i, s in enumerate(self.scripts) if s.failed]
        if failed:
            raise RuntimeError(f"reset script failed on instances {failed}")
        for index in range(self.n):
            self.anchors[index] = self.pool.capture_slot(index)
        log(f"{self.n} instances anchored after {self.decisions} decisions")

    # -- the protocol -------------------------------------------------
    def _restore_start(self, index: int) -> str:
        """Put one instance on a start state, and say which one."""

        payload, ring_id = None, "anchor"
        if self.ring is not None and len(self.ring):
            entry = self.ring.entries[int(self.rng.integers(0, len(self.ring)))]
            payload, ring_id = entry.payload, f"ring:{entry.source}"
        if payload is None:
            payload, ring_id = self.anchors[index], "anchor"
        if payload is None:
            return "none"
        self.pool.restore_slot(index, payload)
        return ring_id

    def _play(self, ticks: int, capture_at: set | None,
              chunks: np.ndarray | None = None,
              is_first_first: bool = False,
              origin: list | None = None) -> dict:
        """Play `ticks` decisions and return frames plus the bookkeeping.

        ONE method for both branch kinds, so the two are measured
        identically. `chunks` None means the policy drives (closed loop)
        and the REALISED sequence is returned as the chunk; a chunk array
        means open loop.

        Open loop is what makes a branch a proposable object: `A_phi(h,u)`
        has to be a function of u, and at steering time u is scored BEFORE
        it is played. A closed-loop branch is a policy, not a chunk, and
        could not be proposed. The policy branches are recorded as the
        open-loop sequences they realised, which -- the emulator being
        bit-deterministic (findings.md: 504,002 decisions, 0 divergences)
        -- is exactly what replaying them would reproduce.
        """

        frames: dict[int, list] = {i: [] for i in range(self.n)}
        realised: dict[int, list] = {i: [] for i in range(self.n)}
        missing = np.zeros(self.n, dtype=np.int64)
        path = np.zeros(self.n, dtype=np.float64)
        deaths = np.zeros(self.n, dtype=bool)
        scene_changed = np.zeros(self.n, dtype=bool)
        previous = list(origin) if origin is not None else \
            [self.states[i] for i in range(self.n)]
        start_scene = [tuple(s.scene) if s.valid else () for s in previous]
        for tick in range(ticks):
            if chunks is None:
                is_first = np.full(self.n, is_first_first and tick == 0,
                                   dtype=bool)
                indices, actions = self._policy_actions(is_first)
            else:
                indices = chunks[:, tick]
                actions = [indices_to_factored(indices[i])
                           for i in range(self.n)]
            self._step(actions)
            for index in range(self.n):
                realised[index].append(np.asarray(indices[index],
                                                  dtype=np.int64))
                state = self.states[index]
                if not state.valid:
                    missing[index] += 1
                    continue
                if previous[index].valid:
                    path[index] += float(np.linalg.norm(
                        np.asarray(state.position, dtype=np.float64)
                        - np.asarray(previous[index].position,
                                     dtype=np.float64)))
                if start_scene[index] and tuple(state.scene) \
                        != start_scene[index]:
                    scene_changed[index] = True
                if not state.alive:
                    deaths[index] = True
                previous[index] = state
            if capture_at is not None and tick in capture_at:
                for index in range(self.n):
                    frames[index].append(self.natives[index])
        return {"frames": frames, "missing": missing, "path": path,
                "died": deaths, "scene_changed": scene_changed,
                "chunks": np.stack([np.stack(realised[i])
                                    for i in range(self.n)])}

    def round(self, round_index: int) -> list[tuple[ForkRecord, dict]]:
        """One fork round across the whole fleet. -> (record, pixels) pairs."""

        settings = self.settings
        horizon = int(settings.horizon)
        # Frames spread over the chunk, always including its last decision:
        # the judge is being asked about the SITUATION the branch ended in.
        capture_at = {int(round((k + 1) * (horizon - 1) / settings.clip_frames))
                      for k in range(settings.clip_frames)}
        capture_at.add(horizon - 1)

        ring_ids = []
        for index in range(self.n):
            try:
                ring_ids.append(self._restore_start(index))
            except Exception as error:                      # noqa: BLE001
                self.refused["restore"] += 1
                log(f"restore failed on slot {index}: {error}")
                ring_ids.append("none")
            self.policy.reset_latent(index)

        prefix = int(self.rng.integers(settings.prefix_min,
                                       settings.prefix_max + 1))
        context_at = {prefix - 1 - k * 2 for k in range(settings.context_frames)}
        context_at = {t for t in context_at if t >= 0}
        rolled = self._play(prefix, context_at, chunks=None, is_first_first=True)

        payloads: list[bytes | None] = []
        for index in range(self.n):
            state = self.states[index]
            if not state.valid or (settings.require_in_world
                                   and not state.in_world):
                self.refused["not_in_world" if state.valid else "no_frame"] += 1
                payloads.append(None)
                continue
            if settings.require_alive and not state.alive:
                self.refused["already_dying"] += 1
                payloads.append(None)
                continue
            try:
                payloads.append(self.pool.capture_slot(index))
            except Exception as error:                      # noqa: BLE001
                self.refused["capture"] += 1
                log(f"capture failed on slot {index}: {error}")
                payloads.append(None)
        latents = [self.policy.snapshot(i) for i in range(self.n)]

        branches: list[dict] = []
        base_chunks: dict[int, np.ndarray] = {}
        fork_states: list[GameState] | None = None
        neutral = [indices_to_factored(np.zeros(self.spec.n_heads,
                                                dtype=np.int64))] * self.n
        for branch in range(settings.branches):
            for index in range(self.n):
                if payloads[index] is None:
                    continue
                self.pool.restore_slot(index, payloads[index])
                self.policy.restore(index, latents[index])
            # ONE NEUTRAL DECISION AFTER EVERY RESTORE, and it is not
            # bookkeeping. A restore does not itself produce a frame or a
            # telemetry sample, so without it the first decision of a
            # branch would be chosen from -- and its displacement measured
            # against -- the LAST frame of the previous branch. `rl.vecenv`
            # already does exactly this at its LOAD -> STARTING edge, for
            # the same reason. Because it is the same neutral decision
            # from the same savestate every time, it lands every branch on
            # an IDENTICAL state, so the siblings stay matched and the
            # reference below is exact for all of them.
            self._step(neutral)
            if fork_states is None:
                fork_states = [self.states[i] for i in range(self.n)]

            if branch < settings.policy_branches:
                out = self._play(horizon, capture_at, chunks=None,
                                 origin=fork_states)
                chunk_array = out["chunks"]
                sources = ["policy"] * self.n
                for index in range(self.n):
                    base_chunks.setdefault(index, chunk_array[index])
            else:
                rows, sources = [], []
                for index in range(self.n):
                    kind, chunk = self.sampler.perturbations(
                        base_chunks.get(index), horizon, 1,
                        offset=branch - settings.policy_branches)[0]
                    rows.append(chunk)
                    sources.append(kind)
                chunk_array = np.stack(rows)
                out = self._play(horizon, capture_at, chunks=chunk_array,
                                 origin=fork_states)
            ends = [self.states[i] for i in range(self.n)]
            branches.append({"chunks": chunk_array, "sources": sources,
                             "out": out, "ends": ends})

        records: list[tuple[ForkRecord, dict]] = []
        for index in range(self.n):
            if payloads[index] is None:
                continue
            context = [f for f in rolled["frames"][index] if f is not None]
            if len(context) < 1:
                self.refused["no_frame"] += 1
                continue
            fork_state = fork_states[index]
            if not fork_state.valid:
                self.refused["no_frame"] += 1
                continue
            record = ForkRecord(
                fork_id=f"r{round_index:05d}i{index}",
                index=-1, instance=index, round=round_index, horizon=horizon,
                prefix=prefix, ring_id=ring_ids[index],
                fork_position=[float(v) for v in fork_state.position],
                fork_scene=[int(v) for v in fork_state.scene],
                fork_counters=[int(v) for v in fork_state.counters])
            clips = []
            usable = True
            for branch, payload in enumerate(branches):
                end = payload["ends"][index]
                frames = [f for f in payload["out"]["frames"][index]
                          if f is not None]
                if len(frames) < 1 or not end.valid:
                    usable = False
                    break
                displacement = float(np.linalg.norm(
                    np.asarray(end.position, dtype=np.float64)
                    - np.asarray(fork_state.position, dtype=np.float64))) \
                    if end.valid else 0.0
                record.branches.append(BranchRecord(
                    key=f"{record.fork_id}b{branch}",
                    source=payload["sources"][index],
                    chunk=payload["chunks"][index].astype(int).tolist(),
                    end_position=[float(v) for v in end.position],
                    end_scene=[int(v) for v in end.scene],
                    end_counters=[int(v) for v in end.counters],
                    # `died` is the whole branch, not just its last frame:
                    # a branch that fell, died and respawned is alive at
                    # the end and is not the same thing as one that never
                    # died. The strongest calibration family in the whole
                    # design rests on this bit being right.
                    alive=bool(end.alive
                               and not payload["out"]["died"][index]),
                    in_world=bool(end.in_world),
                    displacement=displacement,
                    path_length=float(payload["out"]["path"][index]),
                    counter_delta=int(
                        (end.counters[0] if end.counters else 0)
                        - (fork_state.counters[0] if fork_state.counters else 0)),
                    scene_changed=bool(tuple(end.scene)
                                       != tuple(fork_state.scene)),
                    frames_missing=int(payload["out"]["missing"][index])))
                clips.append(frames)
            if not usable:
                self.refused["no_frame"] += 1
                continue
            records.append((record, {"context": context, "clips": clips}))
        self.rounds += 1
        return records


# --------------------------------------------------------------- the store


class ForkStore:
    """Fork records on disk: pixels in shards, everything else in jsonl.

    Two files rather than one because they are read by different things
    at different rates. The labeller streams pixels for the pairs it is
    working on; the calibration miner and every report read only the
    telemetry rows, and must never have to page a gigabyte of frames to
    count a displacement.
    """

    def __init__(self, root: Path, settings: ForkSettings,
                 shard_size: int = 128) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.shard_size = int(shard_size)
        self.records: list[ForkRecord] = []
        self._pending: list[dict] = []
        self._shards = 0
        self._handle = open(self.root / "records.jsonl", "a", encoding="ascii")

    def add(self, record: ForkRecord, pixels: dict) -> int:
        index = len(self.records)
        record.index = index
        self.records.append(record)
        self._pending.append(pixels)
        self._handle.write(json.dumps(record.meta(), sort_keys=True) + "\n")
        self._handle.flush()
        if len(self._pending) >= self.shard_size:
            self.flush()
        return index

    def flush(self) -> None:
        if not self._pending:
            return
        settings = self.settings
        base = len(self.records) - len(self._pending)
        arrays: dict[str, np.ndarray] = {}
        for offset, pixels in enumerate(self._pending):
            key = f"{base + offset:06d}"
            arrays[f"ctx_obs_{key}"] = np.stack([
                downscale(f, int(settings.obs_size))
                for f in pixels["context"]])
            arrays[f"ctx_judge_{key}"] = np.stack([
                resize(f, JUDGE_SIZE) for f in pixels["context"]])
            for branch, frames in enumerate(pixels["clips"]):
                arrays[f"clip_{key}_{branch}"] = np.stack([
                    resize(f, JUDGE_SIZE) for f in frames])
        path = self.root / f"shard-{self._shards:04d}.npz"
        np.savez_compressed(path, **arrays)
        self._shards += 1
        self._pending = []

    def close(self, extra: dict | None = None) -> dict:
        self.flush()
        self._handle.close()
        index = {
            "module": "fork-store",
            "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "settings": asdict(self.settings),
            "judge_size": list(JUDGE_SIZE),
            "records": len(self.records),
            "shards": self._shards,
            "shard_size": self.shard_size,
            **(extra or {}),
        }
        (self.root / "index.json").write_text(json.dumps(index, indent=1),
                                              encoding="ascii")
        return index

    # -- reading ------------------------------------------------------
    @staticmethod
    def read_records(root: Path) -> list[dict]:
        path = Path(root) / "records.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in
                path.read_text(encoding="ascii").splitlines() if line.strip()]

    @staticmethod
    def read_index(root: Path) -> dict:
        path = Path(root) / "index.json"
        return json.loads(path.read_text(encoding="ascii")) \
            if path.exists() else {}


class ForkReader:
    """Random access to one fork's pixels, with the shard cache kept small."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.index = ForkStore.read_index(self.root)
        self.records = ForkStore.read_records(self.root)
        self.shard_size = int(self.index.get("shard_size", 128))
        self._cache: dict[int, dict] = {}
        self._order: list[int] = []
        self._cache_limit = 2

    def __len__(self) -> int:
        return len(self.records)

    def _shard(self, number: int) -> dict:
        if number in self._cache:
            return self._cache[number]
        path = self.root / f"shard-{number:04d}.npz"
        data = dict(np.load(path))
        self._cache[number] = data
        self._order.append(number)
        while len(self._order) > self._cache_limit:
            self._cache.pop(self._order.pop(0), None)
        return data

    def pixels(self, index: int) -> dict:
        shard = self._shard(int(index) // self.shard_size)
        key = f"{int(index):06d}"
        clips = []
        branch = 0
        while f"clip_{key}_{branch}" in shard:
            clips.append(shard[f"clip_{key}_{branch}"])
            branch += 1
        return {"context_obs": shard[f"ctx_obs_{key}"],
                "context_judge": shard[f"ctx_judge_{key}"],
                "clips": clips}


# ------------------------------------------------------------------ runner


def harvest(config: Config, out: Path, minutes: float, settings: ForkSettings,
            policy_path: Path | None, ring_path: Path | None,
            n_envs: int, seed: int, shard_size: int = 128) -> dict:
    adapter = load_adapter(config.game)
    rng = np.random.default_rng(seed)

    ring = None
    if ring_path is not None:
        from rl.rings import SavestateRing

        ring = SavestateRing.load(Path(ring_path), 4096)
        if ring is None or not len(ring):
            raise FileNotFoundError(f"no savestate ring at {ring_path}")
        # DISCLOSURE, the same discipline the portal seed and the goal
        # bank carry: a start state the agent did not reach for itself is
        # DATA (ring 2/3) and no capability claim may credit one.
        log(f"start states: {len(ring)} from {ring_path} "
            f"-- DATA, not competence; scenes={ring.scenes()}")

    if policy_path is not None:
        from rl.learner.dreamer import DreamerAgent

        agent = DreamerAgent(config, N64_ACTION_SPEC, seed=seed)
        agent.load(Path(policy_path), weights_only_ok=True)
        policy = AgentPolicy(agent)
        log(f"policy: {policy_path} at train_steps={agent.train_steps}")
    else:
        policy = BabblePolicy(N64_ACTION_SPEC, rng)
        log("policy: babble (temporally coherent uniform actions)")

    store = ForkStore(out, settings, shard_size=shard_size)
    harvester = ForkHarvester(config, adapter, out / "env", settings, policy,
                              n_envs, ring=ring, seed=seed)
    started = time.time()
    deadline = started + minutes * 60.0
    stop_file = Path(config.stop_file)
    stop_reason = "budget"
    round_index = 0
    try:
        with harvester:
            harvester.anchor_all()
            while time.time() < deadline:
                if stop_file.exists():
                    stop_reason = "stop_file"
                    log("STOP file present; shutting down")
                    break
                for record, pixels in harvester.round(round_index):
                    store.add(record, pixels)
                round_index += 1
                if round_index % 10 == 0:
                    elapsed = time.time() - started
                    log(f"round {round_index}: {len(store.records)} forks, "
                        f"{harvester.decisions} decisions, "
                        f"{len(store.records)/max(elapsed,1e-6)*60:.1f} "
                        f"forks/min, refused={harvester.refused}")
    except KeyboardInterrupt:
        stop_reason = "interrupt"
    except Exception as error:                              # noqa: BLE001
        stop_reason = f"error:{type(error).__name__}"
        log(f"HALTED: {type(error).__name__}: {error}")
        import traceback
        traceback.print_exc()
    elapsed = time.time() - started
    index = store.close({
        "stop_reason": stop_reason,
        "minutes": round(elapsed / 60.0, 2),
        "rounds": round_index,
        "decisions": harvester.decisions,
        "refused": harvester.refused,
        "n_envs": harvester.n,
        "policy": str(policy_path) if policy_path else "babble",
        "ring": str(ring_path) if ring_path else None,
        "seed": seed,
        "forks_per_minute": round(len(store.records) / max(elapsed / 60.0, 1e-6),
                                  1),
        "disclosure": (
            "Start states restored from a savestate ring are DATA (ring "
            "2/3), never competence, and no capability claim may credit "
            "one. A fork corpus records what action chunks DID; it "
            "contains no judgement and no reward."),
    })
    log(f"harvested {len(store.records)} forks in {elapsed/60:.1f} min "
        f"({index['forks_per_minute']}/min) -> {out}")
    return index


def main(argv: list[str]) -> int:
    if not argv or argv[0] != "harvest":
        print(__doc__)
        return 2
    overrides = parse_set_args(argv)
    config = Config.from_overrides(overrides)

    def arg(name: str, default):
        if name in argv:
            return type(default)(argv[argv.index(name) + 1])
        return default

    out = Path(arg("--out", str(REPO / "runs" / "v3" / "forks" / "dev")))
    minutes = arg("--minutes", 15.0)
    settings = ForkSettings(
        horizon=arg("--horizon", 20),
        branches=arg("--branches", 4),
        policy_branches=arg("--policy-branches", 2),
        prefix_min=arg("--prefix-min", 30),
        prefix_max=arg("--prefix-max", 90),
        context_frames=arg("--context-frames", 3),
        clip_frames=arg("--clip-frames", 4),
        obs_size=int(config.obs_size))
    policy = arg("--policy", "")
    ring = arg("--ring", "")
    index = harvest(config, out, minutes, settings,
                    Path(policy) if policy else None,
                    Path(ring) if ring else None,
                    int(arg("--envs", int(config.n_envs))),
                    int(config.seed), shard_size=arg("--shard", 128))
    print(json.dumps(index, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


__all__ = [
    "AgentPolicy",
    "BabblePolicy",
    "BranchRecord",
    "ChunkSampler",
    "ForkHarvester",
    "ForkReader",
    "ForkRecord",
    "ForkSettings",
    "ForkStore",
    "JUDGE_SIZE",
    "harvest",
]
