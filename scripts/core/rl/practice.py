"""One command: a real practice session (architecture v3 §5 ring 3).

env -> reward -> learner updates -> checkpoints -> metrics, unattended.

  .venv/Scripts/python.exe scripts/core/rl/practice.py --minutes 30
  .venv/Scripts/python.exe scripts/core/rl/practice.py --minutes 30 \
      --run m1 --resume runs/v3/m1/checkpoints/latest.pt
  .venv/Scripts/python.exe scripts/core/rl/practice.py --set n_envs=4 ...

Every decision the agent makes here comes from pixels. Telemetry is
read on exactly three named channels -- reward, ring minting, and the
metrics log -- and never reaches the policy (rl.ring2).

Out, under runs/v3/<run>/:
  config.json      the exact Config this session ran
  metrics.jsonl    one row per log interval and per episode
  ledger.jsonl     the Director's durable outcome journal
  checkpoints/     step-<n>.pt and latest.pt
  rings/           savestates minted from the agent's own play
  summary.json     the session's headline numbers
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl.actions import (  # noqa: E402
    N64_ACTION_SPEC, factored_to_indices, indices_to_factored)
from rl.adapter import load_adapter  # noqa: E402
from rl.bridge import (  # noqa: E402
    AsyncNominator, Ladder, NominatorSettings, Rung, load_nominator)
from rl.config import Config, parse_set_args  # noqa: E402
from rl.director import EXPLORE_TASK, Director  # noqa: E402
from rl.experience import ExperienceDeck, ExperienceLog  # noqa: E402
from rl.field import ProminencePotential  # noqa: E402
from rl.goals import GoalBank, GoalPotential, HindsightRelabeler  # noqa: E402
from rl.goalsetter import (  # noqa: E402
    AsyncGoalSetter, GoalSetterSettings, frontier_scene, load_goal_setter)
from rl.learner.dreamer import DreamerAgent  # noqa: E402
from rl.portals import PortalMemory, continuous_tail  # noqa: E402
from rl.reach import ReachMetric, ReachSpec, TransitionStore  # noqa: E402
from rl.reward import NoveltyCounts, SceneCounts, distance  # noqa: E402
from rl.rings import GoalMinter, RingEntry, RingMinter  # noqa: E402
from rl.vecenv import VecEnv, downscale  # noqa: E402


def log(message: str) -> None:
    print(f"[practice {time.strftime('%H:%M:%S')}] {message}", flush=True)


class MetricsWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(path, "a", encoding="ascii")

    def write(self, row: dict) -> None:
        self.handle.write(json.dumps(row, sort_keys=True) + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


class PracticeSession:
    def __init__(self, config: Config, minutes: float,
                 resume: Path | None = None) -> None:
        self.config = config
        self.minutes = float(minutes)
        self.run_dir = config.run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        config.write(self.run_dir / "config.json")

        self.adapter = load_adapter(config.game)
        self.novelty = NoveltyCounts(float(config.reward_novelty_cell))
        self.scene_counts = SceneCounts()
        self.minter = RingMinter(
            float(config.reward_novelty_cell),
            int(config.ring_mint_every_ticks),
            bool(config.ring_mint_novel_only),
            approach_every_ticks=(
                int(config.ring_mint_approach_every_ticks) or None))
        # PORTAL MEMORY (rl.portals): where the scene channel has ever
        # been seen to change. Three sources, merged in this order --
        # this run's own record, a seed file if one was given, and then
        # everything the agent observes live. Seeded records are kept in
        # the same file with their provenance, so a run can always say
        # which of its portals it found for itself.
        self.portals = PortalMemory(float(config.portal_merge_radius))
        self.portals_own = self.portals.merge_file(
            self.run_dir / "portals.json")
        self.portals_seeded = 0
        if config.portals_path:
            self.portals_seeded = self.portals.merge_file(
                Path(config.portals_path))
            if not self.portals_seeded:
                raise FileNotFoundError(
                    f"no portal memory at {config.portals_path}")
        self.portal_observations = 0
        self.prev_states: dict[int, object] = {}
        # The ladder and its nominator. Everything above this line is
        # identical across the A/B; `config.nominator` is the variable.
        self.ladder = Ladder.load(self.run_dir / "ladder.json",
                                  self.scene_counts)
        self.experience = ExperienceLog(
            self.run_dir / "experience", run=config.run_name,
            every_ticks=int(config.frame_log_every_ticks),
            cap=int(config.frame_log_cap))
        self.nominator = AsyncNominator(
            load_nominator(
                config.nominator, log=log,
                settings=NominatorSettings(
                    plan_rounds=int(config.bridge_plan_rounds),
                    candidates=int(config.bridge_candidates),
                    coarse_votes=int(config.bridge_coarse_votes),
                    fine_votes=int(config.bridge_fine_votes),
                    admit_p=float(config.bridge_admit_p))),
            log=log)
        self.director = Director(config, self.run_dir / "ledger.jsonl",
                                 seed=config.seed, ladder=self.ladder)
        self.potential = None
        if config.potential_path and float(config.reward_field_weight) != 0.0:
            self.potential = ProminencePotential.load(
                Path(config.potential_path))
            if self.potential is None:
                raise FileNotFoundError(
                    f"no distilled potential at {config.potential_path}")
            log(f"potential '{self.potential.statement}' "
                f"weight={config.reward_field_weight} "
                f"skill={self.potential.stats.get('skill')} "
                f"pearson={self.potential.stats.get('test_pearson')}")
        # v0: reach tasks share the explore ring. Per-task rings become
        # meaningful at M2, when tasks are star-specific; sharing keeps
        # ~6.6 MB savestates from multiplying for no benefit yet.
        self.shared_ring = self.director.explore().ring
        # A ring on disk is practice that compounds -- and it is how two
        # arms of a comparison are given IDENTICAL start states.
        self.shared_ring.protect_given = bool(config.ring_protect_given)
        restored = self.shared_ring.load(
            self.run_dir / "rings" / EXPLORE_TASK, int(config.ring_capacity),
            protect_given=bool(config.ring_protect_given))
        self.ring_seeded = 0
        if restored is not None:
            self.director.explore().ring = restored
            self.shared_ring = restored
            # DISCLOSURE, the same discipline the portal seed and the goal
            # bank carry: start states this run did not reach for itself
            # are DATA (ring 2/3), and no capability claim may credit one.
            self.ring_seeded = len(restored)
            log(f"ring restored from disk: {len(restored)} entries "
                f"-- DATA, not competence")
        seeded = self._sync_portal_rungs()
        if len(self.portals):
            log(f"portal memory: {len(self.portals)} records "
                f"({self.portals_own} from this run, "
                f"{self.portals_seeded} seeded), {len(seeded)} rungs set")
            for portal in sorted(self.portals.portals, key=lambda p: p.label):
                log(f"  {portal.label} at "
                    f"{[round(v, 1) for v in portal.position]} "
                    f"n={portal.observations} <- {portal.source}")
        self.metrics = MetricsWriter(self.run_dir / "metrics.jsonl")

        # ---- THE GOAL SIDE ------------------------------------------
        # The general mechanism the portal potential above is a special
        # case of. A goal is a PICTURE plus the state it was taken at; the
        # policy is conditioned on the picture and the reward measures
        # against the state. Everything here works from tick 0 with an
        # empty bank, an untrained metric and no corpus -- that is the
        # cold-start contract and tests/test_rl_goals.py enforces it.
        channels = len(self.adapter.channel_names)
        self.reach = None
        self.reach_store = None
        if config.reach_path:
            self.reach = ReachMetric.load(Path(config.reach_path))
            log(f"reachability metric loaded from {config.reach_path}: "
                f"{self.reach.train_steps} steps, ready={self.reach.ready}")
        elif bool(config.reach_online):
            self.reach = ReachMetric(ReachSpec(
                channels=channels, horizon=float(config.reach_horizon),
                seed=int(config.seed)))
        if self.reach is not None and bool(config.reach_online):
            self.reach_store = TransitionStore(
                channels=channels, capacity=int(config.reach_capacity))
        self.reach_prev: dict[int, object] = {}
        self.reach_metrics: dict = {}

        self.goal_bank = (
            GoalBank.load(Path(config.goals_path),
                          int(config.goal_bank_capacity))
            if config.goals_path else None) \
            or GoalBank(int(config.obs_size), int(config.goal_bank_capacity))
        self.goals_seeded = len(self.goal_bank)
        if self.goals_seeded:
            log(f"goal bank seeded with {self.goals_seeded} goals from "
                f"{config.goals_path} -- DATA, not competence")
        self.goal_potential = GoalPotential(
            self.reach,
            reach_scale=float(config.goal_reach_scale),
            fallback_scale=float(config.goal_fallback_scale))
        self.goal_minter = GoalMinter(
            self.goal_bank, float(config.reward_novelty_cell),
            float(config.goal_min_separation))
        # THE ONE VARIED COMPONENT of the goal A/B. Every other line of
        # this file is identical across the two arms, which is what makes
        # a difference in outcome attributable to the reasoner -- PROVIDED
        # the two arms are also handed the same candidates, which is what
        # `goal_supply=frontier` is for and what the previous A/B lacked.
        # The metric and the anchor are INJECTED so the setter works with
        # neither, which is the cold-start configuration.
        self.goal_setter = AsyncGoalSetter(
            load_goal_setter(
                config.goal_selector, obs_size=int(config.obs_size),
                min_separation=float(config.goal_min_separation),
                cell=float(config.reward_novelty_cell),
                count=int(config.goal_count),
                settings=GoalSetterSettings(), log=log,
                supply=str(config.goal_supply),
                candidates=int(config.goal_frontier_candidates),
                min_exposure=int(config.goal_frontier_min_exposure),
                metric_provider=lambda: self.reach,
                anchor_provider=self._frontier_anchor),
            log=log)
        # THE GOAL U-TURN TRIPWIRE. Every proposal's mean frontier depth,
        # in order. A goal supply whose depth trends DOWN is turning the
        # agent round however busy the queue looks, and that is the exact
        # failure the last two reasoner arms produced without any number
        # saying so.
        self.goal_depths: list[float] = []
        self._goal_scene_turn = 0
        self.last_goal_tick = -10 ** 9
        # The relabeller's mirror is addressed by the LEARNER's own slot,
        # so its capacity must be the learner's replay capacity per env.
        self.relabeler = HindsightRelabeler(
            n_envs=int(config.n_envs),
            capacity=max(int(config.batch_length) * 4,
                         int(config.replay_capacity) // int(config.n_envs)),
            channels=channels, potential=self.goal_potential,
            bank=self.goal_bank,
            goal_bonus=float(config.reward_goal_bonus),
            goal_radius=float(config.goal_reached_radius),
            progress_weight=float(config.reward_goal_weight),
            step_cost=float(config.reward_step_cost),
            clip=float(config.reward_clip),
            fraction=float(config.hindsight_fraction),
            seed=int(config.seed))

        self.agent = DreamerAgent(config, N64_ACTION_SPEC, seed=config.seed,
                                  relabeler=self.relabeler,
                                  goal_images=self.goal_bank.pixels)
        # THE ADVANTAGE BRIDGE (rl.steer). Off unless a distilled A_phi is
        # named AND lambda is nonzero, and off means the action stream is
        # bit-identical to this stack without it -- no branch taken, no
        # random number drawn. That is what makes the steered/unsteered
        # comparison an A/B rather than two different programs.
        self.steerer = None
        if config.advantage_path and float(config.steer_lambda) != 0.0:
            from rl.advantage import AdvantageDistiller
            from rl.steer import ChunkSteerer, SteerSettings

            distiller = AdvantageDistiller.load(Path(config.advantage_path),
                                                device="cpu")
            self.steerer = ChunkSteerer(
                distiller,
                SteerSettings(
                    lam=float(config.steer_lambda),
                    tau=float(config.steer_tau),
                    candidates=int(config.steer_candidates),
                    horizon=int(config.steer_horizon),
                    context_frames=int(config.steer_context_frames),
                    anneal_events=int(config.steer_anneal_events),
                    lam_floor=float(config.steer_lambda_floor),
                    mc_samples=int(config.steer_mc_samples),
                    uncertainty_scale=float(config.steer_uncertainty_scale),
                    seed=int(config.seed)),
                n_envs=int(config.n_envs),
                mask=(dict(getattr(self.adapter, "policy_action_mask", {})
                           or {})
                      if bool(config.mask_policy_actions) else {}),
                head_names=N64_ACTION_SPEC.head_names)
            log(f"STEERED by {config.advantage_path} at "
                f"lambda={config.steer_lambda} tau={config.steer_tau} "
                f"K={config.steer_candidates} H={config.steer_horizon} "
                f"(A_phi held-out: "
                f"{(distiller.history[-1] if distiller.history else {}).get('accuracy')})")
        # A fresh pool root PER SESSION, not per run. The boot-lineage
        # ledger refuses to re-mint generation 0 for an instance it has
        # already seen (correctly -- that would forge a boot identity),
        # and a reused instance directory would also carry the previous
        # session's sm64 save file into what claims to be a fresh boot.
        self.session_tag = time.strftime("%Y%m%d-%H%M%S")
        self.env = VecEnv(config, self.adapter,
                          root=self.run_dir / "env" / self.session_tag,
                          n_envs=config.n_envs,
                          episode_source="savestate", novelty=self.novelty,
                          scenes=self.scene_counts, potential=self.potential,
                          start_provider=self.director.next_start,
                          retarget_provider=self.director.target_for_scene,
                          goal_provider=self._goal_for_scene,
                          goal_potential=self.goal_potential,
                          seed=config.seed)
        self.ticks = 0
        self.play_ticks = 0
        self.episodes = 0
        self.successes = 0
        self.censored = 0
        self.scene_advances = 0
        self.first_advance_tick: dict[str, int] = {}
        self.returns: list[float] = []
        self.session_origin: tuple[float, ...] | None = None
        self.last_nominate_tick = -10 ** 9
        self.deck_scene_counts: dict = {}
        self.deck_order: list = []
        self.last_train_metrics: dict = {}
        self.stop_reason = "budget"
        self.resumed_from = None
        if resume is not None:
            self._resume(Path(resume))

    # -- persistence ------------------------------------------------------
    def _resume(self, path: Path) -> None:
        self.agent.load(path)
        self.resumed_from = str(path)
        state_path = self.run_dir / "director.json"
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="ascii"))
            self.session_origin = (tuple(state["session_origin"])
                                   if state.get("session_origin") else None)
            by_id = {row["task_id"]: row for row in state.get("tasks", [])}
            for task_id in self._sync_tasks():
                row = by_id.get(task_id)
                if row is None:
                    continue
                record = self.director.tasks[task_id]
                record.attempts = int(row.get("attempts", 0))
                record.successes = int(row.get("successes", 0))
                record.censored = int(row.get("censored", 0))
                record.shelved = bool(row.get("shelved", False))
                record.shelve_reason = row.get("shelve_reason")
        log(f"resumed from {path} at env_steps={self.agent.env_steps} "
            f"train_steps={self.agent.train_steps} "
            f"ring={len(self.shared_ring)} rungs={len(self.ladder.rungs)}")

    # -- goals -------------------------------------------------------------
    def _goal_for_scene(self, scene):
        """(goal, bank index) for an episode standing in `scene`.

        ONE Director lookup, so the picture the policy is shown and the
        index the reward is scored against can never disagree.
        """

        record = self.director.goal_task_for_scene(scene)
        if record is None or record.goal is None or record.goal_ref < 0:
            return None
        return (record.goal, int(record.goal_ref))

    def _mint_goal(self, index: int, state, targets) -> None:
        """A state the agent is standing in, worth pursuing again later."""

        native = self.env.last_native_frame(index)
        # The bank holds OBSERVATION-sized images, because the policy is
        # shown a goal beside its own view and the two must be the same
        # kind of picture. The evaluator-side capture is native 240x320,
        # so it is downscaled here. The first live smoke minted zero goals
        # and counted 29 `rejected_frame` for exactly this.
        minted = self.goal_minter.mint(
            state,
            None if native is None else downscale(native,
                                                  int(self.config.obs_size)),
            self.ticks, targets=targets)
        if minted is None:
            return
        ref, goal = minted
        self.director.sync_goals(self.goal_bank)
        log(f"GOAL minted #{ref} <- {goal.source} at "
            f"{[round(v, 1) for v in goal.position]}")
        self.metrics.write({"kind": "goal", "tick": self.ticks,
                            "ref": ref, **goal.meta()})

    def _goal_scene(self, deck):
        """Which scene to propose goals FOR, round-robin over the live ones.

        NOT `_nomination_scene`, and the reason is measured. That rule --
        the most recently DISCOVERED scene is the frontier of the scene
        graph -- is true when an agent walks outward and FALSE the moment
        a savestate ring seeds episodes into a deep scene: the seeded
        scene is discovered at tick ~0 and the shallow one the boot
        anchor reaches is therefore "newer". On the first long arm every
        one of five proposals went to the castle grounds while 52 of 84
        scene entries and most of the practice were in the seeded scene.
        The goal supply was pointed at the wrong room for the whole run.

        Round-robin removes the single point of failure rather than
        swapping one guess for another: every scene the deck knows
        enough about gets proposals, in turn, so no scene can be starved
        by a rule about which one is "the" frontier. Generic: it reads
        the deck's own scene counts and nothing else.
        """

        counts = deck.scenes()
        live = sorted(scene for scene, n in counts.items()
                      if n >= int(self.config.nominate_min_frames))
        if not live:
            return frontier_scene(deck, 1)
        scene = live[self._goal_scene_turn % len(live)]
        self._goal_scene_turn += 1
        return scene

    def _frontier_anchor(self, scene) -> tuple[float, ...] | None:
        """Where episodes START, for the frontier's depth ranking.

        Only for the scene the boot anchor is actually in: a depth
        measured from an origin in a different coordinate frame is not a
        depth. Returning None leaves the frontier measuring from the
        deck's own centroid, which is the honest anchor-free reading.
        """

        if self.session_origin is None or self.director.anchor_scene is None:
            return None
        if scene is not None and tuple(scene) != tuple(
                self.director.anchor_scene):
            return None
        return self.session_origin

    def _maybe_propose_goals(self) -> None:
        """Collect whatever the goal setter finished; ask for more.

        An EMPTY list is an answer -- "it replied and nothing survived
        grounding" -- and must not read as "still thinking".
        """

        proposed = self.goal_setter.collect()
        if proposed is not None:
            report = (self.goal_setter.reports[-1]
                      if self.goal_setter.reports else {})
            depth = (report.get("frontier") or {}).get("depth_mean")
            if depth is not None:
                self.goal_depths.append(float(depth))
                self.metrics.write({
                    "kind": "frontier", "tick": self.ticks,
                    "scene": report.get("scene"),
                    "depth_mean": depth,
                    "candidates": (report.get("frontier") or {}).get(
                        "candidates"),
                    "depth_units": (report.get("frontier") or {}).get(
                        "depth_units"),
                    "reasoner_fraction": (
                        report.get("chooser_report") or {}).get(
                            "reasoner_fraction"),
                    "chosen_depth": report.get("chosen_depth")})
            for goal in proposed:
                ref = self.goal_bank.add(goal)
                log(f"GOAL proposed #{ref} <- {goal.source} "
                    f"'{goal.label[:60]}'")
                self.metrics.write({"kind": "goal", "tick": self.ticks,
                                    "ref": ref, **goal.meta()})
            if proposed:
                self.director.sync_goals(self.goal_bank)
        if self.ticks - self.last_goal_tick \
                < int(self.config.goal_refresh_ticks):
            return
        if self.goal_setter.busy:
            return
        deck = ExperienceDeck.load(self.run_dir / "experience")
        if not len(deck):
            return
        self.last_goal_tick = self.ticks
        scene = self._goal_scene(deck)
        if self.goal_setter.request(deck, scene, tuple(self.goal_bank.goals),
                                    seed=self.config.seed + self.ticks):
            log(f"goal proposal requested for scene {scene} "
                f"({len(deck)} frames, {self.config.goal_selector})")

    # -- the reachability metric -------------------------------------------
    def _observe_reach(self, index: int, state) -> None:
        """Feed one one-decision edge to the metric's own memory.

        Pushed as a PAIR rather than as a running stream: eight instances
        interleave their decisions into one store, so "the previous push"
        is usually another instance's state and would fabricate an edge
        between two places nothing ever walked between.
        """

        store = self.reach_store
        previous, self.reach_prev[index] = self.reach_prev.get(index), state
        if store is None or previous is None:
            return
        if not (previous.valid and previous.in_world
                and state.valid and state.in_world):
            return
        if tuple(previous.scene) != tuple(state.scene):
            return          # crossings are added by _observe_portals
        if distance(previous.position, state.position) \
                > float(self.config.portal_max_step):
            return          # a warp or a load, not a step a body could take
        self.reach.scenes.add(state.scene)
        scene_id = self.reach.scenes.lookup(state.scene)
        store.push(previous.position, scene_id, follows=False)
        store.push(state.position, scene_id, follows=True)

    def _reach_edge(self, previous, state) -> None:
        """A genuine scene crossing: the edge that spans a scene graph."""

        if self.reach_store is None:
            return
        self.reach.scenes.add(previous.scene)
        self.reach.scenes.add(state.scene)
        self.reach_store.push(previous.position,
                              self.reach.scenes.lookup(previous.scene),
                              follows=False)
        self.reach_store.push(state.position,
                              self.reach.scenes.lookup(state.scene),
                              follows=True)

    def _maybe_train_reach(self) -> None:
        store = self.reach_store
        if store is None or self.reach is None:
            return
        if self.ticks % int(self.config.reach_train_every_ticks) != 0:
            return
        if store.edges()[0].size < int(self.config.reach_batch):
            return
        if not self.reach.fitted:
            self.reach.fit_inputs(store)
        self.reach_metrics = self.reach.train_step(
            store, int(self.config.reach_batch), self.agent.rng)

    # -- portals -----------------------------------------------------------
    def _sync_portal_rungs(self) -> list[str]:
        """Give every scene with a known portal something to chase.

        Idempotent, and cheap enough to call whenever the scene-visit
        counts move -- which is what changes the answer, since the choice
        rule prefers the least-visited destination.
        """

        if not bool(self.config.portal_targets):
            return []
        changed: list[str] = []
        for scene in self.portals.scenes():
            portal = self.portals.choose(scene, self.scene_counts.counts)
            if portal is None:
                continue
            existing = self.ladder.rung_for(scene)
            if existing is not None and existing.source == portal.label:
                continue
            self.ladder.set_rung(Rung(
                scene=portal.scene, position=portal.position,
                label=("a place this scene has been seen to change from, "
                       "leading to scene "
                       + "-".join(str(int(v)) for v in portal.destination)),
                source=portal.label,
                evidence={"observations": int(portal.observations),
                          "provenance": portal.source,
                          "destination": [int(v) for v in portal.destination],
                          "destination_visits": int(
                              self.scene_counts.counts.get(
                                  portal.destination, 0))}))
            changed.append(portal.label)
        if changed:
            self._sync_tasks()
        return changed

    def _known_targets(self) -> list:
        """Every target the run knows of, shelved or not, chased or not."""

        return [rung.as_target() for rung in self.ladder.rungs.values()]

    def _observe_portals(self, index: int, state) -> None:
        """Watch one instance's scene channel for a change worth keeping."""

        recent = self.prev_states.setdefault(index, [])
        if not state.valid or not state.in_world:
            return
        previous = continuous_tail(recent, float(self.config.portal_max_step))
        recent.append(state)
        if len(recent) > 8:
            del recent[:-8]
        if previous is None or previous.scene == state.scene:
            return
        # The same crossing is an edge in the reachability graph. It is
        # the ONLY thing that lets one metric span a scene graph, and it
        # is why the metric subsumes the portal potential rather than
        # sitting beside it.
        self._reach_edge(previous, state)
        portal = self.portals.observe(
            previous, state, source=f"{self.config.run_name}@{self.ticks}")
        if portal is None:
            return
        self.portal_observations += 1
        log(f"PORTAL observed {portal.label} at "
            f"{[round(v, 1) for v in portal.position]} "
            f"(n={portal.observations})")
        self.metrics.write({"kind": "portal", "tick": self.ticks,
                            **portal.meta()})
        self._sync_portal_rungs()
        self.portals.save(self.run_dir / "portals.json")

    def _sync_tasks(self) -> list[str]:
        """Register a reach task per rung; every task shares the ring."""

        self.director.sync_rungs()
        for record in self.director.tasks.values():
            record.ring = self.shared_ring
        return list(self.director.tasks)

    def _save_director(self) -> None:
        rows = []
        for record in self.director.tasks.values():
            row = record.row()
            if record.target is not None:
                row["target_position"] = [float(v)
                                          for v in record.target.position]
                row["target_scene"] = [int(v) for v in record.target.scene]
                row["target_source"] = record.target.source
            rows.append(row)
        (self.run_dir / "director.json").write_text(
            json.dumps({"tasks": rows,
                        "session_origin": (list(self.session_origin)
                                           if self.session_origin else None)},
                       indent=1), encoding="ascii")

    def _save_goal_order(self, directory: Path) -> None:
        """The order a claim run should attempt the bank in, MEASURED.

        A hand-authored sequence would be a route (rule 3). This is the
        learned reachability metric's own answer to "how far is each goal
        from where a fresh boot begins", which is a measurement over the
        agent's own experience. With no metric there is no order file and
        the claim runner falls back to the bank's insertion order -- which
        is itself the order the agent's experience produced them in.
        """

        if (self.reach is None or not self.reach.ready
                or self.session_origin is None
                or self.director.anchor_scene is None
                or not len(self.goal_bank)):
            return
        try:
            gaps = [
                float(self.reach.distance(
                    [self.session_origin],
                    [self.reach.scenes.lookup(self.director.anchor_scene)],
                    [goal.position],
                    [self.reach.scenes.lookup(goal.scene)])[0])
                for goal in self.goal_bank.goals]
        except Exception as error:                          # noqa: BLE001
            log(f"goal order not written: {error}")
            return
        order = [int(i) for i in np.argsort(gaps)]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "order.json").write_text(json.dumps({
            "order": order,
            "source": "reach_from_boot_anchor",
            "decisions": [round(gaps[i], 1) for i in order],
        }), encoding="ascii")

    def checkpoint(self) -> Path:
        directory = self.run_dir / "checkpoints"
        path = self.agent.save(directory / f"step-{self.agent.train_steps:07d}.pt")
        shutil.copyfile(path, directory / "latest.pt")
        # GOALS RIDE WITH THE WEIGHTS. A ring-1 claim run has no Director
        # and no reasoner; the bank beside the checkpoint is where its
        # goals come from, and a goal image is pixels-derived data.
        self.goal_bank.save(directory / "goals")
        self._save_goal_order(directory / "goals")
        if self.reach is not None and self.reach.train_steps:
            self.reach.save(self.run_dir / "reach.pt")
        self.shared_ring.save(self.run_dir / "rings" / EXPLORE_TASK)
        self.ladder.save(self.run_dir / "ladder.json")
        self.portals.save(self.run_dir / "portals.json")
        self._save_director()
        return path

    # -- the loop ----------------------------------------------------------
    def run(self) -> dict:
        config = self.config
        stop_file = Path(config.stop_file)
        deadline = time.time() + self.minutes * 60.0
        started = time.time()
        batch = None
        try:
            self.env.start()
            log(f"fleet up: {config.n_envs} instances, "
                f"device={self.agent.device}, budget {self.minutes:.1f} min")
            while time.time() < deadline:
                if self.ticks % 200 == 0 and stop_file.exists():
                    self.stop_reason = "stop_file"
                    log(f"STOP file present ({stop_file}); shutting down")
                    break
                if batch is None:
                    batch = self.env.step(None)
                else:
                    indices = self.agent.act(batch.obs, batch.valid,
                                             batch.is_first)
                    if self.steerer is not None:
                        indices = self.steerer.override(
                            self.agent, batch.obs, batch.valid,
                            batch.is_first, indices)
                    actions = [indices_to_factored(indices[i])
                               for i in range(config.n_envs)]
                    batch = self.env.step(actions)
                self.ticks += 1
                self._absorb(batch)
                self._maybe_train()
                self._maybe_log(started)
                if (self.agent.train_steps > 0
                        and self.ticks % int(config.checkpoint_every_ticks) == 0):
                    path = self.checkpoint()
                    log(f"checkpoint {path.name}")
        except KeyboardInterrupt:
            self.stop_reason = "interrupt"
            log("interrupted")
        except Exception as error:
            self.stop_reason = f"error:{type(error).__name__}"
            log(f"HALTED: {type(error).__name__}: {error}")
            import traceback
            traceback.print_exc()
        finally:
            summary = self._finish(started)
        return summary

    def _absorb(self, batch) -> None:
        """Store transitions, run reward bookkeeping, mint rings."""

        config = self.config
        any_valid = False
        goal_refs = getattr(batch, "goal_ref", None)
        states = [self.adapter.read(sample)
                  for sample in batch.telemetry.open("goal_setter")]
        for index in range(config.n_envs):
            if batch.valid[index] and batch.obs[index] is not None:
                any_valid = True
                goal_ref = int(goal_refs[index]) if goal_refs is not None \
                    else -1
                slot = self.agent.observe(
                    index, batch.obs[index],
                    factored_to_indices(batch.action[index]),
                    float(batch.reward[index]),
                    bool(batch.is_first[index]),
                    bool(batch.is_terminal[index]),
                    goal_ref)
                # The ring-2 MIRROR of that exact slot. This is the whole
                # of how hindsight crosses the boundary: the learner keeps
                # pixels at an address, this keeps state at the same
                # address, and neither knows what the other holds.
                self.relabeler.record(
                    index, slot, states[index], goal_ref,
                    base_reward=(float(batch.reward[index])
                                 - float(batch.goal_reward[index])),
                    terminated=bool(batch.is_terminal[index]))
        if any_valid:
            self.play_ticks += 1

        samples = batch.telemetry.open("ring_minter")
        log_frames = self.experience.due(self.ticks)
        for index, info in enumerate(batch.info):
            state = self.adapter.read(samples[index])
            if state.valid and state.in_world and self.session_origin is None:
                self.session_origin = state.position
                self.director.anchor_scene = state.scene
            if "episode_begin" in info:
                self.minter.begin_episode(index, state)
                # A LOAD teleports the instance; the state it lands in
                # does not follow the state the last episode ended in.
                self.reach_prev[index] = None
                # A LOAD teleports the instance. Without clearing the
                # trajectory tail, the jump from the state an episode
                # ended in to the state the next one starts in would read
                # as a scene transition and mint a portal out of thin air.
                self.prev_states[index] = []
            if "episode_end" in info:
                summary = info["episode_end"]
                self.episodes += 1
                self.successes += int(bool(summary.get("success")))
                if self.steerer is not None and (
                        summary.get("reason") in ("scene_advance", "counter")):
                    # NATIVE progress, and only native progress, anneals
                    # the prior away. Nothing the prior itself produces
                    # counts here, or it would keep its own justification
                    # alive.
                    self.steerer.record_events(1)
                if summary.get("reason") == "scene_advance":
                    self.scene_advances += 1
                    key = "-".join(str(v) for v in state.scene)
                    self.first_advance_tick.setdefault(key, self.ticks)
                    log(f"SCENE ADVANCE -> {state.scene} "
                        f"(entry #{self.scene_counts.counts.get(state.scene)},"
                        f" tick {self.ticks})")
                    # A destination that has now been visited may no
                    # longer be the least-visited one out of the scene
                    # behind it: re-choose before the next episode.
                    self._sync_portal_rungs()
                self.returns.append(float(summary.get("return", 0.0)))
                if len(self.returns) > 200:
                    self.returns.pop(0)
                self.director.record_episode(summary)
                self.metrics.write({"kind": "episode", "tick": self.ticks,
                                    **summary})
            if "episode_censored" in info:
                self.censored += 1
                self.prev_states[index] = []
                self.director.record_episode(info["episode_censored"],
                                             censored=True)
            # `played`, not `phase`: phase already reads LOAD on the
            # decision an episode ended, which is exactly the decision
            # that entered a new scene and is worth remembering.
            if not batch.played[index]:
                continue
            self._observe_portals(index, state)
            self._observe_reach(index, state)
            if log_frames:
                self.experience.record(self.env.last_native_frame(index),
                                       state, self.ticks, index)
            # A candidate GOAL, on its OWN cadence. This used to be gated
            # on the experience log having just written a frame, and that
            # log stops at `frame_log_cap` (12,000) -- so goal minting
            # stopped permanently, part-way through a long run, and no
            # counter said why. A goal costs one downscaled image; the
            # frame log's cap is about disk.
            if self.ticks % int(self.config.goal_mint_every_ticks) == 0:
                self._mint_goal(index, state, self._known_targets())
            task_id = self.director.assigned.get(index, EXPLORE_TASK)
            record = self.director.tasks.get(task_id)
            # Measure the approach to EVERY known target, always. What
            # the Director happens to be scheduling must never decide
            # what the run's primary progress trace can see.
            self.minter.watch(state, self._known_targets())
            # `aim`, not `target`: a GOAL task carries its objective as a
            # Goal and its `target` is always None, so passing `target`
            # meant a goal task could never mint an approach savestate --
            # the reverse curriculum's ladder never got a rung for the one
            # kind of task this session added.
            provenance = self.minter.consider(
                index, state, self.ticks,
                target=None if record is None else record.aim)
            if provenance is None:
                continue
            try:
                payload = self.env.capture(index)
            except Exception as error:
                log(f"savestate mint failed on slot {index}: {error}")
                continue
            self.shared_ring.add(RingEntry(
                payload=payload, position=state.position, scene=state.scene,
                counters=state.counters,
                source=f"{provenance}:{task_id}", minted_at=self.ticks))
            if provenance == "new_scene":
                log(f"minted first savestate in scene {state.scene}")
        self._maybe_nominate()
        self._maybe_propose_goals()
        self._maybe_train_reach()

    # -- the bridge --------------------------------------------------------
    def _nomination_scene(self) -> tuple | None:
        """Which scene to ask about: the newest one we know enough about.

        Deepest-first is the only ordering available without game
        knowledge, and it is the right one: the most recently discovered
        scene is the frontier of the scene graph.
        """

        minimum = int(self.config.nominate_min_frames)
        counts = self.deck_scene_counts
        deep_first = list(reversed(self.deck_order))
        unrunged = [scene for scene in deep_first
                    if counts.get(scene, 0) >= minimum
                    and self.ladder.rung_for(scene) is None]
        if unrunged:
            return unrunged[0]
        runged = [scene for scene in deep_first
                  if counts.get(scene, 0) >= minimum]
        return runged[0] if runged else None

    def _maybe_nominate(self) -> None:
        rung = self.nominator.collect()
        if rung is not None:
            self.ladder.set_rung(rung)
            self._sync_tasks()
            log(f"RUNG scene={rung.scene} '{rung.label[:60]}' "
                f"<- {rung.source}")
            self.metrics.write({"kind": "rung", "tick": self.ticks,
                                **rung.meta()})
            self.ladder.save(self.run_dir / "ladder.json")
        if self.ticks - self.last_nominate_tick \
                < int(self.config.nominate_every_ticks):
            return
        if self.nominator.busy:
            return
        deck = ExperienceDeck.load(self.run_dir / "experience")
        self.deck_scene_counts = deck.scenes()
        self.deck_order = deck.discovery_order()
        scene = self._nomination_scene()
        if scene is None:
            return
        self.last_nominate_tick = self.ticks
        if self.nominator.request(deck, scene, self.session_origin,
                                  seed=self.config.seed + self.ticks):
            log(f"nomination requested for scene {scene} "
                f"({self.deck_scene_counts.get(scene, 0)} frames, "
                f"{self.config.nominator})")

    def _maybe_train(self) -> None:
        config = self.config
        if self.play_ticks < int(config.prefill_ticks):
            return
        if self.ticks % int(config.train_every_ticks) != 0:
            return
        if not self.agent.ready():
            return
        for _ in range(int(config.train_steps_per_call)):
            self.last_train_metrics = self.agent.train_step()

    def _maybe_log(self, started: float) -> None:
        if self.ticks % int(self.config.log_every_ticks) != 0:
            return
        # The portal choice reads the scene-visit counts, and those move
        # continuously. Re-choosing on the log interval keeps a run from
        # chasing a door it has already been through a hundred times.
        self._sync_portal_rungs()
        elapsed = time.time() - started
        row = {
            "kind": "progress", "tick": self.ticks,
            "play_ticks": self.play_ticks,
            "wall_s": round(elapsed, 1),
            "env_steps": self.agent.env_steps,
            "train_steps": self.agent.train_steps,
            "episodes": self.episodes, "successes": self.successes,
            "censored": self.censored,
            "steps_per_s": round(self.agent.env_steps / max(elapsed, 1e-6), 1),
            "mean_return": (round(float(np.mean(self.returns)), 3)
                            if self.returns else None),
            "ring": len(self.shared_ring),
            "ring_seeded": self.ring_seeded,
            "ring_scenes": self.shared_ring.scenes(),
            "novelty_cells": self.novelty.cells,
            "scenes": self.scene_counts.scenes,
            # PER-SCENE ENTRY COUNTS, not just how many scenes exist. The
            # instrument for the regression signature: an agent seeded
            # into a deep scene can leave it, and a count of distinct
            # scenes cannot tell "went somewhere new" from "went back".
            "scene_counts": {
                "-".join(str(int(v)) for v in scene): int(count)
                for scene, count in self.scene_counts.counts.items()},
            "scene_advances": self.scene_advances,
            "field_mean": (round(self.env.field_sum
                                 / max(1, self.env.field_steps), 4)
                           if self.env.field_steps else None),
            "rungs": len(self.ladder.rungs),
            "portals": len(self.portals),
            "portals_observed": self.portal_observations,
            # The reverse curriculum's ladder, one number per target: how
            # close the agent has EVER got. This is the run's primary
            # progress trace long before a scene ever advances.
            "best_approach": {k: round(v, 1)
                              for k, v in self.minter.best_approach.items()},
            "frames_logged": self.experience.count,
            "restarts": self.env.restarts,
            "phases": list(self.env.phases()),
            # THE GOAL SIDE, on the same line as everything else. The
            # portal-1 post-mortem's rule: a progress instrument that can
            # go blank when a mechanism is descheduled is worse than no
            # instrument, so these are unconditional.
            "goals": len(self.goal_bank),
            "goals_live": len(self.director.live_goals()),
            "goals_set": self.env.goals_set,
            "goals_reached": self.env.goals_reached,
            "goals_refused": (self.env.goals_refused_satisfied
                              + self.env.goals_refused_done),
            "goal_relabels": self.relabeler.relabels,
            "reach_ready": bool(self.goal_potential.learned),
            "steer": (None if self.steerer is None
                      else self.steerer.report()),
            **{k: v for k, v in self.reach_metrics.items()},
            **{k: v for k, v in self.last_train_metrics.items()},
        }
        self.metrics.write(row)
        log(f"t={self.ticks} play={self.play_ticks} "
            f"env_steps={self.agent.env_steps} "
            f"train={self.agent.train_steps} eps={self.episodes} "
            f"ret={row['mean_return']} ring={row['ring']} "
            f"cells={row['novelty_cells']} scenes={row['scenes']} "
            f"adv={self.scene_advances} rungs={row['rungs']} "
            f"goals={row['goals']}/{row['goals_live']} "
            f"reached={row['goals_reached']} "
            f"reach={'learned' if row['reach_ready'] else 'euclid'} "
            f"approach={row['best_approach']} "
            f"wm={self.last_train_metrics.get('wm_loss')}")

    def _finish(self, started: float) -> dict:
        try:
            if self.agent.train_steps > 0:
                self.checkpoint()
            else:
                self.shared_ring.save(self.run_dir / "rings" / EXPLORE_TASK)
                self.ladder.save(self.run_dir / "ladder.json")
                self._save_director()
        except Exception as error:
            log(f"final checkpoint failed: {error}")
        try:
            self.experience.close()
            (self.run_dir / "bridge.json").write_text(json.dumps({
                "nominator": self.config.nominator,
                "requests": self.nominator.requests,
                "completions": self.nominator.completions,
                "failures": self.nominator.failures,
                "reports": self.nominator.reports,
            }, indent=1, default=str), encoding="utf-8")
        except Exception as error:
            log(f"bridge report failed: {error}")
        try:
            self.env.close()
        except Exception as error:
            log(f"env close reported: {error}")
        summary = {
            "module": "practice", "run": self.config.run_name,
            "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "stop_reason": self.stop_reason,
            "session_tag": self.session_tag,
            "resumed_from": self.resumed_from,
            "minutes": round((time.time() - started) / 60.0, 2),
            "vec_steps": self.ticks, "play_ticks": self.play_ticks,
            "env_steps": self.agent.env_steps,
            "train_steps": self.agent.train_steps,
            "episodes": self.episodes, "successes": self.successes,
            "censored": self.censored,
            "restarts": self.env.restarts,
            "mask_policy_actions": bool(self.config.mask_policy_actions),
            "actions_masked": self.env.actions_masked,
            "savestate_saves": self.env.savestate_saves,
            "savestate_loads": self.env.savestate_loads,
            "ring": len(self.shared_ring),
            "ring_seeded": self.ring_seeded,
            "ring_scenes": self.shared_ring.scenes(),
            "novelty_cells": self.novelty.cells,
            "mean_return": (round(float(np.mean(self.returns)), 3)
                            if self.returns else None),
            # The headline of the with/without comparison.
            "nominator": self.config.nominator,
            "potential": (None if self.potential is None else {
                "statement": self.potential.statement,
                "weight": float(self.config.reward_field_weight),
                "path": self.config.potential_path,
                "fit": self.potential.stats,
                "mean_value": (round(self.env.field_sum
                                     / max(1, self.env.field_steps), 4)),
                "evaluations": self.env.field_steps,
                "failures": self.env.field_failures}),
            # The mechanism under test. `portals_seeded` is the honest
            # disclosure: records the agent did not find for itself.
            "portals": self.portals.meta(),
            "portals_seeded": self.portals_seeded,
            "portals_from_this_run": self.portal_observations,
            "portals_path": self.config.portals_path,
            "best_approach": {k: round(v, 1)
                              for k, v in self.minter.best_approach.items()},
            "scene_advances": self.scene_advances,
            "scenes_visited": self.scene_counts.meta(),
            "first_advance_tick": self.first_advance_tick,
            "rungs": [rung.meta() for rung in self.ladder.rungs.values()],
            "nominations": {"requested": self.nominator.requests,
                            "completed": self.nominator.completions,
                            "failed": self.nominator.failures},
            "frames_logged": self.experience.count,
            # THE GOAL-CONDITIONED MECHANISM under test. `goals_seeded` is
            # the honest disclosure, the same discipline the portal seed
            # carries: a goal the agent did not mint for itself is DATA,
            # and no capability claim may credit one.
            "goal_selector": self.config.goal_selector,
            "goal_supply": self.config.goal_supply,
            # THE GOAL U-TURN TRIPWIRE, as a number. `depth_trend` is the
            # least-squares slope of the mean frontier depth of successive
            # proposals. It MUST NOT be negative: a goal supply whose
            # depth falls is walking the agent home, which is what the
            # last two reasoner arms did with nothing in any summary
            # saying so.
            "goal_depth": {
                "series": [round(v, 2) for v in self.goal_depths],
                "first": (round(self.goal_depths[0], 2)
                          if self.goal_depths else None),
                "last": (round(self.goal_depths[-1], 2)
                         if self.goal_depths else None),
                "trend": (round(float(np.polyfit(
                    np.arange(len(self.goal_depths)),
                    np.asarray(self.goal_depths, dtype=np.float64), 1)[0]), 4)
                    if len(self.goal_depths) >= 3 else None)},
            "goals": len(self.goal_bank),
            "goals_seeded": self.goals_seeded,
            "goals_minted": self.goal_minter.report(),
            "goals_proposed": self.goal_setter.meta(),
            "goals_set": self.env.goals_set,
            "goals_reached": self.env.goals_reached,
            "goals_refused_satisfied": self.env.goals_refused_satisfied,
            "goals_refused_done": self.env.goals_refused_done,
            "goal_scene_mismatches": self.env.goal_scene_mismatches,
            "hindsight": self.relabeler.report(),
            # THE ADVANTAGE BRIDGE, reported unconditionally. `None` is
            # the honest control arm; a steered arm whose
            # `mean_chosen_advantage` is ~0 is ALSO a control arm and has
            # to be readable as one -- that is the "silently degraded
            # treatment" failure this repo has now hit twice.
            "steer": (None if self.steerer is None
                      else {**self.steerer.report(),
                            "advantage_path": self.config.advantage_path}),
            "reach": (None if self.reach is None else {
                **self.reach.report(),
                "ready": bool(self.goal_potential.learned),
                "store": (0 if self.reach_store is None
                          else len(self.reach_store)),
                "edges": (0 if self.reach_store is None
                          else int(self.reach_store.edges()[0].size)),
                "last": self.reach_metrics,
                "path": self.config.reach_path}),
            "director": self.director.report(),
            "final_train_metrics": self.last_train_metrics,
        }
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=1), encoding="ascii")
        self.metrics.write({"kind": "summary", **{
            k: v for k, v in summary.items() if k != "director"}})
        self.metrics.close()
        self.director.close()
        log(f"done: {summary['stop_reason']} after "
            f"{summary['minutes']} min, {summary['env_steps']} env steps, "
            f"{summary['train_steps']} train steps, "
            f"{summary['episodes']} episodes, "
            f"{summary['scene_advances']} scene advances "
            f"({self.config.nominator})")
        return summary


def main(argv: list[str]) -> int:
    overrides = parse_set_args(argv)
    if "--run" in argv:
        overrides["run_name"] = argv[argv.index("--run") + 1]
    config = Config.from_overrides(overrides)
    minutes = float(argv[argv.index("--minutes") + 1]) \
        if "--minutes" in argv else config.practice_minutes
    resume = Path(argv[argv.index("--resume") + 1]) \
        if "--resume" in argv else None
    session = PracticeSession(config, minutes, resume)
    summary = session.run()
    print(json.dumps({k: v for k, v in summary.items() if k != "director"},
                     indent=1))
    return 0 if summary["stop_reason"] in ("budget", "stop_file") else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
