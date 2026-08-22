"""The ONE configuration object for the v3 learner stack.

One frozen dataclass, sane defaults, flat names so a CLI can override
any field with `--set name=value`. Every runner in `rl/` takes a
`Config` and nothing else; there is no second place to look.

Time unit is the DECISION (one action, three native frames, 100 ms of
game time -- sm64rl.env.actions.NATIVE_FRAMES_PER_ACTION_DECISION).
Every `*_ticks` field below counts decisions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from rl import REPO


@dataclass(frozen=True)
class Config:
    # ---- identity / paths ------------------------------------------
    run_name: str = "dev"
    runs_root: str = str(REPO / "runs" / "v3")
    game: str = "sm64"
    seed: int = 20260811

    # ---- environment -----------------------------------------------
    n_envs: int = 8
    obs_size: int = 96                  # square RGB the policy sees
    connect_timeout_s: float = 60.0
    transport_watchdog_s: float = 20.0
    # An instance that produces no frame for this many consecutive
    # decisions is treated as lost and re-anchored from power-on.
    dead_instance_ticks: int = 300

    # ---- reset script (game-specific behaviour lives in rl.games) ---
    reset_menu_budget_ticks: int = 900
    reset_prologue_ticks: int = 600
    reset_settle_ticks: int = 25        # consecutive in-world decisions
    reset_post_ticks: int = 40          # neutral dwell after in-world
    reset_max_ticks: int = 4000         # give up and power-cycle

    # ---- episodes ---------------------------------------------------
    episode_max_ticks: int = 600        # 60 s of game time
    claim_episode_max_ticks: int = 3000  # 5 min of game time

    # ---- reward (generic primitives; see rl.reward) -----------------
    gamma: float = 0.997
    # The discount INSIDE potential-based shaping. Not the learner's
    # gamma: at g<1 with Phi = -distance/scale the shaping term carries a
    # standing bonus proportional to how FAR the agent is from its
    # target, which is a distortion an early learner reads as "stay
    # away". See rl.reward.RewardSpec.shaping_gamma for the number it was
    # worth in the previous session's arms. At 1.0 the term telescopes
    # exactly and pays for net approach and nothing else.
    reward_shaping_gamma: float = 1.0
    reward_step_cost: float = 0.002
    reward_death_penalty: float = 1.0
    reward_counter_bonus: float = 10.0
    reward_progress_scale: float = 500.0   # world units per reward unit
    reward_progress_weight: float = 1.0
    reward_novelty_weight: float = 0.05
    reward_clip: float = 20.0
    # A reach task's goal: standing within this many state-space units of
    # the target counts as reaching it. This is the success bit M1 is
    # measured on, so it is a terminal bonus, not just shaping.
    reward_target_bonus: float = 10.0
    # Entering a scene the agent has hardly ever been in. Decays as
    # 1/sqrt(entries), so a doorway cannot be farmed, and terminates the
    # episode as a SUCCESS so the Director gets a posterior over it.
    # Before this existed the stack paid nothing for scene changes and
    # measured exactly zero of them in 30 min of practice.
    reward_scene_bonus: float = 15.0
    # PAY FOR LOCOMOTION (rl.reward, the displacement ratchet). Weight on
    # each new record distance from where the current leg of the episode
    # began, in the same units as target progress. This is the term the
    # previous mechanism's post-mortem demanded in writing: a visual
    # potential at distance is an orientation signal and an agent
    # satisfies it by aiming. Zero is off.
    reward_displacement_weight: float = 0.0
    target_reached_radius: float = 150.0
    # A nominated target is a place to act FROM, not the end of the
    # story: stopping the episode on arrival stops the agent a stride
    # short of whatever it was sent there to do. The bonus is paid once
    # per episode either way, and `reached_target` still carries the
    # success bit into the Director's posterior.
    terminate_on_target: bool = False
    terminate_on_counter: bool = True
    terminate_on_scene_change: bool = True
    # Only the FIRST entry into a scene ends the episode. A door the
    # agent already knows should be walked through and kept going --
    # otherwise every episode stops one stride inside the room it just
    # reached, and a scene graph can never be climbed past its first rung.
    terminate_on_new_scene_only: bool = True
    terminate_on_death: bool = True

    # A controller has buttons that are not part of the game -- menu
    # controls -- and the reset script, whose whole job is menus, is the
    # only thing that needs them. Leaving one in the POLICY's action
    # space hands it a way to change the world that has nothing to do
    # with playing: measured 2026-08-12, a random policy started inside a
    # course leaves it through the pause menu in 52-398 decisions, from
    # any position, and masking that ONE button is the only thing that
    # stops it. WHICH heads is declared by the adapter
    # (`policy_action_mask`); this flag is the control arm.
    mask_policy_actions: bool = True

    # ---- learner -----------------------------------------------------
    algo: str = "dreamer"               # "dreamer" | "ppo" (M0 decides)
    device: str = "auto"                # CUDA (4090 preferred), MPS, then CPU
    # world model
    wm_deter: int = 512
    wm_stoch: int = 32
    wm_classes: int = 32
    wm_units: int = 512
    wm_cnn_depth: int = 32
    wm_horizon: int = 15
    wm_kl_free: float = 1.0
    wm_kl_dyn_scale: float = 0.5
    wm_kl_rep_scale: float = 0.1
    wm_lr: float = 1e-4
    wm_eps: float = 1e-8
    wm_clip: float = 1000.0
    # actor-critic
    ac_lr: float = 3e-5
    ac_eps: float = 1e-5
    ac_clip: float = 100.0
    ac_lambda: float = 0.95
    ac_entropy: float = 3e-4
    ac_slow_rate: float = 0.02
    ac_return_pct_low: float = 5.0
    ac_return_pct_high: float = 95.0
    # replay / schedule.  Every *_ticks below counts VEC-STEPS (one
    # decision across the whole fleet = n_envs transitions).
    # batch_size 32 measured 2815 replayed steps/s vs 1557 at 16 for
    # 1.1x the wall time (M0 record): the train step is kernel-launch
    # bound, so the wider batch is nearly free.
    replay_capacity: int = 120_000      # transitions, total across envs
    batch_size: int = 32
    batch_length: int = 64
    prefill_ticks: int = 400            # vec-steps before the first train
    train_every_ticks: int = 8          # vec-steps between train steps
    train_steps_per_call: int = 1
    log_every_ticks: int = 200
    checkpoint_every_ticks: int = 2_000

    # ---- practice / director ----------------------------------------
    practice_minutes: float = 30.0
    ring_capacity: int = 64             # savestates kept per task
    # Whether ring eviction SPARES start states that were GIVEN (replayed
    # out of a corpus) rather than minted by the agent. True is correct
    # and is the default: measured 2026-08-12, a 192-entry ring seeded
    # with 64 replayed states took 417 mints over 330 minutes and ZERO of
    # the 64 survived, so the seeded curriculum was diluted away by about
    # the third hour. False reproduces that blind FIFO exactly, which is
    # what an arm needs when its comparator already ran under it -- a fix
    # that lands between two arms of an A/B is a SECOND difference
    # between them, and this program has already voided one comparison
    # that way today.
    ring_protect_given: bool = True
    ring_mint_every_ticks: int = 400    # rate limit on SAVEB minting
    ring_mint_novel_only: bool = True
    director_explore_floor: float = 0.15
    director_mastered_p: float = 0.9
    director_spotcheck_rate: float = 0.05
    director_shelve_attempts: int = 60
    # Reverse curriculum: a reach episode starts from one of the ring
    # entries NEAREST its target, so practising a move costs a short
    # episode instead of a full traverse.
    curriculum_k: int = 10
    curriculum_fraction: float = 0.8
    # Fraction of episodes that start from the instance's own BOOT ANCHOR
    # -- the state the reset script leaves it in -- instead of a ring
    # savestate. A ring is a curriculum, and a curriculum the claim ring
    # never sees is a train/test gap: ring 1 always begins at the boot
    # anchor, so practice has to keep visiting that distribution.
    spawn_start_fraction: float = 0.2
    # Rate limit on approach-record savestates (vec-steps). Defaults to
    # ring_mint_every_ticks // 8 when left at zero.
    ring_mint_approach_every_ticks: int = 0

    # ---- portals (rl.portals; game-agnostic) --------------------------
    # Places where the adapter's discrete scene channel has been observed
    # to change. Mined from telemetry by generic code, never typed by a
    # human (rule 3). A portal is the only referent in this stack whose
    # potential has a constant-magnitude gradient at every distance, so
    # it is the one an agent cannot satisfy by aiming.
    portals_path: str = ""              # seed memory to merge in at start
    portal_targets: bool = True         # portals supply the reach targets
    # The largest step a body could take between two decisions. Used to
    # find the last CONTINUOUS telemetry sample before a scene tears
    # down, so a portal is never minted from a degenerate one.
    portal_max_step: float = 400.0

    # ---- goals (rl.goals; game-agnostic) -----------------------------
    # THE GENERAL MECHANISM the three special cases above are instances
    # of. The policy takes (pixels, goal image); the reward pays for
    # progress toward the goal in a learned reachability metric; and
    # hindsight relabels every window with a state the agent actually
    # reached, so a new objective costs DATA and not CODE.
    goal_conditioned: bool = True
    goal_bank_capacity: int = 512
    # Share of sampled sequences relabelled with a state from their own
    # future. The rest keep the goal the Director actually assigned, so
    # the policy trains on both what it was told to do and what it did.
    hindsight_fraction: float = 0.8
    reward_goal_weight: float = 1.0
    reward_goal_bonus: float = 10.0
    # THE PIXEL STATE SPACE'S TOLERANCES (L-79, 2026-08-22). The old
    # radii were world units of telemetry position, a currency the next
    # game will not supply; these are L2 distances over the pooled view
    # vector (rl.view: 192-dim, /255), the ge/ line's proven place
    # currency. Granularities, like cell sizes: calibrated per frame
    # pipeline (the golden suite calibrates them on the mock world; the
    # first real-game smoke must re-read them on native frames).
    #   goal_reached_tau     arrival: current view within this of the
    #                        goal's DECK (L-24: a deck, never one view)
    #   goal_separation_tau  bank de-duplication AND the hindsight
    #                        start-separation (L-58/L-70 mirror)
    #   goal_pair_tau        frontier-node <-> banked-goal pairing
    #   place_tau            place identity granularity (PlaceIndex
    #                        leader clustering; L-1's tolerant match)
    # Defaults measured on the mock world's 64px pipeline (2026-08-22:
    # sprint step 0.37, ~100 units 0.63, ~200 units 0.99, ~400 units
    # 1.64, saturation ~2.35, identical-state floor 0.000): tau 1.0
    # reproduces the old 200-unit place cell, 0.9 the old 150-unit
    # arrival radius, 1.8 the old 400-unit separation. SM64-native
    # frames move more per pixel (free camera): the ge/ line's working
    # value there was 1.35 — the first real smoke re-reads these.
    goal_reached_tau: float = 0.9
    goal_separation_tau: float = 1.8
    goal_pair_tau: float = 2.0
    place_tau: float = 1.0
    # DECISIONS per reward unit once the reachability metric is trained.
    # There is no fallback ruler: until the metric is ready the goal
    # potential is FLAT (NaN pays nothing) — events, the step cost and
    # imagination novelty carry the cold start, and the metric trains
    # from the first stored windows.
    goal_reach_scale: float = 60.0
    goal_refresh_ticks: int = 2_000     # vec-steps between queue refreshes
    # Vec-steps between goal-minting attempts. Deliberately NOT tied to
    # the experience log's cadence: that log stops at `frame_log_cap`
    # and minting must not stop with it.
    goal_mint_every_ticks: int = 15
    # An episode refused a goal (it was standing on it) gets asked again
    # this often, since by then it has moved. Zero disables the retry and
    # leaves such an episode unshaped to its end.
    goal_retry_ticks: int = 60
    # THE ONE VARIED COMPONENT of the goal A/B: who picks which goal the
    # Director funds next. "novelty" is the control (the agent's own
    # least-visited experience); "reasoner" asks Gemma. Everything else in
    # this file is identical across the two arms.
    goal_selector: str = "novelty"      # novelty | reasoner
    # WHERE THE CANDIDATES COME FROM, which the 2026-08-12 A/B varied at
    # the same time as the chooser above and therefore could not
    # attribute. "deck" is that A/B's behaviour: any remembered row is
    # selectable, so a chooser can pick a place in the middle of what the
    # agent already covers, and the reasoner arm's coverage fell 29%.
    # "frontier" (rl.frontier) restricts both arms to the EDGE of
    # experience -- boundary cells only, ordered outward by the learned
    # reachability metric -- so selecting backward is structurally
    # unavailable to either and the comparison isolates the chooser.
    goal_supply: str = "deck"           # deck | frontier
    goal_count: int = 4                 # goals proposed per refresh
    # How many edge states are offered to the chooser. Both arms see this
    # same list; it is the A/B's matched budget.
    goal_frontier_candidates: int = 24
    # Empty axis-neighbours a cell needs to count as boundary. Relaxed
    # automatically when nothing qualifies, so an exhausted map degrades
    # to "the least enclosed cells" instead of proposing nothing.
    goal_frontier_min_exposure: int = 1
    goals_path: str = ""                # a goal bank to load at start
    claim_goals: str = ""               # goal bank for a ring-1 run
    # 0 = advance the claim goal when the pixels-side reach head says the
    # current one is achieved; >0 = a fixed decision budget per goal.
    claim_goal_hold_ticks: int = 0

    # ---- the reachability metric (rl.reach; game-agnostic) -----------
    # d(view_a, view_b) in DECISIONS, learned online from the agent's
    # own stored windows (one metric update per learner step, same
    # sampled batch). `ready` gates consumption: below reach_ready_
    # updates the goal potential stays flat rather than shaping on
    # noise. The metric's horizon is the replay window (batch_length).
    reach_online: bool = True
    reach_lr: float = 1e-3
    reach_ready_updates: int = 200

    # ---- the bridge (rl.bridge, rl.field; game-agnostic) -------------
    # THE ONE VARIED COMPONENT of the with/without comparison: a
    # distilled referent potential and the weight it shapes with. Empty
    # path / zero weight IS the control arm -- every other line in this
    # file is identical across the two, so a difference in outcome can
    # only come from the reasoner.
    potential_path: str = ""
    reward_field_weight: float = 0.0
    reward_field_clip: float = 1e9   # off: Phi is already in [0, 1]
    # The other, weaker bridge: who nominates a POINT target from the
    # agent's own experience. Kept because it is the honest control for
    # target selection, and because its failure is the measured reason
    # the potential exists (see rl/field.py's header).
    nominator: str = "frontier"          # frontier | gemma
    nominate_every_ticks: int = 1_500    # vec-steps between nominations
    nominate_min_frames: int = 24        # per scene, before asking
    frame_log_every_ticks: int = 30      # vec-steps between remembered frames
    frame_log_cap: int = 12_000
    bridge_plan_rounds: int = 6
    bridge_candidates: int = 32
    bridge_coarse_votes: int = 3
    bridge_fine_votes: int = 9
    bridge_admit_p: float = 0.6

    # ---- the advantage bridge (rl.fork / judge / advantage / steer) --
    # COUNTERFACTUAL SEMANTIC ADVANTAGE DISTILLATION. A frozen reasoner
    # cannot pick an action -- measured at chance, repeatedly -- and no
    # static quantity computed from a frame can determine one, because
    # two games with their stick codes swapped are identical to it. So
    # the reasoner is never asked for an action: `rl.fork` runs small
    # controlled experiments (one savestate, K action chunks), `rl.judge`
    # asks which CONSEQUENCE is better, `rl.advantage` distils the
    # answers into A_phi(h, u), and this steers the BEHAVIOUR policy
    # toward chunks the prior likes -- never the objective, which stays
    # native reward alone.
    #
    # EVERY FIELD HERE IS OFF BY DEFAULT AND OFF IS BIT-IDENTICAL: at
    # `steer_lambda = 0` rl.steer returns the policy's own action without
    # drawing a random number, so the control arm of the A/B is this
    # stack exactly as it was.
    advantage_path: str = ""            # a distilled A_phi checkpoint
    steer_lambda: float = 0.0           # lambda_0; 0 disables steering
    steer_tau: float = 1.0              # matches AdvantageSpec.tau
    steer_candidates: int = 8           # chunks drawn from mu per proposal
    steer_horizon: int = 20             # must match the fork corpus
    steer_context_frames: int = 3       # frames of history A_phi reads
    # Native progress events (counter moves, scene advances) at which
    # lambda reaches its floor. The prior is a statement about where to
    # look while the native critic has no evidence; as it acquires some,
    # the statement has to get out of the way.
    steer_anneal_events: int = 20
    steer_lambda_floor: float = 0.0
    steer_mc_samples: int = 4           # dropout passes for local uncertainty
    steer_uncertainty_scale: float = 1.0

    # ---- claim -------------------------------------------------------
    claim_boots: int = 4
    claim_policy: str = "checkpoint"    # checkpoint | random | babble
    claim_pixel_instruments: bool = True

    # ---- safety ------------------------------------------------------
    stop_file: str = str(REPO / "runs" / "v3" / "STOP")

    # ---------------------------------------------------------------
    @property
    def run_dir(self) -> Path:
        return Path(self.runs_root) / self.run_name

    def to_dict(self) -> dict:
        return asdict(self)

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True),
                        encoding="ascii")
        return path

    @classmethod
    def from_overrides(cls, overrides: dict) -> "Config":
        """Build a Config from `name=value` strings, typed by the field."""

        types = {f.name: f.type for f in fields(cls)}
        typed: dict = {}
        for name, raw in overrides.items():
            if name not in types:
                raise KeyError(f"unknown config field {name!r}")
            want = types[name]
            if isinstance(raw, str):
                if want in ("bool", bool):
                    if raw.lower() not in ("true", "false", "0", "1"):
                        raise ValueError(f"{name} must be a bool, got {raw!r}")
                    typed[name] = raw.lower() in ("true", "1")
                elif want in ("int", int):
                    typed[name] = int(raw)
                elif want in ("float", float):
                    typed[name] = float(raw)
                else:
                    typed[name] = raw
            else:
                typed[name] = raw
        return cls(**typed)

    def replace(self, **kwargs) -> "Config":
        return replace(self, **kwargs)


def parse_set_args(argv: list[str]) -> dict:
    """Collect every `--set name=value` pair out of an argv list."""

    overrides: dict = {}
    for index, token in enumerate(argv):
        if token == "--set" and index + 1 < len(argv):
            name, _, value = argv[index + 1].partition("=")
            if not _:
                raise ValueError(f"--set expects name=value, got {argv[index + 1]!r}")
            overrides[name] = value
    return overrides


__all__ = ["Config", "parse_set_args"]
