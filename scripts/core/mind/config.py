"""Runtime configuration for the Mind training and evaluation stack."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True, slots=True)
class MindConfig:
    """Every runtime knob consumed by ``mind`` or its retained ``rl`` layer."""

    # Environment and reset plumbing.
    game: str = "sm64"
    seed: int = 20260818
    n_envs: int = 6
    obs_size: int = 96
    connect_timeout_s: float = 60.0
    transport_watchdog_s: float = 20.0
    reset_menu_budget_ticks: int = 900
    reset_prologue_ticks: int = 600
    reset_settle_ticks: int = 25
    # POST must outlast a game's opening cutscene: the boot anchor is
    # captured at its end, and an anchor taken mid-cutscene replays the
    # whole intro at the start of every restored leg and probe.
    reset_post_ticks: int = 280
    reset_max_ticks: int = 4000
    episode_max_ticks: int = 1200

    # Portable reward economy. Goal progress is measured in learned
    # temporal distance over pixels; telemetry coordinates are not inputs.
    gamma: float = 0.997
    reward_step_cost: float = 0.002
    reward_death_penalty: float = 5.0
    reward_counter_bonus: float = 50.0
    reward_scene_bonus: float = 15.0
    reward_goal_bonus: float = 10.0
    reward_novelty_weight: float = 0.03
    reward_goal_weight: float = 1.0
    reward_clip: float = 60.0
    terminate_on_counter: bool = True
    # A scene crossing is the mission's most valuable event: the leg plays
    # on through it so the interior is experienced, valued, and minted.
    terminate_on_scene_change: bool = False
    terminate_on_new_scene_only: bool = True
    terminate_on_death: bool = True
    terminate_on_goal: bool = False

    # World model.
    device: str = "auto"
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
    wm_reward_scale: float = 10.0
    wm_cont_scale: float = 5.0
    wm_cont_terminal_weight: float = 9.0
    wm_vec_scale: float = 10.0

    # Imagination actor-critic and exploration.
    ac_lr: float = 3e-5
    ac_eps: float = 1e-5
    ac_clip: float = 100.0
    ac_lambda: float = 0.95
    # Entropy pressure is constant while advantages arrive divided by
    # the return scale; the equilibrium pinned stick entropy at ~1.6-2.2
    # nats for hours — visibly weak motor control (wall bumping, slope
    # falls are residual randomness). Self-imitation provides a
    # data-grounded anti-collapse anchor, so the bonus eases.
    ac_entropy: float = 1.5e-4
    ac_slow_rate: float = 0.02
    ac_return_pct_low: float = 5.0
    ac_return_pct_high: float = 95.0
    # The uniform anchor is OFF: KL(uniform||pi)'s per-category gradient
    # grows as 1/p while the policy gradient suppressing a bad action
    # vanishes with p, creating a stable interior equilibrium that pins
    # entropy well above determinism (audit-confirmed; the clamp never
    # binds under unimix). Unimix's 1% floor plus self-imitation already
    # prevent collapse without fighting decisive control.
    ac_kl_anchor: float = 0.0
    ac_kl_clip: float = 5.0
    actor_temp: float = 1.0
    expl_beta: float = 0.05
    expl_burst_eps: float = 0.03
    expl_burst_min: int = 4
    expl_burst_max: int = 16
    # Go-Explore phase two: legs starting from the deepest rungs burst
    # at this multiple of the base rate — return to the frontier, then
    # genuinely explore.
    expl_frontier_scale: float = 5.0

    # Replay and learner cadence. A tick is one decision across the fleet.
    replay_capacity: int = 96_000
    protected_capacity: int = 24_000
    protected_fraction: float = 0.3
    protected_warmup: int = 32
    batch_size: int = 32
    batch_length: int = 64
    prefill_ticks: int = 400
    train_every_ticks: int = 8
    log_every_ticks: int = 200
    checkpoint_every_ticks: int = 2_000

    # Pixel state, goals, curriculum, and online reach metric.
    place_tau: float = 1.0
    # Key places off the reach metric's learned temporal embedding once it
    # is ready: same place = within ~e^tau - 1 decisions of travel. Raw
    # pooled-pixel distance (place_tau) keys the cold start.
    place_embed: bool = True
    place_embed_tau: float = 1.4
    goal_reached_tau: float = 0.9
    goal_separation_tau: float = 1.8
    goal_pair_tau: float = 2.0
    goal_reach_scale: float = 60.0
    goal_bank_capacity: int = 512
    # Half the windows keep their stored (mostly unreached) goal: those
    # are the negatives that keep the critic calibrated. At 0.8 nearly
    # every window carried a reachable goal and the learned return
    # detached from autonomous reality (~75 with zero real success).
    hindsight_fraction: float = 0.5
    ring_capacity: int = 64
    ring_mint_every_ticks: int = 400
    ring_mint_novel_only: bool = True
    # A rung must be minted from a NON-TUMBLING state (view-flow speed
    # EMA at or below this): a captured slide resumes the slide. The
    # threshold sits above walking flow (~0.2-0.4) and below slide/fall
    # flow — at 0.15 it demanded standing still, choked ALL rung
    # minting, and froze the ladder's top for a whole block.
    ring_mint_max_speed: float = 0.45
    # Coverage minting: a calm place farther than this (view L2) from
    # every anchored start is a hole in the ring's net and banks a rung.
    ring_coverage_tau: float = 1.8
    spawn_start_fraction: float = 0.35
    frontier_top: int = 16
    goal_hold_ticks: int = 150
    # Transfer probes: every Nth leg starts from the env's own fresh-boot
    # anchor with the teacher, steering, and practice bursts all off. The
    # probe's student-alone outcome is the online transfer signal; its
    # failure rate raises the share of practice that starts from spawn.
    # The boost is a nudge, deliberately capped low: at 0.4 the mock e2e
    # showed spawn-pinned practice starving the ring's deep starts (stars
    # fell 13 -> 3), and the mission needs interior practice too.
    probe_every_legs: int = 25
    probe_spawn_boost: float = 0.2
    # Route planning and stall recovery. Consecutive goal expiries in one
    # leg mark a stall; the route weight orders goal choice by place-graph
    # hop progress toward the mission's aims.
    goal_route_weight: float = 3.0
    stall_expiries: int = 2
    goal_value_weight: float = 1.0
    reach_online: bool = True
    reach_lr: float = 1e-3
    reach_ready_updates: int = 200
    view_teleport_delta: float = 2.5
    view_speed_scale: float = 0.4

    # Mission memory and policy action contract.
    mind_allow_c: bool = False
    mission_confirm_tau: float = 1.6
    mission_near_tau: float = 1.5
    mission_status_every_ticks: int = 300
    mission_step_bonus: float = 5.0
    mission_confirm_arrivals: int = 3

    # Optional llama.cpp teacher and bounded concept annotator.
    vlm_url: str = ""
    vlm_every_s: float = 30.0
    vlm_concepts: str = ""
    teacher_envs: int = 4
    teacher_ttl_s: float = 5.0
    teacher_prompts: str = ""
    # Self-imitation, the ONLY imitation channel: permanently clone the
    # lead-ups inside protected SUCCESS windows (scene entries,
    # counters), weighted by what each event paid. Outcome gates the
    # clone — teacher-driven and student-alone successes imprint alike,
    # unfiltered steering imprints nothing — so the weight never decays.
    # Calibration: at 0.2 the clone visibly anchored whole-run behavior
    # in the mock e2e (4.7x the stars, but the death-rate decline
    # flattened); 0.1 keeps the consolidation a bias, not a lock.
    self_bc_weight: float = 0.1

    # Evaluation, films, and checkpoints.
    eval_seed: int = 21
    eval_ticks: int = 3_000
    eval_envs: int = 4
    eval_repeats: int = 3
    film: bool = False
    film_stride: int = 5
    film_envs: int = 1
    checkpoint_keep: int = 3
    mind_schema: int = 2

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_overrides(cls, overrides: dict) -> "MindConfig":
        """Build a config from CLI or checkpoint values, rejecting extras."""

        types = {field.name: field.type for field in fields(cls)}
        typed = {}
        for name, raw in overrides.items():
            if name not in types:
                raise KeyError(f"unknown config field {name!r}")
            wanted = types[name]
            if not isinstance(raw, str):
                typed[name] = raw
            elif wanted in ("bool", bool):
                if raw.lower() not in ("true", "false", "0", "1"):
                    raise ValueError(f"{name} must be a bool, got {raw!r}")
                typed[name] = raw.lower() in ("true", "1")
            elif wanted in ("int", int):
                typed[name] = int(raw)
            elif wanted in ("float", float):
                typed[name] = float(raw)
            else:
                typed[name] = raw
        return cls(**typed)

    def replace(self, **changes) -> "MindConfig":
        return replace(self, **changes)


def parse_set_args(argv: list[str]) -> dict[str, str]:
    """Collect ``--set name=value`` pairs from remaining CLI arguments."""

    overrides = {}
    for index, token in enumerate(argv):
        if token != "--set":
            continue
        if index + 1 >= len(argv):
            raise ValueError("--set expects name=value")
        name, separator, value = argv[index + 1].partition("=")
        if not separator:
            raise ValueError(f"--set expects name=value, got {argv[index + 1]!r}")
        overrides[name] = value
    return overrides


def economy_report(cfg: MindConfig) -> dict:
    """Check that farmable dense rewards stay below semantic outcomes."""

    steady_novelty = cfg.reward_novelty_weight / math.sqrt(25)
    loop_yield = steady_novelty * cfg.episode_max_ticks
    doorway_pair = 2 * cfg.reward_scene_bonus / math.sqrt(10)
    milestone_total = cfg.mission_step_bonus * (2 * math.sqrt(12) - 1.46)
    report = {
        "loop_yield_per_episode": round(loop_yield, 3),
        "doorway_pair_10th_entry": round(doorway_pair, 3),
        "goal_bonus": cfg.reward_goal_bonus,
        "scene_bonus_first": cfg.reward_scene_bonus,
        "counter_bonus": cfg.reward_counter_bonus,
        "death_penalty": cfg.reward_death_penalty,
        "milestone_total_12": round(milestone_total, 3),
    }
    report["ok"] = bool(
        milestone_total < cfg.reward_counter_bonus
        and loop_yield < cfg.reward_goal_bonus
        and cfg.reward_goal_bonus <= cfg.reward_scene_bonus
        and cfg.reward_scene_bonus < cfg.reward_counter_bonus
        and cfg.reward_clip > cfg.reward_counter_bonus
        and cfg.reward_death_penalty > 400 * steady_novelty
        and doorway_pair < cfg.reward_counter_bonus
    )
    return report


__all__ = ["MindConfig", "economy_report", "parse_set_args"]
