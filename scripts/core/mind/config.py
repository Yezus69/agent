"""MindConfig — one flat frozen dataclass, plus the reward-economy audit.

Extends rl.config.Config (the v3 learner's tuned Dreamer hyperparameters
were measured on this box — batch 32x64 replays ~2815 steps/s — and are
kept as-is). New fields cover what v3 never had: the ensemble/disagreement
exploration channel, the protected rare-event replay stratum, the place
memory, the director's goal cadence, the bounded VLM, and the sealed
evaluation protocol.

THE ECONOMY AUDIT (L-49, L-25). Every dense term must be dominated by the
semantic outcomes at its laziest satisfaction. `economy_report` computes
the bounds from the config itself and the golden test asserts them, so a
scoring change that makes wandering profitable fails the suite instead of
costing a night run (night4's autopsy priced this law: novelty farming
out-scored the run's best summit push 1237:858).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rl import REPO
from rl.config import Config


@dataclass(frozen=True)
class MindConfig(Config):
    # ---- identity ----------------------------------------------------
    runs_root: str = str(REPO / "runs" / "mind")
    seed: int = 20260818

    # ---- environment -------------------------------------------------
    n_envs: int = 6
    obs_size: int = 96

    # ---- episodes ------------------------------------------------------
    episode_max_ticks: int = 1200        # 2 min of game time per leg

    # ---- reward economy (rl.reward.RewardSpec reads these) ------------
    gamma: float = 0.997
    reward_step_cost: float = 0.002
    reward_death_penalty: float = 5.0    # a death must out-cost a leg of farming
    reward_counter_bonus: float = 50.0   # THE STAR: dominates everything
    reward_scene_bonus: float = 15.0     # decays 1/sqrt(entries) in the engine
    reward_goal_bonus: float = 10.0
    reward_novelty_weight: float = 0.03  # decays 1/sqrt(visits); the audit
                                         # below bounds a 1200-tick loop at
                                         # 7.2 < one goal bonus (0.05 gave 12
                                         # and FAILED it — the audit works).
                                         # Counted on visual PLACE keys now
                                         # (L-79); the laziest satisfaction
                                         # is camera-spinning new views at
                                         # one spot, bounded per spot by the
                                         # finite view cells there and
                                         # decayed 1/sqrt like everything.
    reward_clip: float = 60.0            # must exceed the counter bonus
    reward_progress_weight: float = 0.0  # no hand-picked targets in this stack
    reward_displacement_weight: float = 0.0  # the moat lesson stays learned
    spawn_start_fraction: float = 0.35   # L-54: practice what the bar measures

    # ---- replay ---------------------------------------------------------
    replay_capacity: int = 96_000        # recency rings, total across envs
    protected_capacity: int = 24_000     # rare-event reservoir, total
    protected_fraction: float = 0.3      # sampling share from the reservoir
    # L-74: ramp that share by how many DISTINCT windows the reservoir
    # holds. 30% of every batch drawn from three windows is memorisation,
    # not rare-event replay (measured live on run5: hz 332 -> 34).
    protected_warmup: int = 32
    persist_every_ticks: int = 1000      # vec-steps between shard flushes

    # ---- learner (wm_*/ac_*/batch_* inherited from Config) -------------
    # Head loss scales: recon is a per-pixel SUM (~1e2 per step) while a
    # star or a death is one CE term on a 1-in-1e3..1e5 row; unscaled,
    # the model underfits exactly the events the mission is about
    # (measured: death separation 0.01 after 1.5k updates, then 10x/5x).
    wm_reward_scale: float = 10.0
    wm_cont_scale: float = 5.0
    # L-55's terminal upweighting (a terminal row is 1-in-1e3..1e5), and
    # L-72's correction: the same factor is removed from the LOGIT
    # wherever the probability is consumed, because cont is not an
    # ordinary head -- it IS the discount.
    wm_cont_terminal_weight: float = 9.0
    # L-56: the vec (the agent's self-knowledge) is a reconstruction
    # target. Recon is a SUM over 3*S*S pixels (~1e3 at init); the vec
    # sum over 65 dims needs a scale to be visible at all, and this one
    # puts it at a few percent of the trunk gradient - enough that KL
    # cannot drop the block, small enough that pixels still dominate the
    # representation (the world model is the best organ in this repo).
    wm_vec_scale: float = 10.0
    # L-66: normalized RND novelty (0 at the running mean, up to 5 sd),
    # spent ONLY in imagination. 0.05 puts a genuinely new transition at
    # up to 0.25/step against a 0.002 step cost and an ordinary one at
    # exactly 0 - a live channel that still cannot outbid a goal (10) or
    # a scene entry (15) over any horizon the agent plans on.
    expl_beta: float = 0.05
    actor_temp: float = 1.0
    # L-77: a KL anchor to the frozen (uniform) init, per head and
    # normalized like the entropy bonus. An entropy bonus's gradient
    # vanishes exactly at saturation and this one does not, which is
    # why B reached 0.065 nats over run7 with the entropy term already
    # in place. Same coefficient as ac_entropy: it is deliberately
    # weaker than entropy near uniform and far stronger near the floor.
    ac_kl_anchor: float = 3e-4
    ac_kl_clip: float = 5.0              # per-sample (L-21)
    # Commitment bursts (L-4: novelty momentum / launch-heading bursts).
    # Per-step independent sampling is a random walk (~sqrt(T) reach);
    # with probability eps a full-magnitude stick heading is HELD for
    # min..max decisions on the EXECUTED action stream. The actor trains
    # in imagination, so bursts never enter the policy gradient; the
    # world model learns from executed actions either way (honest).
    expl_burst_eps: float = 0.03
    expl_burst_min: int = 4
    expl_burst_max: int = 16

    # ---- place memory (visual identity; taus inherited from rl.Config:
    # place_tau, goal_*_tau — L-79) ---------------------------------------
    frontier_top: int = 16
    # A single-tick VIEW change above this is a teleport (death tint,
    # scene fade, savestate restore), not locomotion: it breaks the
    # place graph's edge stream and never steers the flow EMA (L-42's
    # rule in view units; the mock's death tint measures ~4-6, a
    # walking step ~0.05-0.3).
    view_teleport_delta: float = 2.5
    # View delta per decision that reads as "full speed" in the memory
    # features (slot 9); the mock's full sprint measures 0.37/decision.
    view_speed_scale: float = 0.4
    # "Same place" for mission corroboration (L-64) and leg-start
    # concentration (L-43), in view units (1.6 ~ the old 400 units on
    # the mock's pipeline).
    mission_confirm_tau: float = 1.6
    mission_near_tau: float = 1.5

    # ---- director --------------------------------------------------------
    goal_hold_ticks: int = 150           # 15 s before a stalled goal rotates
    # L-18, RE-BOUGHT AND RE-PAID (run2, 2026-08-18): with C free the
    # student pressed camera buttons at random all hour (C entropy
    # ~1.2-1.6), scrambling the screen-relative drive contract ("forward
    # walks away from the camera") — the teacher's arrival rate ran
    # 4-7x BELOW the GE line's with the same Gemma. The camera stays
    # pinned for policies; the auto-cam behind Mario is what makes
    # every steering channel in this repo mean what it says.
    mind_allow_c: bool = False

    # ---- bounded VLM (empty url = fully inert) --------------------------
    vlm_url: str = ""
    vlm_every_s: float = 30.0
    vlm_concepts: str = ""               # prompts json path (game data)

    # ---- THE TEACHER (Gemma drives; the mind learns from what happens) --
    # run1's owner verdict: an honest learner fed only its own random
    # experience circles in place while the component that KNOWS the
    # game idles. Teacher-driven envs put Gemma's proven drive channel
    # (L-32/33/37) on the executed stream; the world model and critic
    # learn from those transitions like any others (a world model does
    # not care who acted), and a small BC prior on teacher rows gives
    # the actor a head start (audit item 3's allowance). Eval remains
    # student-only. Active only when vlm_url is set.
    teacher_envs: int = 4                # envs 0..k-1 are Gemma-driven
    teacher_ttl_s: float = 5.0           # a directive steers this long (L-32)
    teacher_prompts: str = ""            # default: ge/prompts/sm64-agent.json
    # THE CRITIC'S SAY in goal choice: weight on the z-scored value the
    # critic assigns each candidate goal from the live belief. RL
    # arbitrates the reasoner's proposals (audit item 8, at act time).
    goal_value_weight: float = 1.0
    mission_status_every_ticks: int = 300  # remind the driver of its step
    # MISSION MILESTONES (the owner's sparse-reward directive): the game
    # announces almost nothing, so progress is INFERRED from the
    # interaction — the first time EVER an arrival grounds a plan step,
    # this bonus flows into the env reward. Once-per-step-ever: at most
    # ~n_steps payments per run, unfarmable, below scene (15) per event.
    # L-64: a milestone must be CORROBORATED (the same name at the same
    # place, this many times) and it DECAYS 1/sqrt(k), so a whole plan's
    # milestones cannot out-earn one star. run4 paid +60 on six single
    # utterances -- more than a star is worth -- every one of them
    # outdoors, before the agent had ever entered the castle.
    mission_step_bonus: float = 5.0
    mission_confirm_arrivals: int = 3
    bc_weight: float = 0.3               # CE prior on teacher rows; 0 = off
    # BC IS SCAFFOLDING, NOT IDENTITY (owner's directive, 2026-08-18):
    # the prior halves every bc_half_life train steps, so the actor's
    # asymptotic objective is the IMAGINED ENVIRONMENT RETURN alone —
    # RL owns the endgame; Gemma seeds it (data quality, named goals,
    # curriculum) and graduates to coach via the follow_p gate.
    bc_half_life: int = 2000

    # ---- evaluation -------------------------------------------------------
    eval_seed: int = 21
    eval_ticks: int = 3000
    eval_envs: int = 4
    # L-68: n=4 with no replicates cannot distinguish "learned nothing"
    # from "learned everything". At run4's own teacher-driven entry rate
    # P(observe 0 castle entries | the student matches the teacher) =
    # 0.44, so a zero was the modal outcome under BOTH hypotheses. Each
    # repeat is a fresh sealed protocol at seed + k, pooled.
    eval_repeats: int = 3

    # ---- films / checkpoints ---------------------------------------------
    # PRACTICE FILM (2026-08-21): the verification standard is a human
    # watching gameplay, and until now the only footage came from
    # run_eval --video — so nobody could watch the agent LEARN, only
    # the frozen checkpoints it left behind. `--film` writes native
    # frames from the first `film_envs` envs and assembles them at
    # TRUE SPEED (10/film_stride; a 3x-fast film once made honest
    # running read as flying).
    film: bool = False
    film_stride: int = 5
    film_envs: int = 1
    checkpoint_keep: int = 3
    # 2 (2026-08-21): action-conditioned outcome heads, vec
    # reconstruction, RND novelty, LayerNorm trunks, stable goal-bank
    # slots. Schema-1 checkpoints do not load into schema-2 modules.
    mind_schema: int = 2


def economy_report(cfg: MindConfig) -> dict:
    """Bound every farmable currency below one semantic outcome.

    The laziest behaviors and what they earn per episode:
      * novelty looping: after burn-in (25 visits per cell) a loop pays
        novelty_weight / sqrt(25) per decision at best.
      * step refund: there is none (step cost is negative).
      * scene shuttling: the engine decays 1/sqrt(entries) and counts an
        episode's own start scene, so a doorway pays ~2 * bonus/sqrt(n).
    """

    steady_novelty_per_tick = cfg.reward_novelty_weight / 5.0   # 1/sqrt(25)
    loop_yield = steady_novelty_per_tick * cfg.episode_max_ticks
    doorway_pair = 2.0 * cfg.reward_scene_bonus / (10.0 ** 0.5)  # 10th entries
    report = {
        "loop_yield_per_episode": round(loop_yield, 3),
        "doorway_pair_10th_entry": round(doorway_pair, 3),
        "goal_bonus": cfg.reward_goal_bonus,
        "scene_bonus_first": cfg.reward_scene_bonus,
        "counter_bonus": cfg.reward_counter_bonus,
        "death_penalty": cfg.reward_death_penalty,
    }
    # The whole plan's milestone ladder, decayed 1/sqrt(k) over a
    # generous 12 steps: sum(1/sqrt(k), k=1..n) ~ 2*sqrt(n) - 1.46.
    milestone_total = cfg.mission_step_bonus * (2.0 * math.sqrt(12) - 1.46)
    report["milestone_total_12"] = round(milestone_total, 3)
    report["ok"] = bool(
        milestone_total < cfg.reward_counter_bonus
        and loop_yield < cfg.reward_goal_bonus
        and cfg.reward_goal_bonus <= cfg.reward_scene_bonus
        and cfg.reward_scene_bonus < cfg.reward_counter_bonus
        and cfg.reward_clip > cfg.reward_counter_bonus
        and cfg.reward_death_penalty > 4 * steady_novelty_per_tick * 100
        and doorway_pair < cfg.reward_counter_bonus)
    return report


__all__ = ["MindConfig", "economy_report"]
