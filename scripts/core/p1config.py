"""CONTRACT — Phase 1 versioned constants (the ONE config; spec §4.2 CON
"thresholds are versioned constants in one config").

Inputs:  none (pure constants).
Outputs: CONFIG (frozen dataclass instance) + CONFIG.to_dict() for
         provenance sidecars (I12). Every threshold change bumps
         CONFIG_VERSION and re-runs the frozen suites (build-plan
         calibration rule). Calibrated values cite the sweep artifact
         that set them (runs/phase1/calibration-*.json).
Invariants touched: I12 (provenance), §4.2 threshold discipline.
Offline test: python -c "from p1config import CONFIG; CONFIG.to_dict()"

Time unit: TICKS. One tick = one action decision = 3 native frames =
0.1 s of game time (sm64rl.env.actions.ACTION_DECISIONS_PER_SECOND=10).
Wall-clock ticks/s is measured live (throughput only, never currency).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class P1Config:
    config_version: str = "p1-v5"
    ticks_per_second: float = 10.0          # game-time currency conversion

    # ---- Atlas (§4.2 conjunction rule) ------------------------------
    # Calibrated 2026-08-07 on the retained corpus (ring-2 mario/level
    # used OFFLINE as disclosed truth, never live):
    # runs/phase1/calibration-2026-08-07.json. Key measurements:
    # same-place settled cos p10 .924 / p25 .986; far-place p99.9 .931;
    # static 1-cos p25 .012; odometer-v0 d-hat COMPRESSES realized
    # time (realized 42 -> d-hat ~89; realized 345 -> ~174), so d-hat
    # units run ~1.5-2x realized ticks mid-range: tau_d=60 d-hat units
    # is ~25-30 realized ticks of spacing — distinct places under the
    # measured cos separation, and keeps the G1 30-60 d-hat band
    # populated (adjacent nodes sit at d-hat >= tau_d).
    tau_e: float = 0.055           # embedding novelty: 1 - cos > tau_e
    tau_d_ticks: float = 60.0      # odometer novelty: d-hat > tau_d
    settle_window: int = 5         # ticks (0.5 s dwell/settled)
    settle_eps: float = 0.012      # mean consecutive 1-cos below => settled
    merge_eps_ticks: float = 30.0  # asymmetric merge: both d-hat < eps
    merge_min_cos: float = 0.94    # embedding match required for merge
    match_cos: float = 0.945       # terminal signature match threshold
    loc_min_cos: float = 0.90      # localization: below this = off-map
    loc_margin: float = 0.010      # hysteresis challenger margin
    loc_hz_ticks: int = 10         # localize every 10 ticks (1 Hz)
    loc_confirm: int = 2           # consecutive keyframes to switch
    sigs_per_node: int = 4         # K multi-view centroids
    mint_check_nearest: int = 3    # d-hat checked vs M embedding-nearest

    # ---- Odometer (§4.3; architecture pinned by gated Phase 0a) -----
    bucket_edges: tuple = (15, 30, 60, 120, 240, 480)   # ticks
    max_k_ticks: int = 480         # trust radius (48 s < spec 60 s cap)
    ensemble: int = 5
    conf_std_max: float = 0.55     # ensemble std (bucket units) gate;
                                   # 0a G4 Spearman 0.659 validates it
    # E[bucket] -> ticks via geometric bucket midpoints:
    bucket_mid_ticks: tuple = (8.0, 21.0, 42.0, 85.0, 170.0, 339.0, 640.0)

    # ---- live terminal detection (§2 NODE conjunction) --------------
    # Batch-5 replay audit: 24/147 pursuits had sig+dwell arrival
    # moments but only 4 passed d-hat<20 — fresh-data odometers read
    # at-node states higher than v0. 30 d-hat units ~= realized 10-15
    # play ticks under the measured compression (calibration json),
    # i.e. the build plan's "t_term ~15 ticks" intent.
    t_term_ticks: float = 30.0
    dwell_ticks: int = 5           # settled >= 0.5 s at terminal

    # ---- Pilot (§4.5) ----------------------------------------------
    gru_hidden: int = 256
    dhat_hist: tuple = (6, 4, 2, 0)  # ticks-ago offsets (0b v5 finding)
    beta_ticks: float = 30.0       # advantage temperature
    w_max: float = 4.0             # advantage weight clip
    settled_goal_bias: float = 4.0 # settled endpoints oversampled (§4.5)
    curriculum_start_k: int = 100  # ticks; widen with measured reach
    curriculum_max_k: int = 480
    train_window: int = 128        # BPTT window, ticks
    pilot_lr: float = 3e-4
    pilot_steps: int = 3000
    pilot_batch: int = 64          # windows per step
    pilot_temp: float = 1.0        # live sampling temperature
    dhat_scale: float = 100.0      # d-hat ticks / this => net input

    # ---- Eye-lite (Phase 1 scope: cuts + events only, I4 untouched) --
    # E2 persistence rule (calibrated 2026-08-07): >=3 ticks with gap
    # >0.15 inside a 40-tick window separates transitions (100% of 54)
    # from background (2.4% of windows); single-threshold does NOT.
    e2_gap_high: float = 0.15
    e2_persist: int = 3
    e2_window: int = 40
    e2_refractory: int = 60
    # E1 calibrated 2026-08-07 (runs/phase1/calibration-eye-2026-08-07
    # .json): threshold 3.0 + 2-tick persistence = 15/15 old-corpus
    # death edges recalled, ~2 events/boot false rate on death-free
    # smoke data (fades — where cutting is correct anyway).
    e1_logit_threshold: float = 3.0
    e1_persist: int = 2
    e1_refractory_ticks: int = 50

    # ---- lane / boots ----------------------------------------------
    n_slots: int = 8
    boot_ticks: int = 9000
    # fixed prologue (menu-exit tick p50 114 / p90 305 on this babble),
    # then the §5.6 generic UI prior takes over: on sustained-static
    # screens (menus, pause, dialogs) chunk mode taps START/A instead
    # of a chunk. Velocity-band world detection was retired after the
    # 2026-08-07 smoke: the animated title screen sits in any in-world
    # velocity band (runs/phase1/smoke.log).
    prologue_ticks: int = 600
    static_eps: float = 0.004      # trailing-mean 1-cos below = static
    static_win: int = 30
    ui_prior_p: float = 0.5        # P(tap START/A | static screen)
    keyframe_every: int = 20       # bounded JPEG cadence (sanctioned)
    stall_ticks: int = 50          # feature-velocity stall => UNSTICK
    stall_eps: float = 0.002

    # ---- Router (§4.2 / build order 3) ------------------------------
    death_price_ticks: float = 600.0
    edge_obs_max_dt: int = 600     # localized a->b beyond this: no edge

    # ---- Scheduler v0 / trials (build order 6; gates G1/G2) ---------
    quota_expand: float = 0.70
    quota_consolidate: float = 0.30
    quota_attempt: float = 0.0
    trial_band_lo: float = 30.0    # G1 target band, d-hat ticks
    trial_band_hi: float = 120.0
    trial_budget_mult: float = 2.0 # reach budget = mult * d-hat
    return_budget_mult: float = 3.0
    scramble_max_cos: float = 0.90 # scrambled sig must differ this much
    g1_min_pairs: int = 120
    g1_floor_band: tuple = (30.0, 60.0)
    g1_floor_rate: float = 0.25

    # ---- Bench (build order 7) --------------------------------------
    bench_bands: tuple = ((30.0, 60.0), (60.0, 120.0), (120.0, 240.0))
    bench_per_band: int = 16
    babble_arm_per_suite: int = 16

    def to_dict(self) -> dict:
        return asdict(self)


CONFIG = P1Config()
