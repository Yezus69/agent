# State (core, 2026-11-01 01:30): START HERE - lab/proposals/2026-11-01-next-session-handoff.md (D046), then this file, D042-D046, R303-R307

- **11-01 night (D042, the owner: "complete the build in one go and then test it and run brain surgery on it after live runs"):**
  - **The full build** (commit 36f485d2; every part behind a switch that defaults off - with all off it trains bit-identically to
    68586e07 and plays old checkpoints bit-identically): the player's memory stored per replay row and training windows started from it
    (`--burn-in 16`); the agent's own scalar senses (health, lives, coins, stars, paid level, gap to the session record, session
    clock) as world-model inputs rebuilt from the state (`--use-sc`); pain, death and 3-s danger predicted from the state with gradient
    into it (`--wm-senses`); the progress sense's loss inside the world model's (`--ps-wm`); imagination charged for predicted pain and
    stopped at predicted deaths (`--pain-im`, `--cont-im`); event-centred replay (`--live-focus`); deaths booked at the fade's first dark
    frame (`--death-at a`); curiosity and hindsight goals off. Surgery mirrors it all and adds sense reads before hits and deaths and
    R248's imagination-drift test. 56 tests; 8 injected bug classes caught.
  - **R303:** the learner runs no faster on the PRO 5000 (174 vs 178 ms; 20,554 small kernels per update). **R304:** Luna fails R233's
    bars as the reviewer (within-life order 0.71 vs Terra 0.946); Terra stays. **R305 (L6-trace, 15 min):** the progress sense drives
    19 percent of the world model's step; frontier imagination no longer drifts (+0.02 vs -2.12 sense units in 15 steps); pain head
    foresees hits at AUC 0.84; imagination still only 5.5 percent of the actor; no survival gain yet (deaths 22 vs plain 20, parent 8).
  - **Owner 11-01 ~00:55 (D043): the goal is stars, not survival** - every L6 verdict is Q4's climb toward the King Bob-omb star, with
    the summit, the Chain Chomp's post, coins and stars beside it; deaths only a side line.
  - **Nothing running (11-01 ~01:15).** L6-run2 (D044 restart with --focus-harm 1 and --sense-adv 1.0) was stopped by the owner after
    10 live minutes (D045, R307): its corrections held self-imitation at 0.17 where L6-run's climbed to 0.31, but no 3-hour run of this
    system can reach a star (odds under 5 percent) while the pay rule pays mostly for the commute. **Waiting for the owner's next
    instruction before any new run.** Next (D046, the owner): no commute pay (records must not reset at every restart), Terra's budget
    on frontier progress, --judge-zoom live, Terra's own per-star milestones, the full system, sign of life on short gated runs before
    any long run - step by step in lab/proposals/2026-11-01-next-session-handoff.md.
  - Codex meter 61-62 of the 80 cap until 11-04 19:11 (the account shows two free full-reset credits - the owner's, untouched).

- **System map (31 Oct, 68586e07):** docs/SYSTEM.md (code map with line numbers, every pay signal and loss, the measured pull,
  priors, compute, lineage) with one figure per section in docs/system/figures/; owner's page https://claude.ai/artifact/SeP1ttpnSqkVVWm3TgSdrM.
  Stale for the learner since 36f485d2 (the switches above); its numbers describe L3's system, which is L6-run's plain arm.

- **Owner 10-31 evening (D040, corrected by D041):** build on the Q4 system, not a replacement; simpler; every sense on; Terra's priors
  used for the whole game so the complete system keeps improving toward all 120 stars. No long run unless it can plausibly get a star.
- **Done 10-31 (14711d3, 65cb9e4; R297, R300-R302):** Terra rates every life toward its own list of open stars (`--judge-game 1`;
  at 0 stars King Bob-omb, Chain Chomp's gate, 8 red coins, 100 coins); coin and star counters pay (reader v2, coins 96.6 percent exact);
  pain stays out of stored rewards (`--pain-out 1`); navigator and planner deleted. L3-L5: no frozen-play gain in 30 minutes, climbs in
  about 1.3 percent of Bob-omb visits in training and frozen play alike. --judge-zoom built, never run live.
- **The core problem now, measured (evaluation-only telemetry):** Terra values the Chain Chomp's post, but in about 58 body-hours in
  Bob-omb Battlefield across L3, Q4-pain-trace2 and Q4-pay the agent spent about 30 seconds in total within 300 units of the post and
  landed 0 ground pounds near it (it pounds about 23 times per BoB body-hour elsewhere). Every life heads for the white slope, the
  highest-rated place it has visited. The reward still knows only visited places: exploration toward targets Terra values but the
  agent has not reached is the next thing to solve, then act-level credit for the pounds.
- **Lean side branch (D040, R296-R299):** one recurrent PPO net on tokens (couch/agent/lean.py); kept as a record, not the system.

## What the system is

- One learner (couch/agent/squirrel.py; driver scripts/squirrel.py): world model + actor-critic; actor = imagination +
  self-imitation (0.05) + the 3-s sense credit (0.05, pain over its last 1 s); reward = records of the progress sense, Terra relabels
  of lives born at a restart or a star, a sensed death -1.0, coins and stars from the counters; restarts every 6 game-minutes.
- Senses: progress (Terra reviews, whole game), lives/deaths (HUD reader), coins and stars (reader v2), health (token head,
  Terra-taught, live 86/88 percent R289), danger (state head trained on the agent's own pain).
- The command of record is lab/cards/L3-upgrade.md (q4_pay_learn parent, boot pool runs/lab/Q4-up-boot/pool_rise2, health head
  runs/lab/Q4-health2/20261031-141207/health/health.pt).

## Known holes (next)

1. Exploration toward valued but unvisited targets (above): the post, the mountain path, red coins. 2. Act-level credit: Terra sees
   one frame per about 4 s; a pound or a grab takes under 1 s. 3. The critic cannot see the session's record; lives after a death
   are not relabelled. 4. Imagination is wrong-signed at the frontier, its reward head silent. 5. The fixed 0.75 hold blurs timing.

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (R241), q4_pay_learn (R262), squirrel_practice_castle (R177).
- Runs: Q4-pay runs/lab/Q4-pay/20261031-035531; Q4-pain-trace2 runs/lab/Q4-pain-trace2/20261031-162851; L3-upgrade
  runs/lab/L3-upgrade/20261031-185642; lean side branch runs/lab/L0-fit, L0-hud2, L1-trace, L2-learn.
- Codex weekly meter 58 (cap 80, D031). Disk about 890 GB free.
