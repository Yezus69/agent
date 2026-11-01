# State (core, 2026-10-31 20:30): START HERE - this file, then D040, D041 and result rows R294-R302

- **System map (31 Oct, 68586e07):** docs/SYSTEM.md (code map with line numbers, every pay signal and loss, the measured pull,
  priors, compute, lineage) with one figure per section in docs/system/figures/; owner's page https://claude.ai/artifact/SeP1ttpnSqkVVWm3TgSdrM.

- **Owner 10-31 evening (D040, corrected by D041):** build on the Q4 system, not a replacement; simpler; every sense on; Terra's priors
  used for the whole game so the complete system keeps improving toward all 120 stars. No long run unless it can plausibly get a star.
- **Done in place (commits 14711d3, 65cb9e4):**
  - **Terra on the whole game** (`--judge-game 1`): Terra writes its own list of the stars open at the body's star count, once per
    count, into the thinker's notebook `<run>/rubrics/stars<k>.json`; every life is rated 0-100 toward whichever listed star Mario is
    nearest to. At 0 stars its list is King Bob-omb, Behind Chain Chomp's Gate (pound the post 3 times), 8 red coins, 100 coins
    (runs/lab/L3-upgrade/.../up/rubrics/stars0.json). The old rubric paid only the summit route.
  - **Coin and star counters are senses that pay** (`--reader`, +0.1 per new coin per visit, +20 per new star per save), in their own
    replay column `cnt` that Terra's relabel and the repay keep. A star ends the life and resets the session's records high.
  - **Pain on, kept out of stored rewards** (`--pain-out 1`): pain lives in the `pain` column, read only by the 1-s decision credit
    (x10) and the danger head - R294's harm entered through pain in the stored rewards.
  - **Simpler:** the idle map navigator and the imagined-futures planner are deleted (-211 lines); old checkpoints load.
  - Tests: couch/tests/test_squirrel.py 40 pass, 5 new ones fail if their bug returns (relabel erasing coin/star pay, pain in returns,
    counter flicker paid, pain missing from the credit, repay dropping counters).
- **Counter reader v2** (runs/lab/L0-hud2/20261031-182235/fit/reader.pt, R297): the old labeller confused 1/7 and 2/3; cleaned with
  glyph templates; synthetic multi-digit counts from the game's own glyphs; coins 96.6 percent exact, real 10-15 read without training.
- **L3-upgrade (R300):** clean 15 live minutes; frozen course 94 vs 91 of 96, faster in, deaths 44 vs 17 (lower battlefield).
- **L4-explore (R301) and L5-full (R302):** place novelty + learned keep (L4), and a signed actor update with a trust region (L5),
  each beside the plain upgrade for the same body-hours: no frozen-play gain in 30 minutes (course 86-93 of 96, deaths 29-39 vs the
  parent's 17, above 1,600 0-11 ticks). CORRECTION: the training-time "climbing" counted in ticks per hour was 4 of about 300 BoB
  visits per run (1.3 percent), the same rate as frozen reads - a few bodies staying high, not a policy change. Terra's whole-game
  ratings do place the Chain Chomp area (42.6) and post (49.5) above the white slope (37.1).
- **What is left (honest):** the reward now points at every star and every sense is on, but this learner does not measurably improve
  play within 30 minutes under any of today's actor changes; R237's gains took hours. The year question turns on whether the complete
  system improves over hours - untested. Climbs happen in about 1 percent of visits; the post is never visited.
- **Built, not yet run live:** --judge-zoom (Terra re-rates the stretch where a whole-life rating rose most at about 3 fps; act-level
  pairs for the progress sense). Terra's budget: about 3 percent of the weekly cap per arm-hour at 20 reviews per 2 min, so a run that
  never stops must review about 1/6 as much (about 3 per round).
- **The core problem now, measured (evaluation-only telemetry):** Terra values the Chain Chomp's post, but in about 58 body-hours in
  Bob-omb Battlefield across L3, Q4-pain-trace2 and Q4-pay the agent spent about 30 seconds in total within 300 units of the post and
  landed 0 ground pounds near it (it pounds about 23 times per BoB body-hour elsewhere). Every life heads for the white slope, the
  highest-rated place it has visited. The reward still knows only visited places: exploration toward targets Terra values but the
  agent has not reached is the next thing to solve, then act-level credit for the pounds.
- **Lean side branch (D040, R296-R299, couch/agent/lean.py, scripts/lean*.py):** one recurrent PPO net on tokens. Kept as a record:
  PPO without an anchor forgot the castle walk in 15 minutes (course 43/48 -> 0/48); with a KL anchor no collapse but no gain. Its
  temporal-contrastive place sense (runs/lab/L0-fit/20261031-180224/fit/place.pt) orders frames by time apart and did not pay
  camera turns - a candidate exploration sense for the system above.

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
