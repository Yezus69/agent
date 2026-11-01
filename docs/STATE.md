# State (core, 2026-10-31 20:30): START HERE - this file, then D040, D041 and result rows R294-R302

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
- **L4-explore (R301):** place novelty + learned keep vs the plain upgrade, 30 min each. Training-time climbing is new and large
  (plain 3,179 ticks above 1,600 in 30 min vs about 25 in earlier 15-min runs; novelty climbed first, then faded), but frozen play
  did not keep it (course 86 vs 93, deaths 29 vs 39, above 1,600 0 vs 11 ticks). Terra's whole-game ratings put the Chain Chomp
  area (42.6) and post (49.5) above the white slope (37.1). **Diagnosis: improvements found in training do not stick** - the actor is
  69 percent self-imitation, which raises choices that beat the critic but never lowers worse ones, so the policy drifts off a
  behaviour once the critic expects it. Fix built: --signed (signed update on real decisions) + --kl-actor (trust region to an
  EMA actor); L5-full (R302) tests it as one change against L4 plain on the same seeds and body-hours.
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
