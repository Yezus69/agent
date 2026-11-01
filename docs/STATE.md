# State (core, 2026-11-01 08:30 CST): build the full system before the next run (owner); handoff lab/proposals/2026-11-01-session3-handoff.md

- **11-01 07:40 (owner, D047):** the next session completes the full system before any run: the thinker directs the hands, about
  15 s of prediction and credit with search in the loop, imagination scaled, no state drift, an agent that enjoys winning far more
  than losing, all GPUs used, kept simple. He stopped L9-run at 2 h 20 min (STOP file; its reads ran).
- **L9-run (2 h 20 min from L8-run's end state):** frontier reach per course life 0.24 -> 0.62 (p 5e-23), within 300 units of the
  post 0.06 -> 0.36 per course life, seconds per body-hour within 300 units 0.52 (L8 start) -> 3.8; still 0 ground pounds within 300
  units of the post in 290 body-hours (about 11 per body-hour elsewhere), stake top about 8 s in all; Terra's peak ratings flat
  (37.3 -> 37.8, p 0.35); the mountain dropped. **R314 (UP, stopped early):** frozen frontier lives before a first death 104/192
  vs the parent's 55 (p 3e-7, every seed up), but course entries before a first death 128/192 vs 182 and deaths 112 vs 39: the walk
  broke. Drift: the state alone moves choices KL 0.7-1.1 in 140 minutes; imagination moves the actor 0.3 percent (surgery).

- **11-01 early morning (D046, the owner: stop paying the commute, Terra on the frontier, zoom live, sign of life before long runs).**
  What was learned, in order:
  - **R308 (offline):** today's records paid the commute 51 percent, the frontier 2; records above the agent's own typical session peak
    pay the commute 0 and the Chain Chomp's plateau, post and the mountain 96 percent. The progress sense resolves the course poorly;
    near the Chomp the agent loses 23 wedges and dies 1.2 times per body-minute there, so pain counts once and a death 0.5.
  - **R309 (L7-trace, BR) / R310 (L7-trace2, PP):** with no positive reward left the actor ran away; a trust region stopped that, but the
    agent drifted onto the dead-end east hillside.
  - **R311 (L7-run, VN, 1 h):** frontier reach 0.18 to 0.02, the walk lost. **Cause (scripts/drift.py):** the world model's state drifts
    under the actor (choice change on fixed commute windows 0.74, 0.72 of it from the state, 0.02 from the actor); L3's system survives
    because self-imitation on commute pay keeps re-fitting the actor; the trust region made it worse.
  - **R312 (L8-trace, PP):** replay imitation (`--bc`, ca180ff5: imitate own replayed decisions on the current state, no pay) keeps the
    walk (frozen 47/48, 2 deaths); a progress bar at the 50th percentile paid the hillside (the sense rates it near the plateau).
  - **R313 (L8-run, PP, sign of life, 4 of 5 bars):** replay imitation 0.2, no trust region, live bar 75th percentile, Terra's bar 50th:
    frontier reach per course life 0.16 to 0.31 within the hour (p 0.0001), plateau 0.05 to 0.12 of play, hillside 0.02-0.05, commute
    steady, pay 79 percent on the frontier and 0 in the commute, two training lives above 1,600 on the mountain; frozen frontier lives 8,
    14, 16, 12 at 15-60 minutes against the parent's 14 (bar 4 fails), frozen deaths 17 vs 8; no pound on the post. Time within 300 units
    of the stake did not rise (0.74 s per body-hour): the extra visits are to the Chomp's plateau, not the stake.
  - **L9-run** (05:38-08:00 CST, lab/cards/L9-run.md, runs/lab/L9-run/20261101-053858): L8-run's arm continued from its own end state;
    stopped by the owner at 140 live minutes (D047). Score: `scripts/l7_signs.py runs/lab/L9-run/20261101-053858 --frozen final_s9001
    --plain none --l8 1` (pool seeds 9002-9004 from watch_s900x); stake counts `scripts/stake_counts.py <arm> <parts>`.
  - **The build (all behind switches, off = bit-identical, 68 tests):** `--pay bar`, `--relabel-bar`, `--judge-dense`,
    `--judge-rubric-fine`, `--judged-front-by peak`, `--focus-front`, `--actor-slow-rate`, `--bc`; pays.jsonl; surgery mirrors the KL and
    imitation terms; scripts/payrule.py, drift.py, l7_check.py, l7_signs.py, l7_watchdog.py.
  - Codex meter about 65 of the 80 cap until 11-04 19:11 (two free full-reset credits are the owner's, untouched).
- **11-01 night (D042-D045, R303-R307):** the full build (memory per replay row, senses into the world model, imagination charged for
  pain and stopped at deaths); owner D043: the verdict is stars, never survival.
- **System map (31 Oct):** docs/SYSTEM.md; owner's page https://claude.ai/artifact/SeP1ttpnSqkVVWm3TgSdrM. Stale since 36f485d2.

## What the system is

- One learner (couch/agent/squirrel.py; driver scripts/squirrel.py): world model + actor-critic; actor = imagination + self-imitation
  (0.05) + the 3-s sense credit (0.05) [+ replay imitation in the frontier system]; reward = progress pay (records, or records above
  the bar), Terra relabels, a sensed death, coins (0.1) and stars (20); restarts every 6 game-minutes.
- Commands of record: L3's system = lab/cards/L7-run.md plain arm; the frontier system = lab/cards/L8-run.md.

## Known holes (next)

1. The route: frontier-focused pay does not keep lives on the plateau; they drift to the dead-end hillside (R310-R312). 2. The act: no
   pound on the post in about 190 body-hours; the agent stood on the stake for 3.5 s in total and presses jump-then-Z beside it at its
   usual rate - exposure is the bottleneck (0.7 s per body-hour within 300 units). 3. The world model's state drifts fast (KL 0.2-0.7
   per hour on fixed windows); anything that reads it must keep re-fitting. 4. The progress sense cannot separate the hillside from the
   plateau near the median; Terra can.

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (R241), q4_pay_learn (R262), squirrel_practice_castle (R177).
- Runs: L7-trace, L7-trace2, L7-run, L8-trace (runs/lab/L7-*, L8-*); payrule runs/lab/payrule-2026-11-01; Q4-pay; L6-trace.
- Disk about 870 GB free.
