# State (core, 2026-11-01 04:30 CST): L8-run is running (replay imitation, no trust region); score it with scripts/l7_signs.py

- **11-01 early morning (D046, the owner: stop paying the commute, Terra on the frontier, zoom live, sign of life before long runs).**
  What was learned, in order:
  - **R308 (offline):** today's records paid the commute 51 percent, the frontier 2; records above the agent's own typical session peak
    pay the commute 0 and the Chain Chomp's plateau, post and the mountain 96 percent. The progress sense resolves the course poorly
    (Chomp area +0.5 units over the lower battlefield, Terra +1.4); near the Chomp the agent loses 23 wedges and dies 1.2 times per
    body-minute there, so the 10-fold pain credit taught avoidance of the post.
  - **R309 (L7-trace, BR):** with no positive reward left, self-imitation fell to 0 and imagination's biases ran the actor away.
  - **R310 (L7-trace2, PP):** a trust region (KL to a slow actor) stopped the runaway; frontier pay was frontier-only but sparse, and the
    agent drifted onto the dead-end east hillside.
  - **R311 (L7-run, VN, 1 hour):** no sign of life (1 of 5 bars): frontier reach per course life 0.18 to 0.02, commute 0.26 to 0.46 of
    play, frozen course 33/48 vs the parent's 46. **Cause, measured with scripts/drift.py:** the world model's state drifts under the
    actor - on the same windows the parent's choices and the child's differ by KL 0.74 on the commute, 0.72 of it from the state alone,
    0.02 from the actor. L3's plain arm survives the same drift because its actor re-fits through self-imitation on commute pay (actor
    change 0.24 cancels part of a 0.19 state drift). The trust region made it worse: it held the actor still while its inputs moved.
  - **R312 (L8-trace, PP, 20 min):** replay imitation (`--bc`, commit ca180ff5: the actor imitates its own replayed fresh decisions on
    the current state, no pay) keeps the walk - commute 0.31 to 0.23 of play, frozen course 47/48 with 2 deaths (parent 46, 8) - but not
    the route: hillside 0.10 to 0.26, frozen lives near the post 1 vs 12. The progress bar at the 50th percentile paid the hillside (the
    sense rates it 2.0 vs the plateau 2.5); Terra separates them (+7 vs -1).
  - **Running: L8-run** (launched 04:19 CST, lab/cards/L8-run.md, runs/lab/L8-run/20261101-041921): one arm, 60 live minutes from
    q4_pay_learn, replay imitation 0.2 and no trust region, the live progress bar at the 75th percentile, Terra's relabel bar at the 50th,
    Terra's fine notebook, dense reviews, zoom 2, pain counted once, a death 0.5; frozen reads of the parent and the 15/30/45/60-minute
    checkpoints on seed 9001. Score: `scripts/l7_signs.py runs/lab/L8-run/20261101-041921 --frozen front60_s9001 --plain none`.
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
