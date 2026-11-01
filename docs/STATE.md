# State (core, 2026-11-01 02:10 CST): L7-run (the frontier system's sign-of-life hour) is running; read it with scripts/l7_signs.py

- **11-01 early morning (D046, the owner: stop paying the commute, Terra on the frontier, zoom live, sign of life before long runs):**
  - **R308 (offline, 7 stored arms):** today's session records paid the commute 51 percent and the frontier 2. Records above the
    agent's own 75th-percentile session peak pay the commute 0 and the Chain Chomp's plateau, its post and the mountain 96 percent (post
    paid 152 times its time share against 1.4). Limits found: the progress sense rates the Chomp area only 0.5 units above the lower
    battlefield where Terra rates it +7 points (1.4 units) inside a life; near the Chomp the agent loses 23 wedges per body-minute and
    dies 1.2 times per body-minute there (20 times elsewhere), so the 10-fold pain credit taught avoidance of the post.
  - **The build (94e37dfd, d0274663, 2ea153e4; every part behind a switch, off = bit-identical; 67 tests, 10 injected bug classes):**
    `--pay bar` (records above the q-th percentile of recent session peaks, re-read on the current sense from stored states; nothing
    paid before 16 sessions; startup clears old progress pay, keeps deaths/coins/pain); `--relabel-bar` (Terra's relabel pays every
    reviewed life only above the percentile of recent lives' peak ratings); `--judge-dense` (review frames dense where the life's sense
    was highest, ticks stored), zoom inside that part; `--judge-rubric-fine` (Terra's notebook names each hard step - the gate in 8-10
    milestones, each pound its own); `--judged-front-by peak`; `--focus-front`; `--actor-slow-rate` (the `--kl-actor` reference's lag);
    pays.jsonl logs every live bar payment. scripts/payrule.py (offline pay rules by zone), l7_check.py, l7_signs.py, l7_watchdog.py.
  - **R309 (L7-trace, BR):** the new pay behaved (no commute payment once the bar was set; 75 reviews, 5 zooms, 0 failures) but with
    no positive reward left self-imitation fell to 0 and Adam gave imagination's biases full steps: presses 0.45 to 2.64, the walk to the
    plateau lost in minutes, frozen course entries 29 of 48 vs the parent's 46.
  - **R310 (L7-trace2, PP):** a trust region (KL 1.0 to a slow actor, EMA 0.9999) holds the walk (presses 0.31 to 0.23, frozen course
    44 vs 45), every payment on the frontier; but frontier pay is sparse (4.2 units in 21.6 body-h vs 16 for coins) and, at Terra's
    90th-percentile bar (42.5, above the Chomp area's 39-42), went to two climbing lives - the agent drifted toward the mountain and its
    hillside (plateau share 11 to 4 percent, hillside 9 to 20) and frozen lives near the post fell 15 to 0. Surgery now mirrors the KL.
  - **Running: L7-run** (launched 02:08 CST, lab/cards/L7-run.md, runs/lab/L7-run/20261101-020821): the front arm (R310's command with
    Terra's bar at 75 and death cost 0.5) beside L3's plain arm for 60 live minutes from q4_pay_learn, the watchdog stopping an arm on a
    press runaway, entropy collapse, camera hack or the Codex meter at 78; then both surgeries and frozen reads of the parent and both
    arms at 30 and 60 minutes on seed 9001. Score with `scripts/l7_signs.py runs/lab/L7-run/20261101-020821` - 5 pre-set bars, sign of
    life at 3 or more (frontier = within 1,000 of the post or the mountain's foot/slope/climb).
  - Codex meter 63 of the 80 cap until 11-04 19:11 (two free full-reset credits are the owner's, untouched).
- **11-01 night (D042-D045, R303-R307):** the full build (36f485d2: memory per replay row, senses into the world model, imagination
  charged for pain and stopped at deaths); R305 imagination no longer drifts at the frontier; R306/R307 runs stopped by the owner.
  Owner D043: the verdict is stars, never survival.
- **System map (31 Oct, 68586e07):** docs/SYSTEM.md and docs/system/figures/; owner's page https://claude.ai/artifact/SeP1ttpnSqkVVWm3TgSdrM.
  Stale for the learner since 36f485d2; its numbers describe L3's system.

## What the system is

- One learner (couch/agent/squirrel.py; driver scripts/squirrel.py): world model + actor-critic; actor = imagination +
  self-imitation (0.05) + the 3-s sense credit (0.05) [+ the KL trust region in the front arm]; reward = progress pay (records, or
  records above the bar), Terra relabels, a sensed death (-1.0, front -0.5), coins (0.1) and stars (20) from the counters; restarts
  every 6 game-minutes.
- Senses: progress (Terra reviews), lives/deaths (HUD reader), coins and stars (reader v2), health (token head), danger.
- Commands of record: L3's system = lab/cards/L7-run.md plain arm; the frontier system = its front arm.

## Known holes (next)

1. Frontier pay is sparse and follows Terra's scale, which rates the mountain climb (47) above the Chomp area (39-42): it pulls toward
   the mountain, where lives park on the dead-end hillside (R250, R262, R310). 2. Act-level: no pound on the post and no spiral climb in
   any recent run; a pound needs jump + Z above the stake. 3. The progress sense resolves the course poorly (R308); Terra's relabel
   carries the frontier pay. 4. Imagination is about 0.1 percent of the actor's step. 5. The fixed 0.75 hold blurs timing.

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (R241), q4_pay_learn (R262), squirrel_practice_castle (R177).
- Runs: L7-trace runs/lab/L7-trace/20261101-010951, L7-trace2 runs/lab/L7-trace2/20261101-014132, L7-run (running); Q4-pay
  runs/lab/Q4-pay/20261031-035531; L6-trace runs/lab/L6-trace/20261101-000628; payrule runs/lab/payrule-2026-11-01.
- Disk about 880 GB free.
