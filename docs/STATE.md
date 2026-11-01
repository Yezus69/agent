# State (core, 2026-11-01 11:45 CST): the Aim system is built, traced and read once - valid negative (R323)

- **The owner's mandate (D047):** complete the full system before the next run (thinker directs the hands, ~15 s of prediction and
  credit with search in the loop, imagination scaled, no drift, winning felt more than losing, all GPUs, simple). Done: built
  (scripts/aim.py, couch/agent/aim.py), traced end to end (R321, lab/cards/A2-run.trace.md), first gated run read (R323, D048).
  Design: lab/proposals/2026-11-01-aim-design.md. Handoff: lab/proposals/2026-11-01-session4-handoff.md.
- **R323 (A2-run, VN):** 60 live minutes, 88 body-hours. Frozen from power-on (seeds 9001-9004) the final state reached the frontier
  before a first death in 28/192 (parent habit 55, R314 104), entered the course in 155/192 (parent 182, R314 128), 0 ground pounds
  within 300 u of the post (training or frozen). The habit alone through the same driver reproduced the parent (45/48, 15 frontier),
  so the loss comes from the search: it engaged across scenes at power-on and steered no better than the habit (pursuits closer at
  the end 37% vs 49% for habit stretches).
- **Why (measured offline, R319-R324):** the world model learns place from time inside one life, so a later revisit of the same spot
  is labelled far. It ranks chunks toward its own future at 0.89, but steers toward another life's frame at a rank correlation of
  0.16-0.25 and resolves places across lives to about 600 u (other-life frames under 100 u from a stake frame read cosine 0.72,
  300-600 u read 0.695). Cropping the screen's counters changes nothing (R322); contrasting across lives makes it worse (R324).

## What the Aim system is (20+ tests in couch/tests/test_aim.py)

- Frozen habit q4_pay_learn plays where no target is engaged. World model on fixed DINOv3 tokens (GPU0, learns all run): embedding,
  same-life time-gap head, normalized 12-tick chunk dynamics. Terra names one target frame per review, admitted at or above its own
  75th-percentile life peak. Search in the loop: waypoints over 1,024 landmarks, 1,024 own chunks imagined every 4 ticks, the best
  played exactly. Practice at arrival: in-place own chunks, even over button patterns. Pay: arrival +1 once per life per target on
  its row, Terra relabel, star +50, coin +0.1, death -0.25. Hands (GPU1): AWR on everything executed, act only in their frozen read.
- What works: ~850-950 env steps/s with all three GPUs busy; Terra names the right spot and act ("jump onto the stake and
  ground-pound it"); arrivals pay once on their own row; credit reaches back 100 ticks in the hands' critic; the world model keeps
  improving within lives online (chunk ranking 0.873 -> 0.939); no drift by construction.
- What does not: cross-life place, hence steering, arrival (fires ~1,100 u short) and engagement (fires across scenes); the hands
  alone are not a player yet (25/48 course entries).

## Known holes (next)

1. A place sense that holds across lives, learned without labelling revisits as far (loop closure across own lives, own odometry);
   gate: fine cross-life place AUC and cross-life steering in scripts/aim_fit.py's evaluator (R319 0.766 and 0.216).
2. Until then, engage the search only where its own signal is trustworthy (within the life where the target was seen, or never).
3. Old L-series active-run records need `scripts/lab.py stop` (their results exist).

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (R241), q4_pay_learn (R262), squirrel_practice_castle (R177).
- World model of record: runs/lab/A0-world5/20261101-094431/off/world.pt. Runs: L7-*, L8-*, L9-run, A0-world*, A1-trace*, A2-run.
- Codex meter 71 of 80 until 11-04 19:11. Disk about 580 GB free.
