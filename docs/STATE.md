# State (core, 2026-11-01 10:15 CST): the Aim system is built and traced; its first gated run A2-run is running

- **The owner's mandate (D047, 07:40):** complete the full system before the next run: the thinker directs the hands, about 15 s of
  prediction and credit with search in the loop, imagination scaled, no drift, winning felt far more than losing, all GPUs, simple.
  Design from the evidence: lab/proposals/2026-11-01-aim-design.md (session 3; handoff lab/proposals/2026-11-01-session3-handoff.md).
- **A2-run (D048, launched 10:12 CST, runs/lab/A2-run/20261101-101231):** 60 live minutes, then surgery and frozen reads on seeds
  9001-9004, a no-practice read, a habit-only read (driver check vs the parent's 46/48) and a hands-only read; scored by
  `scripts/aim_read.py` (evaluation-only telemetry). Read against R314: frozen frontier 104/192, course entries 128/192, 0 pounds.

## What the Aim system is (scripts/aim.py, couch/agent/aim.py, 20 tests in couch/tests/test_aim.py)

- **Habit:** q4_pay_learn frozen (182/192 course entries), plays wherever no target is engaged. Cannot drift or forget.
- **World model** (GPU0, learns all run): on the fixed DINOv3 tokens of the frame and 0.2 s before plus the last two pads -> a
  256-d embedding; a time-gap classifier between two moments (log2 bins to 51 s, trained only on pairs from the same life); chunk
  dynamics predicting the embedding 1.2 s after a 12-tick own chunk, with the gap head also trained on the predictions. Offline
  (R319): time Spearman 0.905, executed chunk beats random library chunks 0.892 (0.856 near the post), place AUC across lives 0.875
  (0.963 by cosine).
- **Thinker:** Terra reviews lives as before (relabel above its 50th-percentile life peak) and names one target frame per review:
  "the spot where the next milestone's move is done". Admitted only at or above its 75th-percentile life peak (the frontier).
- **Search in the loop** (player, GPU2): waypoints over 1,024 remembered landmarks; every 4 ticks all 1,024 remembered own chunks
  are imagined and the one with the smallest predicted gap to the waypoint is played exactly (no random keep). 0.4 ms per decision.
- **Practice:** at arrival the body tries in-place own chunks (evenly over button patterns: same-tick A+Z, jumps, punches) for 15 s.
- **Pay:** arrival +1 once per life per target on its own row; Terra relabel; star +50; coin +0.1; death -0.25; no pain.
- **Hands** (GPU1, learn all run): policy and critic on 4 fixed token frames, advantage-weighted imitation of everything executed,
  practice rows only when they won. They act only in their own frozen read.
- Thresholds (arrival, engagement, practice) are calibrated per target from the agent's own recent moments (nearest 0.3%, 5%, 1%).

## Results this session

- R315-R319 (A0-world..5): the world model, four attempts to pass the offline lines; quasimetric (QRL/IQE) chunk dynamics collapsed
  to the identity (R316); contrasting across lives taught the HUD, not the place (R317, R318); the passing model has no contrast (R319).
- R320 (A1-trace BR): startup out of memory in landmark selection. R321 (A1-trace2 PP): the whole loop ran 15 minutes; one target
  walked end to end to a paid row and a changed choice (lab/cards/A2-run.trace.md); Terra named the stake with the act in its own
  words; 445 ground-pound landings on the course in 22 body-hours, none near the post; the frozen read was hit by a calibration defect
  (fixed in ba471f89 with five review fixes).

## Known holes (next)

1. The parent habit rarely walks to the stake on its own (14.5 s within 300 u in 22 body-hours); frontier targets must engage from
   further away, through the waypoint graph. 2. The hands learn but never act in training; their frozen read says what they learned.
3. Pay is still the old relabel scale; reach pay is the only immediate win. 4. Old L-series runs need `scripts/lab.py stop` records.

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (R241), q4_pay_learn (R262), squirrel_practice_castle (R177).
- World model of record: runs/lab/A0-world5/20261101-094431/off/world.pt. Old squirrel driver kept to read baselines.
- Runs: L7-*, L8-*, L9-run, A0-world*, A1-trace*, A2-run. Codex meter 70 of 80 until 11-04 19:11.
