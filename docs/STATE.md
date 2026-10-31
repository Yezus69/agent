# State (core, 2026-10-30 20:05): START HERE - this file, lab/proposals/2026-10-30-six-links.md (status at its end), then Q4

- **Now: the owner's six-link checklist governs; no run longer than an hour until links 3-6 pass; no 4.5-hour C2.** Links 1-2
  hold (R243). **Link 3 fails** - a held-out climb is not recognised by the C2 sense (R245), by any representation in the system,
  raw DINOv3 included (R246), or with 30 s of the life's history (R249): a climb against a cliff wall looks like the trench. The
  in-sample sense pays a reviewed climb strongly (5.93 vs 2.72). **Link 4** - payments clean (gross/net 1.06), but at climb states
  imagination drives the actor and favours losing progress (R247), and the world model cannot imagine the climb (R248; --imag-ps
  built, off). Waiting on the owner: link 3's bar (longer memory vs stretch by stretch from reviews). Then link 4's next change,
  then the one-hour run for links 5-6. C2's card (lab/cards/Q4-C2.md) and traces stay as the system under test.
- **The diagnosis (10-30 evening, runs/lab/Q4-diag/, telemetry for evaluation only; proposal file has every number):**
  - The agent parks on a safe dead-end grass slope east of the summit (26 body-h in C1, 0 deaths), not at the path; the spiral
    path starts from the trench on the west, where Mario takes 0.85 hits a minute (deaths/, bob_topdown.jpg).
  - Terra sees the way inside whole-life reviews (climb 47-58, path start 42-44, slope and white ramp 37, trench 32); C1's sense
    copied Terra (within-review 0.87) except at the frontier, rating the climb below the hillside (2.6 vs 3.3) at all 37
    checkpoints: 39 of 58,803 stored pairs held a climb, half the stored pairs were ties, body 24's climb review was evicted.
  - In the world model's state, the climb looks like the trench (cliff walls); every probe fails out of sample (AUC 0.008), the
    raw DINOv3 tokens too. Feature-distance novelty finds the climb (AUC 0.99); the curiosity ensemble does not (0.53).
  - The critic is right about the reward it gets (value 0.06 at the hillside; corr with G 0.80); 88 percent of the actor's update
    is self-imitation; the reward head is silent in imagination (max 0.02); credit reaches about 50-60 s back before course entry.
  - The death forfeit plus gamma: from the hillside a climb must pay 7.4 sense above it to be worth trying; from the route ~0.1.
- **C2's change** (one part: how Terra's reviews train the sense; all off by default, couch/agent/squirrel.py, scripts/squirrel.py):
  --ps-tau 5 --ps-huber 2 (any two anchors of one review, Huber regression on rating difference / 5), --judged-front 32
  --judged-share 0.25 (the learner keeps the 32 reviews whose top-rated frames are newest to its world model beyond the cap, a
  quarter of each sense batch, rescored every 5 min), --judge-review 16 (nearly every life reviewed), --ps-pre 2000; boot pool
  runs/lab/Q4-C2-boot/learn_sel (hard links + r*.npz ratings, scripts/judged_ratings.py). **After the pre-training the sense
  rates the climb above the foot for the first time in the lineage: climb 4.12, slope 3.44, hillside 2.77, foot 2.68, low course
  1.82, castle -2.39 (Terra 50, 43.5, 37, 37.5, 33, 12; rank corr 0.93)** (runs/lab/Q4-diag/c2pre/trace2_learn_ps0.json). With
  sigmoid labels instead it stayed under the foot (R242), as the offline readouts predicted.
- **R241 SP:** C2's frozen copy = q4_c1_learn (C1's final learner.pt, baseline added) on seeds 9001-9004: course 179/192, castle
  179/192, on the mountain above 1,600 2/192 (both real path climbs). C2's exit line: learn at least 9/192 (p 0.031 vs 2).
- **R242 SP (instrument):** the first C2 trace (sigmoid labels, extra top-rated anchors) ran end to end; plumbing sound, sense
  still under the foot (2.37 vs 2.45); frozen course 47, 46 of 48 (no regression).
- **scripts/surgery.py** is the D038 instrument (weights, update size, dead/saturated units, per-term gradients without weight
  changes, verified against the learner's own step at cos >= 0.99999, probe sets by zone, frontier gap, credit in time). Every
  C2 run calls it at about 10 minutes and at the end.
- Next levers if C2 moves the route-to-climb conversion but lives keep parking: the reward rule (forfeit and discount; a session
  high-water mark replayed on C1's logs pays the hillside no less than a climb with C1's sense - ratchet/ratchet.json), memory (the
  state forgets in about a second, so cliff walls alias), and the silent reward head in imagination.
- Codex meter 41 percent (cap 80, D031). Disk 391 GB free before the traces.

## Before tonight (10-30)

- R240 UP (Q4-C1): 3 h from q4_parent - on the mountain above 1,600 0/192 in every arm's last four reads; course 180 vs 156/192
  (p 0.00015); the shuffled-review control lost the walk (course 0). Mid-run u145915 climbed to 2,701 and 2,544, not kept.
- R238/R239: Q4's depth measure and frozen copy (q4_parent 0/192 on the mountain); C1's trace. D036 amended the primary to
  climbs within 5,000 of the summit plateau; D037 launched C1 without the sizing floor; D038 made model surgery a standing rule.
- R237 SP (Q3-review2): Terra reviewing whole lives as the judge - frozen course entries 130/192 vs 78/192 with the pairwise
  judge; its final state is q4_parent. R235 BR (memory), R236 compact review storage, R234 live reviews.
- How to use Terra (the owner, 10-30; R233, R234): a WHOLE LIFE in time order (96 frames on 4 x 3 sheets, frame number and
  seconds), its own milestones, reviewer instructions, high effort, the finer wording; only pairs inside one review (ratings drift
  across reviews; R233 in-course across lives 0.758); inside a life a 1-point difference orders frames right 0.998+.
- R232 SP: the 20-s median payment with death cost 1.0 (course 56 vs 27/192). R231 SP: its offline check (gross/net 4 vs 38).
  R230 BR: a held-best payment paid view spread. R226 PP: the sense-paid learner learned the painting jump (control 1/192).
- D035 deleted 4 of the 13 clean stores (58 percent of the lineage's pretraining rows); --old 0 runs did not use them.
No learned policy has taken a star. No checkpoint is promoted beyond the baselines. Evidence deleted only on owner orders.

## What the system is

- One learner (R177's world model + actor-critic, couch/agent/squirrel.py; driver scripts/squirrel.py), one reward: the change of
  the 20-s median of a progress sense (a head on the world model's state) trained on Terra's whole-life reviews of the agent's own
  lives; a sensed death writes minus the life's positive pay minus 1.0; restarts every 6 game-minutes (H4).
- Evaluation-only tools: scripts/q4.py, ladder.py, keeps.py, surgery.py, judged_ratings.py; runs/lab/Q4-diag/pack (probe pack of
  C1's replay and every judged anchor with features, heads and telemetry tags, README inside).

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (C1 final, R241), squirrel_practice_castle (R177); all in lab/baselines.json.
- C1: runs/lab/Q4-C1/20261030-120852/{learn,control} (weights every 5 min, replays, judged/, frames, telemetry).
