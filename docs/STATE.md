# State (core, 2026-11-04 11:30): v9 restored the death cost and gave Terra full-resolution checks of the agent's own tries; survival improved, pounds still rare; O10-trace4 (v9.3) running

- **Distance to the bar:** 0 of 120 stars. About 1 pound on the Chain Chomp's post per 30 live minutes (R378-R381), never two
  in one life. Q4 [B1] closes 11-06. Codex meter about 10%.
- **Running:** O10-trace4 (v9.3, 30 live minutes from O10-trace's state), read at about 12:10 by check_read.py, post_read.py,
  window_read.py and the surgery.
- **Odds of a first star in a 10-h run as built: about 10-15%.** Basis: pounds ~2 per live hour, none verified yet, no
  two-pound life; the second pound from the stake top is the move Terra advises (A then Z, stick still) and now a quick
  tempo of it is tried. No 10-h run before a measured rise in pounds per 30 minutes and a two-pound life.

## What the 11-04 afternoon session found in v8 (telemetry for evaluation only)

- The policy did not learn from outcomes: surgery credit to the actions before a pay -0.03 (R380); AWR about 6% of the
  policy's pull, the rest copied a search that agreed with the policy 79% of the time.
- Deaths had been free since v4 (e2bc911f "no death charge"), against the owner's D032: 45.6% of body time on the castle
  grounds, half of it swimming; the 80 lives-unreadable resets per 30 minutes were all game overs left idle 60 s.
- post_read.py measured death distance at the reset position (0,0,0) and showed a false "gate area"; fixed: 279 of 352
  course deaths are within 1,200 u of the post, after Chain Chomp bites (3 of 8 wedges each).
- Each pound sinks the post 65 u; three release the Chomp. Bodies stood on the stake top 24 times in 1.5 h of v8; in R381
  body 11 climbed the ledge, pounded, jumped straight up again and pressed Z 1.3 s late (no second pound).
- At full 320x240 the stake and its height are plain; Terra checks them ("the stake remained up").

## v9 / v9.1-v9.3 (code is the source of truth: couch/agent/one.py, scripts/one.py; tests couch/tests/test_one.py 82 pass)

- --death-cost 1.0 in pay, in the planner (-d x death; the old (1-d) x V preferred dying when V < 0) and repriced into
  resumed replays; game overs restart after 25 s (--stuck 250); --restart-every 60.
- Thinker clip checks: anchors on the agent's own A/B/Z presses near Terra's frontier spot (and on every event-head firing),
  15 frames 0.2 s apart plus one from before, Terra asked which step of its own milestone ladder the try completed (or a
  step toward another star). Verified ladder steps pay 3.0, label the event sense with hard negatives, keep the life in the
  vault and pin the moment after as a frontier goal; the event sense's live pay is provisional (topped up or taken back).
  Every clip is checked (24 a minute; a check takes 4-6 s); clips.jsonl logs them; sheets of verified steps are saved.
- Practice gives 80% of its prior to Terra's advised moves; moves of several presses also come quick (each press 0.3 s
  after the last); Terra's picks for other milestones are waypoints, left on arrival; other practice 30 s.
- The frontier milestone is the furthest step along the chosen star's ladder that 3 of the last 24 reviews name, saved
  across runs (mile_hist.json) and seeded from the source run's reviews (R382, R383: counts of Terra's per-life answers
  flipped to the painting because it names that step for half the lives that die at the stake).

## Record 11-04 afternoon (details in lab/results.jsonl)

| | R380 (v8) | R381 (v9) |
|---|---|---|
| course share of body time | 40.2% | 46.2% (52-58% last third) |
| castle-grounds lives reaching the course | 45.6% | 63.3% |
| drowned | 32.8% | 26.6% |
| deaths in 30 minutes | 437 | 373 |
| credit to actions before a pay (0.3 s / 1 s) | -0.035 / -0.029 | +0.013 / +0.017 |
| pounds on the post | 1 | 1 (not in a checked clip) |

- R382, R383 BR (the milestone vote flips, fixed); in R383's 6 good minutes practice within 300 u of the post was 10.3%
  of in-course practice (R381 2.46%).

## The owner's direction (unchanged)

- 11-02: one complete system learning together by backprop in the run, only DINOv3 frozen, Terra inside.
- 11-03: no staged builds; code not documents; first-star odds over 50% before a long run; judge by gameplay.
- 11-04: solve the core learning problem, not more design docs; no brittle system; independent judgement.

## Repo and data

- runs/core holds what the system loads and the record keeps (baselines hash-verified in lab/baselines.json). Deleting the rest
  of runs/ waits for the owner's override naming the paths. Readers: scripts/check_read.py (Terra's checks vs pounds),
  post_read.py, window_read.py, one_surgery.py.
