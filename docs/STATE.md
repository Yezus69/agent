# State (core, 2026-10-30 16:40): START HERE - this file, then lab/proposals/2026-10-30-next-session-handoff.md, then Q4

- **R240 UP (Q4-C1, runs/lab/Q4-C1/20261030-120852): Q4's primary did not move** - above y 1,600 on the mountain in the last four
  reads 0/192 learn, 0/192 control, 0/192 frozen. Mid-run u145915 climbed the spiral path to 2,701 and 2,544 (record), final
  policy stops at the mountain's foot (1,419). Moved: course 180 vs frozen 156/192 (p 0.00015), within 5,000 of the summit 79 vs 41;
  shuffled-review control collapsed to 0 course entries. **The climb is not paid** (sheets/paid_check.py, training lives): 4 of
  1,740 climbed the mountain, paid median 6.2 vs 8.3 for the 815 that stopped at its foot; the sense at a climb's top is at or below
  the foot (3.65 vs 3.60, 3.21 vs 3.54, 2.10 vs 2.93, 4.90 vs 6.02). Terra ordered both reviewed climbs above the foot (42 -> 60,
  42 -> 44), but only 2 of 701 reviews held a climb. Even 70 min in the pool did not lift it (sheets/sense_climb.py: climb vs foot
  1.8 vs 2.4 and 3.0 vs 3.0 at the end, whole-life order 0.68 -> 0.85): a few dozen frontier labels among ~12,800 cannot move it.
- R237 SP (Q3-review2, runs/lab/Q3-review2/20261030-095014): with Terra reviewing whole lives as the judge, the
  learner (from R232's state, 60 min) entered the course before a first death in 130/192 frozen lives over its last four reads
  (26, 31, 33, 40 of 48 - best in the record) vs 78/192 with the pairwise judge (p < 1e-6); training course entries per block
  18 -> 44 vs 22 -> 27; course visits nearer the summit (median 8,903 vs 9,124, CI above 0). Its final state is q4_parent:
  runs/lab/Q3-review2/20261030-095014/rev/learner.pt (+ learner_replay.npz, judged/, rubric). One seed per arm.
  R235 BR: the first try OOM'd (78 MB per review); reviews now store 24 anchor frames (14 MB), pool capped at 200 reviews.
- **D035 deleted 4 of the 13 clean stores** (runs/s4/full, n1, gbN, gbR: 427,762 of 732,115 rows, 58%) listed in
  runs/s5/learner/CLEAN_STORES.json - R177's practice and the lineage's pretraining used them; --old 0 runs (R226-R240) did not.
- How to use Terra (the owner, 10-30; R233, R234): show it a WHOLE LIFE in time order (96 frames on 4 x 3 sheets, frame number
  and seconds on each), its own milestones toward the star (written once from the brief), reviewer base instructions (not the
  Codex coding prompt), high effort, the finer wording (same spot same number, nearer the way on higher, one decimal); use only
  pairs inside one review (ratings drift across reviews; R233 failed in-course across lives 0.758). Inside a life a difference
  above 1 point orders frames right 0.998+. Two short clips per call (R228) was a harness failure: 25-69 reasoning tokens,
  "equal" bias, about 117 image tokens per frame. scripts/terra_review.py is the offline harness; Thinker(review=...) the live one.
- R232 SP (Q3-upgrade, runs/lab/Q3-upgrade/20261030-060900): from R226's state, 60 min, the 20-s median payment with death cost
  1.0 entered the course before a first death in 56/192 frozen lives (last four reads) vs 27/192 for R226's rules (p 0.0002);
  training course entries per block 8 -> 21 vs 16 -> 9. Caveats: castle 79/192 vs R226's 110; post approach unchanged (1,122).
  State: runs/lab/Q3-upgrade/20261030-060900/up/learner.pt (+ learner_replay.npz, judged/). D032 item 3 is met.
## This session (10-30, the D032 brief)

- Diagnosis of R226 from its own logs (evaluation only): the reward was about 95 percent flicker (+10,451 / -9,917 over its last
  20 min, the shuffled control as much); while learning the jump the walk slowed (power-on to castle 78 -> 113 s, painting room
  152 -> 233 s; control flat), so lives reach the course at about 275 s of 360; unpaid steps: lobby -> painting room +0.28, in-course
  sense unrelated to the post (rank corr -0.04). Deaths were NOT elevated: R226's 29 of 192 is 7.25 per read vs R220's 7 of 48;
  training deaths per episode fell 0.42 -> 0.15 (the brief's "29 vs 7" compared four reads with one).
- R228 VN (Q3-terra-history): with 30 s of history Terra missed lobby < painting room 0.81 (bar 0.85), within-life 0.58 (0.80),
  order 0.898 (0.90); passed in-course 0.875, hub 1.00, same-progress 0.016. On the same pairs the R226 judge scored lobby 0.59.
  Misses are abstentions: committed answers right 65/68 (lobby), 46/47 (within-life). Per D032 nothing was built around it.
- R229 NR (first upgrade trace stopped: clearing the replay's rewards means a cold start) -> --repay rewrites a resumed replay's
  rewards under the new rule from its own stored payments.
- R230 BR: paying only a new best held level pays a zone's view spread (grounds-only lives 3.96 vs castle lives 4.14) - replaced.
- R231 SP (Q3-upgrade-trace3): the paid level is the 20-s median of the smoothed sense, its change paid up and down (--ps-median
  200): gross payments 8x below R226's, grounds-only lives 0.56, castle 2.33, painting room 3.45, course 8.12; death writes exact.
  Offline on R226's logged lives: R226 rule 1.02/3.24/3.70/7.94 (grounds/castle/room/course), gross/net 38; median 20 s
  0.08/2.70/3.07/7.61, gross/net 4.
- Fixed: Replay.window no longer wraps into unwritten rows on a fresh replay (a flaky plumbing test exposed it).
- R233 PP (Q3-terra-review): whole-life review on R228's own pairs - lobby 37/37 (R228 0.81, clock 0.57), within-life 0.944 (R228
  0.58, clock 0.694, every backward pair right), hub 1.0, same 0.094, repeat 0.949; failed in-course across lives 0.758 (bar 0.85).
  Audit (workflow): dev numbers were inflated by time order and outcome-picked lives - only the held-out test counts.
- R234 SP (Q3-review-trace): live reviews end to end, 17 reviews -> 1,088 pairs in 9 min, no tool items (s2 now logs them).
- R236 SP (Q3-review-trace2): compact review storage. R237 above.

## Before this session

- R226 PP (Q3-onelearner, runs/lab/Q3-onelearner/20261030-002356): the bar was not met - frozen course entries before a first
  death, last four reads 26 of 192 (bar 48; reads 2, 4, 12, 8), castle 110 (line 116) - but the learner trained by Terra's
  progress sense learned the painting jump where the shuffled control did not: control 1 of 192, R177 5 of 192; training entries
  per painting-room visit 16.6 vs 0.6 percent, rising per block 0 -> 11-16. Minute-85 read 12 of 48 looked at: lives walk from
  power-on to the painting, jump, pass the select screen, play in the course. Deaths 29 of 192 (7.25 per read; R220 7 of 48). Closest to the Chain Chomp's post: frozen 1,122, training 713. Final sense: course above painting room
  0.947, landing area above painting room 0.971, painting room above castle 0.666; control's sense at chance.
- R227 NR: the continuation was not run. The learn arm's training curve had flattened (course entries 11-16 per 6000-tick block
  over the last 30 min; painting-room arrivals about 30 per block from start to end); the learner learned the paid step (the jump,
  about 5 -> 40 percent of painting-room visits) but nothing pays the walk from the lobby to the painting room (sense 0.67; Terra
  itself 23/34, 24/34) and an early death costs nothing (forfeit rule).
- Codex meter 36 percent (cap 80, D031). Results before R238 are instruments (Q3 was never ratified), not B1 passes.
No learned policy has taken a star. No checkpoint is promoted. Evidence was deleted only on the owner's orders (D029, D035).

## What the system is now

- One learner (R177's world model + actor, couch/agent/squirrel.py; driver scripts/squirrel.py), one reward: the change of a
  progress sense (a 128-unit head on the world model's state) trained on Terra's pair judgements of the agent's own frames
  (couch/agent/judge.py; bootstrap runs/lab/Q3-onelearner-boot; live re-judging of the moments paid most beside random ones).
  Payment: R226 = the 1-s smoothed sense, up and down, steps of 0.5; Q3-upgrade's up arm = its 20-s median, plus a death cost.
- Evaluation-only tools: scripts/q4.py, keeps.py (K1/K2), supply.py, reads.py, frames.py, terra_pairs.py, progress_sheet.py.

## Retained states

- Best baseline R177: runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt (squirrel_practice_castle).
- 10-29 runs (weights, replays, goal memories, telemetry, thinker sheets): runs/lab/Q3-practice*/, Q3-wander/, Q3-chooser*/,
  Q3-capture*/, Q3-onelearner-check/, Q3-terra-judge/.
