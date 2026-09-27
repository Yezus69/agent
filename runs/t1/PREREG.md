# runs/t1 pre-registration (written 2026-09-27 19:10 before any training)
See docs/STATE.md section "2026-09-27 night: the general loop" for the design. Fixed here before the runs:
- Parent: runs/s1/r5a/policy.pt. Arms: REAL (own coin increments) GPU 1, CONTROL (coin increments of env i+1 mod n, everything else real) GPU 2; 24 lock-step envs, 8 shards, 4,500-tick episodes, 75 min, seeds 11001 (REAL) and 11002 (CONTROL), lr 1e-4, beta_off 1.0.
- Reward: +1 per coin increment (cap 5 per tick), +50 star increment, -20 life decrement (ends credit), +5 course entry. Course = reader says the coin counter is shown, 3 ticks on / 10 ticks off.
- Reader gate before training: held-out accuracy >= 97% on the coin ones digit and >= 95% on course presence; 40 read frames looked at.
- Kill during training: at 40 min REAL coin increments per course-minute <= CONTROL's; or course entries per 15-min window < half the first window.
- Frozen evaluation: seed 9300, 72 x 4,500 ticks, 32 envs, same command as runs/s1/eval.sh without --quest; arms r5a (existing runs/s1/ev/r5a), REAL, CONTROL.
- Primary: REAL coins per course visit (reader max per visit, visits from telemetry level 9) >= 2x r5a, episode-bootstrap 95% CI of the mean difference excluding 0 against r5a and against CONTROL.
- Secondary: course entries >= 80% of r5a; deaths <= 1.5x r5a; stars counted; contact sheets of 40 reader frames and 20 pickups per arm looked at.
- Odds stated: 60% primary; 5% star.

Amendment 2026-09-27 20:30 (before any training): the labels carry ~8% noise on coin-counter presence (Luna reads the power meter in the castle moat as a coin counter; 8 of 20 held-out disagreements were label errors), so a held-out accuracy of 97% against the labels is unreachable. Gate replaced by: on 40 random frames of runs/s1/ev/r5a, the reader's coin value and course presence are right by eye on >= 38. Baseline measured before training (Luna reads the visit-end frames of runs/s1/ev/r5a): 55 course visits, 1.4 coins per visit, median 1, max 6, 0 stars. The frozen evaluation is scored by Luna the same way (scripts/hud.py score), never by the student. Reader v3: pixels of the whole frame, one glyph classifier shared by all counters with a learned attention map per digit slot, digits left-aligned.
