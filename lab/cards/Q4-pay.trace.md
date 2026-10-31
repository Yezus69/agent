# Trace of Q4-pay's exact command (Q4-pay-trace, runs/lab/Q4-pay-trace/20261031-033621)

The 12-minute instrument run of the pay-rule change from q4_c1_learn, both arms, snapshot 1bedf76e, exit 0. Q4-pay runs the same
command with --minutes 60. Telemetry below is the watcher's and the evaluator's, never the agent's.

## Startup (learn.log, control.log, */repay.json)

- C1's replay (28,125 ticks x 32 bodies) repaid under records: 4,066 payments, 54 deaths written as -1.0 and nothing else, old
  pay +2,293.3 / -340.7 -> 2,096.2.
- C1's reviewed lives relabelled from C1's judge.jsonl: 85 restart-born lives (11 after-death lives skipped, 605 outside the
  replay window), their pay 661.3 -> 598.2 on Terra's own ratings; the control, on ratings permuted within each review,
  661.3 -> 153.6.
- The sense is C1's, unchanged; C1's 961 judged chunks hard-linked as its pool (cap 200 newest reviews, as in C1).

## One example end to end (learn/trace.json, learn/trace.jpg, looked at)

1. **Observation and pads.** Body 31 at loop tick 215, about 20 s into a life that began at a game restart, in the castle walking
   toward a wooden door on a red carpet (trace.jpg); executed pads stick classes 21 and 22, a B press at the end, held at 0.75.
2. **Outcome and pay.** At tick 225 the 20-s median of its progress sense passed the session's record: the records rule wrote
   +0.5054 to replay row 708,895 (slot 5,770), first flag false, previous pad stick 20. No payment of the run was negative except
   deaths (log.jsonl paid_neg 0.0 in every row of both arms).
3. **Update and changed choice.** 225 learner updates later (167,257 -> 167,482) the actor's stick distribution at that stored
   state had moved by total variation 0.172 (class 22 0.510 -> 0.339, 21 0.329 -> 0.435, 20 0.146 -> 0.212); buttons within
   0.0001; the critic's value -0.013.

## Terra's pay replaces the sense's on a reviewed life (learn/judge.jsonl)

- Review v000_00_b12: body 12, life 1 (ticks 0-3,590, began at a restart), 96 of 96 frames answered. Terra's ratings, every 12th
  frame: 0, 4.5, 13.5, 28, 28, 36, 35.5, 35. The life's real-time sense pay 9.69 was removed and rewritten as 29 records payments
  on Terra's 3-frame-smoothed ratings, 7.53 in all, peak 38.3 at frame 70.
- The control's v000_00_b19: ratings permuted within the review, its pay 5.60 -> 0.00 (the permuted series peaks at its start).

## Deaths cost a death (learn/lives.jsonl)

Every death in both arms was written as exactly -1.0 (learn 23, control 27) and the life kept its pay: body 28 earned 7.24 and
died at tick 1,989 (net +6.24; under C1's rule -1.0), body 9 earned 7.70 and died (net +6.70).

## Counts at the end (log.jsonl, s2.jsonl, telem; telemetry for evaluation only)

| | learn | control |
|---|---|---|
| learner updates (from 167,257) | 169,729 | 169,721 |
| reviews answered / failed / tool items | 77 / 0 / 0 | 79 / 0 / 0 |
| lives relabelled (after-death skipped) | 67 (10) | 70 (9) |
| relabelled pay, sense -> Terra | 499.1 -> 440.6 | 107.9 -> 133.5 |
| deaths per body-hour (C1 1.85) | 2.29 | 2.57 |
| trail-start entries per body-hour in training (C1 0.52) | 0.70 | 1.14 |
| share of course time on the east hillside | 0.229 | 0.185 |

Terra p50 17.9 s; Codex weekly meter 44 -> 44 percent.

## Model surgery (D038, surgery/*_first.json and *_end.json)

Both arms at the first window and the end: no new idle or broken part. The flags are the lineage's known ones - the navigator heads
idle by design, the reward head silent in imagination, self-imitation 0.81-0.88 of the actor's update, imagination unable to credit
decisions before payments, and the sense not paying the frontier (Terra climb 50.3 and slope 43.5 above the foot 36.6, the sense
2.0-2.7 below 3.3-3.4) - the reason reviewed lives are now paid on Terra's ratings instead. The learn sense fits Terra's held-out
review pairs at 0.965 (rank correlation 0.92); the control's falls to chance by design (0.51 at the end, rank correlation -0.01).

## Frozen reads (watch/watch.jsonl, seed 9001, 48 bodies x 6 game-minutes)

| checkpoint | course before a first death | castle | above 1,600 on the mountain | median highest point | deaths |
|---|---|---|---|---|---|
| learn u168412 | 44 | 44 | 0 | 1,021 | 11 |
| learn u169537 | 47 | 47 | 0 | 1,167 | 13 |
| control u168399 | 47 | 47 | 0 | 854 | 13 |
| control u169523 | 47 | 47 | 0 | 1,105 | 9 |

No regression at 12 minutes (the frozen copy: course and castle 179 of 192, about 45 of 48).
