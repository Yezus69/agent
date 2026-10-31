# Trace of Q4-mem's exact command (Q4-mem-trace3, runs/lab/Q4-mem-trace3/20261031-065211)

The 12-minute instrument run of the personal-best memory from q4_pay_learn, both arms, snapshot cc0748c5, exit 0. Q4-mem runs the same
arms with --minutes 60 and --save-replay at its default (on); its frozen reads come after training (squirrel_watch.py --last 4), as
here. Two earlier traces stalled when a frozen read launched its 48 games beside the running arms (R263, R264); this one ran clean.
Telemetry below is the evaluator's, never the agent's.

## Startup (learn.log, control.log, */repay.json)

- The parent's replay repaid under records: 2,830 payments, 69 deaths written as -1.0 and nothing else.
- The parent's reviewed lives relabelled from its judge.jsonl: 179 inside the replay; 32 more restart-born lives whose start has left
  the replay but whose peak window is inside became memory candidates without a relabel (the parent already paid them on Terra's
  ratings).
- **The seed (learn):** of 211 candidates, the single best-rated - review v018_11_b20, body 20, Terra 52.33, the parent hour's one real
  climb - 6 windows of 64 ticks up to its peak (replay row 741,060) in learn/memory/k00001.npz; the bar for any later admission 52.33.
- **The seed (control):** ratings permuted, scores random; the best-scoring life with at least --mem-min 4 windows (body 27, permuted
  peak 33.5, 6 windows); its bar a random score of 0.9959.

## One example end to end (learn/trace.json, learn/trace.jpg)

1. **Observation and pads.** Body 18 at loop tick 227 in the commute; executed pads mostly stick classes 23, 22 and 15, 36 of 201 with
   a button.
2. **Outcome and pay.** At tick 237 its paid level passed the session's record: the records rule wrote +0.5091 to replay row 766,710
   (slot 7,335), first flag false, previous pad stick 15. No payment of the run was negative except deaths (paid_neg 0.0 in every row
   of both arms).
3. **Update and changed choice.** 223 learner updates later (180,787 -> 181,010) the actor's stick distribution at that stored state had
   moved by total variation 0.046 (class 15 0.755 -> 0.710, class 20 0.166 -> 0.194); buttons up to +0.002; the critic's value -0.091.

## The memory in the learner (learn.jsonl, control learn.jsonl)

memory_starts 0.09375 in every learner log row of both arms (12 and 11 rows): 3 of each 32-sequence batch drawn from the memory's 6
windows, the intended tenth. No reviewed life beat the bar in 12 minutes (memory_lives 0 in both arms) - expected with climbs this
rare; an admission is a strict new best.

## Counts at the end (log.jsonl, s2.jsonl)

| | learn | control |
|---|---|---|
| ticks / learner updates (from 180,787) | 11,214 / 183,456 | 10,671 / 183,202 |
| reviews answered / failed | 72 / 0 | 76 / 0 |
| lives relabelled (after-death skipped) | 64 (8) | 67 (9) |
| deaths, all written as exactly -1.0 | 49 in both arms together | |
| steps per second, minutes 1-12 | 432-544 | 455-652 |

Terra p50 18.3 s; Codex weekly meter 49 percent.

## Model surgery (D038, surgery/*_first.json and *_end.json)

No new idle or broken part in either arm at the first window or the end; the flags are the lineage's known ones (the navigator heads
idle by design, self-imitation most of the actor's update, the reward head silent in imagination, imagination unable to credit
decisions, the sense not paying the frontier - Terra climb 47.2 above the foot 36.6 - which is why reviewed lives are paid on Terra's
ratings), the control's sense at chance by design (0.50 at the end).

## Frozen reads after training (watch/watch.jsonl, seed 9001, 48 bodies x 6 game-minutes, one after the other)

| checkpoint | course before a first death | castle | above 1,600 on the mountain | median highest point | deaths | seconds |
|---|---|---|---|---|---|---|
| learn final | 46 | 46 | 0 | 1,200 | 12 | 172 |
| control final | 42 | 42 | 0 | 1,183 | 13 | 172 |
