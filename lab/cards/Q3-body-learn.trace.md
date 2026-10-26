# Trace for Q3-body-learn: one thinker step walked end to end (D025)

Instrument run: `runs/lab/Q3-body-trace/20261026-161505/` (card Q3-body-trace, the exact command for 10 minutes, both arms).
Files: `learn/body/{prompts,answers,asks,applied,steps,fades,learn}.jsonl`, `learn/body/decisions.bin`, `learn/trace.bin`,
`trace.json` (scripts/bodytrace.py), `curves.json` (scripts/bodyread.py). No traceback in either arm; 0 failed Terra calls.

## The walked step (learn arm, body 0, step 11)

1. **Observation and ask.** Ask at tick 298 with frames at ticks 150, 200, 250, 298 (`asks.jsonl`). Terra answered in 4.19 s with
   a 3-step plan; step 1 "Swim up to the surface of the moat." (done when "Mario is swimming at the water's surface", 8 s), no hint.
   The answer was held while the running step finished and applied at tick 383 (`applied.jsonl`, fate plan).
2. **Decisions.** Step 11 ran ticks 383-463 and ended by time. Eight decisions, one per second (ticks 390-460), each with 16
   logged candidates, a pick and a propensity: greedy picks of the planner's candidate 0 at 0.7188 (= 0.7 + 0.3/16, eps 0.3) and
   0.5312 (eps 0.5 after the kind had failed), experiments at 0.0188 (= 0.3/16) at ticks 420 (pick 10), 430, 440 and 460.
3. **Executed pad.** The run's own pad trace (`learn/trace.bin`) shows the pads sent at t+1..t+10 equal the logged candidate's
   first 10 pads for all 3,834 decisions of the arm (0 mismatches). The stored copy (`exe` in decisions.bin) was read after the
   1,024-tick pad ring had wrapped (rows mature at 1,200 ticks) and was wrong in this run; it is now captured at 20 ticks and
   tested at the real maturity (test_body.py, first test). The consequence head's numbers from this run are void; reach and
   verdict heads read the logged candidates and were not affected.
4. **Outcome.** Own senses at 10 and 20 ticks (no airborne, no fade during the swim), five reached goals (tokens at 10-50 ticks).
   Terra graded the step on the next ask (tick 507, frames 360/410/460/507, steps 6 and 11 offered): "yes", at_s 5, did "Swam upward
   and reached the water's surface near the castle wall." So at = 507 - 50 = tick 457.
5. **Stored rows.** Credit up to at: the decisions at 390-450 carry y = 1, the one at 460 none; all eight carry the did line's
   embedding (id 49) for relabelling; `c` (the step's do) is id 16. The arm stored 3,834 decisions, 1,448 experiments, 2,702
   labelled (70%).
6. **Update.** Training began at 256 matured rows: first losses C 0.764, R 2.773 (= ln 16), Q 1.386, D 2.773; after 450 steps
   C 0.135 (shuffled copy 0.309), R 1.353 (1.422), Q 0.800 (1.186), D 1.835 (2.012) (`learn.jsonl`).
7. **Changed choice.** For the decision at tick 420 (pick 10) under the step's words: the initial head scores all 16 candidates
   equally (spread 0, argmax 0); the final head ranks the executed candidate first (argmax 10, spread 5.87) (`trace.json`).

## What the 10 minutes measured (both arms, 2.67 body-hours)

- Gate check at stop (1.33 body-h per arm): learn Q AUC 0.533 vs its shuffled copy 0.523 (n 211, 51 done), R 0.490 vs 0.480,
  gate closed; twin 0.626 vs 0.607 (n 168). At this n two heads trained on shuffled labels read 0.52-0.63: the noise floor that
  made the gate also require a bootstrap bound (card).
- Terra: 280 of 334 steps graded in learn (done 18.9%, partly 16.4%), 324 of 363 in the twin (done 23.5%); answer time p50 3.9 s,
  answer age p50 4.0 s; at most 4 calls in flight held about 290 asks a minute back (bodies ask about every 16 s).
- Experiments 37.6% of decisions (eps 0.5 on kinds that failed, which most do). Frame-to-pad p99 at most 25.8 ms (lock-step).
- Points: the meter rose 5 -> 6 in 10 minutes of 16 bodies: about 24 points for the 4-hour card at that rate (1-point
  resolution), inside its 30; the run stops itself at the meter plus 30.
- No telemetry in the agent: couch/agent/body.py and words.py read frames, tokens, the screen HUD reader and Terra only.

## Addendum after R068 (for Q3-body-learn2)

The relaunch runs the same command on code that fixes two learning bugs found by the reviewer (the verdict contrast's weights and
fades counted as arrivals; R068) and five smaller ones. The walked links above are unchanged by the fixes: the first window of
Q3-body-learn2 re-checks the stored executed pads against learn/trace.bin, the weighted share of the greedy candidate, and that
unpaid fades reach Terra for grading.

## Addendum after R069 (for Q3-body-learn3)

Same command and walked links; the heads changed (goal- and words-centred dot products, replay ratio 2, dropout and weight decay)
and every check row now carries held-out losses against chance, so the first window of Q3-body-learn3 re-checks that the reach and
did-line heads sit at or below chance on held-out decisions while their shuffled copies stay at chance.
