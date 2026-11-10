---
id: O110-gate
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: A linear reading of 'the body is travelling', fit in closed form from the agent's own pads - a settled frame with the stick still is not travelling, a frame inside a long pushed run in which the place sense changed is - tells true travel from standing and from a first-person look on a held-out arm, so that gating the new-ground pay by it leaves a look-around unpaid
falsifier: on the held-out arm the reading separates true travel from first-person frames at an AUC under 0.85 (telemetry names both, evaluation only), or at the threshold that calls 5 percent of standing frames travelling it calls more than 20 percent of first-person frames travelling, or fewer than 60 percent of truly travelling ones
primary: AUC travelling against standing, travelling against first-person, first-person against standing; the share of travelling, slow-walking and first-person frames it calls travelling at the 5-percent threshold
base_rate: R542 - in the place sense a first-person look reads like 300 units of travel (AUC 0.48-0.50), and the new-ground pay pays it like travel (0.39-0.52 against 0.40-0.50 per tick)
base_rate_source: R542
max_hours: 0.3
codex_budget_pct: 0
p_success: 0.35
stop: the planned end
command: |
  R=/home/yezus/agent/runs/lab/O103-dump/20261110-043217
  SP=/home/yezus/agent/runs/lab/O105-spot/20261110-080154/fit/spot.pt
  mkdir -p $LAB_RUN/fit
  ~/venvs/gpu/bin/python scripts/travel_fit.py $SP $LAB_RUN/fit/travel.pt $R/b09a $R/b09b $R/b33a $R/b09d > $LAB_RUN/fit.log 2>&1
  cat $LAB_RUN/fit.log
---
11-10, owner override D063. Offline on O103-dump's recorded play; no game time, 0 Codex, no telemetry in the fit.

Why. Three pixel pays have been farmed through the first-person look (R539, O108-new at minute 45: C-up 0.17 to 0.38 of
course decisions), and five tries at making the place sense read a look-around as one place closed the hole only half
(R536, R542). This comes at it from the other side: not where the body is, but whether it is going anywhere. The labels
are the agent's own: stick still and settled for half a second is certainly not travelling; a frame with the stick
pushed for 1.2 s either side, across which the place sense moved (cosine under 0.7 over 2.4 s), is called travelling -
some of those are look-arounds, a minority the closed-form fit cannot chase. Features: the frame's pooled token
statistics and their change over 0.3 s. A linear discriminant, nothing iterated.

It runs only with no live run beside it: an earlier scratch version of this script had a broadcasting fault, took all
the free memory beside O108-new and O109-told2 and slowed both to a twentieth for 22 minutes before it was killed.
