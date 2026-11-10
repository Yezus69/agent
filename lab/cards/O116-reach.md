---
id: O116-reach
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: A comparator fit on the agent's own play to tell two frames within two seconds of each other from two frames far apart in one life - by matching the frames' tokens to each other wherever they lie on the screen, not by one pooled reading per frame - calls a camera turn, a zoom and a first-person look the same place, calls ground over 1,500 units away another place, and knows the same spot in another life
falsifier: on the held-out arm (true positions, for evaluation only) under 0.9 of stood-still pairs with a camera press or a look into first person called the same place; or over 0.1 of pairs more than 1,500 units apart called the same; or under 0.8 of pairs within 150 units in different lives called the same; or a loss that does not fall, a dead layer
primary: share called the same place by true distance across lives, near-far AUC, and by what happened within two seconds (stood with a camera press, into first person, within first person, walked 100-300 and 300-700); the same spot 3-60 s later; per-layer gradient and weight norms
base_rate: R542 - the place sense, near-far AUC 0.98, a first-person look read like 300 units of travel (cosine 0.70-0.77 against 0.72-0.76), camera press against travel 0.94
base_rate_source: R542
max_hours: 0.5
codex_budget_pct: 0
p_success: 0.4
stop: the planned end; a crash
command: |
  D=/home/yezus/agent/runs/lab/O103-dump/20261110-043217
  ~/venvs/gpu/bin/python scripts/reach_fit.py --train $D/b09a $D/b09b $D/b33a --test $D/b09d --out $LAB_RUN/fit --steps 3000 --device cuda:2
---
11-10, owner override D063. Offline, from the frozen recording (O103-dump); no telemetry in the fit, true positions only
to read it on the held-out arm. Runs on the PRO 5000 beside the last hour of O114-cells and O115-nocam: tokens go
chunk by chunk onto the GPU, nothing large in RAM.

Why this form. Every place sense so far was one reading per frame compared by cosine, and one frame cannot say that a
look at the sky and a look at the ground are one place. What can is a rule on pairs: two frames are one place when one
can be reached from the other within two seconds by any pad at all (Savinov et al. 2018, reachability). A camera turn, a
zoom and a first-person look are all within two seconds of the frame before, so the agent's own play labels them as one
place without knowing which buttons are the camera. The comparator matches each salient token of one frame to its best
match in the other (so a turned or zoomed view of the same things still matches) and a small head reads the match.

What it would feed: the count-based place pay (--pay-nodes), where a place is a node and a view is a new node only when
no node is reachable from it. Not used in any run until this read and a read on O112-plain's camera-farming play pass.
