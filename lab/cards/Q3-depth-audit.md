---
id: Q3-depth-audit
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: A depth sense learned from the agent's own play alone (a head on R177's world-model state predicting the game time since power-on at which the lineage reached a state like this one, read at its 10th percentile, so about the fastest the agent has got there) orders the game's progress on held-out bodies, and its change per tick, the proposed dense drive, pays forward progress and not water, own camera turns or deaths, where R193-R198's novelty, contingency and learning-progress drives did not.
falsifier: On the 8 held-out bodies of R177's replay (telemetry for scoring only), any one of six rules declared now fails. Order - the median depth rises strictly from the castle grounds to the castle to the painting room to Bob-omb Battlefield (zones with at least 200 held-out rows). Water - the net depth change per tick in water is not above that on dry castle grounds. Camera - the mean absolute depth change on camera-only ticks is not above that on moving ticks. Death - the summed depth change over the 50 ticks after an own death is not positive per death. Progress - the net depth change per tick in the painting room and in Bob-omb Battlefield is above that on the castle grounds. Control - a head trained identically on shuffled elapsed times does not show the order.
primary: The six rule booleans and their numbers in depth_audit.jsonl (phase rules and score), held-out bodies, beside the shuffled-target control.
base_rate_source: R193
base_rate: 0
effect: R193 - the gated never-seen place frontier paid known places about 9 in 10 times and water more than time on this same replay; R198 - learning progress paid water 4.76 vs land 2.74 per 1000 ticks live.
exposure_body_hours_per_arm: 0
p_success: 0.5
codex_budget_pct: 0
max_hours: 0.5
stop: The cap; earlier for a crash.
arms:
  - name: learn
    what: a depth head on R177's frozen world model, trained 3000 updates on 24 of R177's 32 replay bodies (game time since power-on of each remembered tick), scored on the other 8
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177's recorded practice by this lineage, replayed; nothing acts or learns in the game; its world model stays frozen
  - name: control
    what: the same head trained on the same rows with the elapsed times shuffled across rows in each batch
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn
  ~/venvs/gpu/bin/python scripts/depth_audit.py --run .. --ckpt $P/learner.pt --telem-run $P --updates 3000 --device cuda:0
---

**Why.** Every drive computed from appearance (RND, view cells, place novelty, learning progress) was farmed through the
camera or the water within minutes (R182, R193, R197, R198), and the one reward that made a better Mario, +1 at a new scene's
fade, is game-specific and pays nothing inside a course (R177, owner 10-28). Depth is the general form of that reward: how far
into the game this moment is, measured by the agent's own fastest arrivals. It needs no game knowledge, it rises along every
path forward (including inside a level, where no fade happens), and a loop pays nothing because every step back costs what the
step forward paid. This audit decides, before any live run, whether the learned sense is good enough on this lineage's own play
to be the drive. Telemetry joins the replay one tick earlier (frame x[R] shows telemetry R - off - 1, as in lp_geography.py).
