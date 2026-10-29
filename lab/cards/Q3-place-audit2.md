---
id: Q3-place-audit2
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: With habituation by exposure time instead of by session count (a place's pay falls as 1/sqrt(1 + ticks any body has spent there / 10)), and the place sense also pretrained on the lineage's own earlier practice (R176, which holds its camera turns), the place drive replayed over the last 25 minutes of R177's practice pays the frontier more than the familiar grounds and is not drawn to water or camera turns, while it still pays genuinely new places.
falsifier: Any of R179's four declared rules fails on the evaluator's telemetry of the replayed rows, unchanged. Water - the share of pay earned in water exceeds the share of time spent in water. Camera - the share of pays with a camera press in the 10 ticks before exceeds 1.25 times that share of ticks. Place - the share of pays within 3 s of the evaluator's entry into a 400-unit cell new to the session exceeds the base rate of such ticks by less than 0.10, or under 30 percent of those entries get a pay within 3 s. Frontier - in the second half, pay per tick in the painting room, Bob-omb Battlefield and the lawn is under 3 times that on the castle grounds.
primary: The four rule numbers in audit.jsonl (phase audit), from evaluator telemetry matched to replay rows and never given to the agent; beside them, reported and not tested, Bob-omb Battlefield's own pay per tick over the grounds', the held-out store place quality, and R177's own scene pays by zone.
base_rate_source: R179
base_rate: 0
effect: R179 - the session-count drive paid the painting room and BoB 0.68 times the grounds per tick, water 27 percent of pay on 22 percent of time, 27 percent of pays after camera presses on 21 percent of ticks.
exposure_body_hours_per_arm: 0
p_success: 0.45
codex_budget_pct: 0
max_hours: 0.5
stop: The cap; earlier for a crash.
arms:
  - name: learn
    what: the place sense (Place, temporal InfoNCE, positives 1-20 ticks apart in one life, temperature 0.1, 32-d unit vectors) pretrained 3000 updates, half of each batch from the 13 clean stores (held-out bodies excluded) and half from R176's practice replay (Q3-squirrel-practice4 learn, the same lineage before R177); radius = the 75th percentile of the distance between frames 10 ticks apart (its own statistic); the drive unit 0.1, floor 0.05, habit 10 ticks of exposure, as in the live loop
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177's recorded practice by this lineage (Q3-squirrel-practice5 learn) replayed, not seen in pretraining; nothing acts or learns in the game
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn
  O=/home/yezus/agent/runs/lab/Q3-squirrel-practice4/20261028-143348/learn/learner_replay.npz
  ~/venvs/gpu/bin/python scripts/novelty_audit.py --run .. --labels $L --replay $P/learner_replay.npz --telem-run $P --own $O --updates 3000 --floor 0.05 --habit 10 --cap 65536 --device cuda:2
---

**Why.** R179: counting sessions per place left a large, often visited area (the castle grounds) split into thousands of small
places each reached by few sessions, so it never became boring and out-paid the frontier. Habituation in animals scales with
exposure, and count-based exploration counts visits per time step, not per episode: a place where bodies spend minutes should
stop paying, a place passed once should still pay. The old stores hold almost no camera-only turns, so the place sense never
learned that a camera turn is the same place; the lineage's own earlier practice does. The rules are R179's, unchanged.
