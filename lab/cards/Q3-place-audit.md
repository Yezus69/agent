---
id: Q3-place-audit
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: A place sense learned from the agent's own stored play (frames within 2 s of each other in one life are the same place, no labels) gives a drive that pays a body for reaching a place it has not reached this session, habituated across sessions, which pays progress rather than camera turns or the moat; replayed over the last 25 minutes of R177's practice (32 bodies, about 250 sessions) it pays genuinely new places, not water or camera turns, and in the second half pays the painting room and Bob-omb Battlefield at least 3 times as much per tick as the castle grounds.
falsifier: Any declared rule fails on the evaluator's telemetry of the replayed rows. Water - the share of pay earned in water exceeds the share of time spent in water. Camera - the share of pays with a camera press in the 10 ticks before exceeds 1.25 times that share of ticks. Place - the share of pays within 3 s of the evaluator's entry into a 400-unit cell new to the session exceeds the base rate of such ticks by less than 0.10, or under 30 percent of those entries get a pay within 3 s. Frontier - in the second half, pay per tick in the painting room, Bob-omb Battlefield and the lawn is under 3 times that on the castle grounds.
primary: The four rule numbers in audit.jsonl (phase audit), from evaluator telemetry matched to replay rows and never given to the agent; beside them the held-out store place quality (share of frame pairs within the radius by lag, share of random pairs within it, camera-only versus moving displacement) and R177's own scene pays by zone.
base_rate_source: R177
base_rate: 0
effect: R177 - of 2,123 scene pays in practice, 1,705 went to the castle, courtyard and lobby; the lineage spends about 38 percent of its grounds time in the moat.
exposure_body_hours_per_arm: 0
p_success: 0.5
codex_budget_pct: 0
max_hours: 0.5
stop: The cap; earlier for a crash.
arms:
  - name: learn
    what: the place sense (couch/agent/squirrel.py Place, temporal InfoNCE, positives 1-20 ticks apart in one life, temperature 0.1, 32-d unit vectors), pretrained 3000 updates on the 13 clean stores with held-out bodies excluded; radius = the 75th percentile of the distance between frames 10 ticks apart (its own statistic); the drive (Novelty) unit 0.1, floor 0.1, habit 4, as in the live loop
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177's recorded practice by this lineage (Q3-squirrel-practice5 learn) replayed; nothing acts or learns in the game
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn
  ~/venvs/gpu/bin/python scripts/novelty_audit.py --run .. --labels $L --replay $P/learner_replay.npz --telem-run $P --updates 3000 --device cuda:2
---

**Why.** The owner judged the scene-fade drive brittle (10-28): it pays only at fades, so nothing pays inside a course, and it
was farmed between the lobby and the courtyard (R177). Temporal-distance novelty was tried twice before (R020 e1, M1): it could
not be farmed but was myopic, swimming the moat 60-67 percent of the time or parking in the courtyard. What differs now: the
pay habituates across sessions (a place reached in most sessions pays a tenth), it is paid once per place per session (no back
and forth farming), deaths do not reset the session, and it rides on a lineage that already travels to the painting room. This
card checks, on real recorded practice and before any live compute, that the drive pays what it should.
