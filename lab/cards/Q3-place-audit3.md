---
id: Q3-place-audit3
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: With exponential habituation (a place's pay is 0.1 x exp(-ticks any body has spent there / 30), no floor, pays under a thousandth of the unit dropped), the shape of habituation in animals, the place drive replayed over R177's recorded practice pays the frontier more than the familiar castle grounds and is not drawn to water or camera turns, while it still pays genuinely new places.
falsifier: Any of R179's four declared rules fails on the evaluator's telemetry of the replayed rows, unchanged. Water - the share of pay earned in water exceeds the share of time spent in water. Camera - the share of pays with a camera press in the 10 ticks before exceeds 1.25 times that share of ticks. Place - the share of pays within 3 s of the evaluator's entry into a 400-unit cell new to the session exceeds the base rate of such ticks by less than 0.10, or under 30 percent of those entries get a pay within 3 s. Frontier - in the second half, pay per tick in the painting room, Bob-omb Battlefield and the lawn is under 3 times that on the castle grounds. A third failure ends revisions of the drive on this recorded practice.
primary: The four rule numbers in audit.jsonl (phase audit), from evaluator telemetry matched to replay rows and never given to the agent; beside them, reported and not tested, Bob-omb Battlefield's own pay per tick over the grounds'.
base_rate_source: R180
base_rate: 0
effect: R180 - with a square-root curve the painting room and BoB paid 0.685 times the grounds per tick; castle 0.77, painting room 1.06, BoB 2.11, grounds 1.66 per 1000 ticks.
exposure_body_hours_per_arm: 0
p_success: 0.4
codex_budget_pct: 0
max_hours: 0.5
stop: The cap; earlier for a crash.
arms:
  - name: learn
    what: the place sense pretrained as in Q3-place-audit2 (half the 13 clean stores, half R176's practice replay, 3000 updates); the drive unit 0.1, exponential habituation with 30 ticks of exposure, no floor, as in the live loop
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177's recorded practice by this lineage replayed, not seen in pretraining; nothing acts or learns in the game
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn
  O=/home/yezus/agent/runs/lab/Q3-squirrel-practice4/20261028-143348/learn/learner_replay.npz
  ~/venvs/gpu/bin/python scripts/novelty_audit.py --run .. --labels $L --replay $P/learner_replay.npz --telem-run $P --own $O --updates 3000 --floor 0 --habit 30 --shape exp --cap 65536 --device cuda:2
---

**Why.** R180: a square-root habituation curve is a confidence bonus, and it never lets a large, much-visited area stop paying:
the castle grounds' many half-familiar corners out-paid the castle and the painting room. Habituation in animals falls roughly
exponentially with repeated exposure (Thompson and Spencer 1966), so a place gets boring after a few visits and only places
rarely or never experienced pay. Thirty ticks is about three passes through one place at the place sense's own radius (frames
10 ticks apart are mostly within it). Declared before scoring; the rules are R179's.
