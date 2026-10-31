---
id: Q4-hurt-ceiling
question: Q4
kind: instrument
diagnostic: oracle
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The hurt information is in the world model's state, so that a head on it, trained with every kind of wedge loss covered (8,000 windows of training-body play labelled by telemetry, a quarter of them losses in the last second), would pass R277's bars on the same held-out bodies; R277's failure then comes from label coverage, not from the representation.
falsifier: The oracle joint arm misses R277's bars on held-out bodies 24-31 (1-s recall below 0.75, precision below 0.80, false onsets above 3 per body-hour, or 1-s recall without a later death below 0.70) - then no amount of Terra labels on this state will pass them either, and the fix is in the representation.
primary: none - a quarantined diagnostic; the oracle arms' 1-s recall, precision and false onsets against R277's bars
base_rate_source: R277
base_rate: 31
effect: none - a diagnostic ceiling
exposure_body_hours_per_arm: 0
p_success: 0.4
codex_budget_pct: 0
max_hours: 2
stop: a crash or NaN losses; otherwise the two fits and the read
arms:
  - name: oracle_joint
    what: R277's joint arm with telemetry labels instead of Terra's - 8,000 windows of bodies 0-19 (a quarter with a wedge loss in their last second while in play) and 1,600 of bodies 20-23 for the threshold; the hurt term trains the world model
  - name: oracle_detached
    what: the same with the hurt term training only the head (is it already in the frozen state?)
command: |
  set -e
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  ~/venvs/gpu/bin/python scripts/hurt.py fit --oracle 8000 --labels none --ckpt $C/learner.pt --arm joint --device cuda:2 --out ../joint > ../joint.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py fit --oracle 8000 --labels none --ckpt $C/learner.pt --arm detached --device cuda:2 --out ../detached > ../detached.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py read --arms oracle_joint=../joint,oracle_detached=../detached --device cuda:2 --out ../read > ../read.log 2>&1
---

**Diagnostic only (H1, D004/D007).** Telemetry labels these heads, so their weights, labels and thresholds are quarantined under
runs/lab/Q4-hurt-ceiling: never an input, label, reward, threshold, baseline or parent of anything. The result answers one question -
can a head on this world model's state sense wedge losses at all, given full coverage - and passes nothing.

**Why now.** R277's Terra-taught head ranks losses well above chance (AUC 0.81) but misses half of them, notably air draining under
water, where nothing visible happens except the meter losing a wedge. If even full telemetry coverage cannot teach the state that,
more Terra labels (Q4-hurt2) cannot either, and the representation is what must change.
