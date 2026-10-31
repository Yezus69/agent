---
id: Q4-health3
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: R284's health sense misses its bars narrowly because of readings that are confidently wrong for a moment (blue 7 or 8 units, swimming) and losses read only after the meter settles. Labelling the strips where its pains heal again within 3 s (what a confident misread looks like) beside more strips where it hesitates, and counting a loss only once most of a second agrees on it (7 of 10 confident readings, none contradicting, paid at the tick the drop began), passes R282's bars on the same held-out bodies.
falsifier: R282's bars, unchanged - on held-out bodies 24-31 (telemetry for scoring only) the health arm's recall below 0.85 overall or below 0.85 under water, precision below 0.85, more than 3 false pains per body-hour, sensed units outside 0.8-1.2 of the true units, or recall not at least 0.40 above the shuffled arm's.
primary: none - an instrument; R282's lines
base_rate_source: R284
base_rate: 31
effect: none - an instrument; R284 recall 0.83 (water 0.85), precision 0.81, 4.7 false pains per body-hour, units 1.21 times true
exposure_body_hours_per_arm: 0
p_success: 0.5
codex_budget_pct: 2
max_hours: 1
stop: a crash, the Codex meter at 80 percent; otherwise the pick, the labels, their score, the two fits, the read and the look
arms:
  - name: health
    what: the Health head trained on all three label sets (R282's, R284's and this card's), gate set on Terra's validation frames at 99 percent as in R284; read through the new pain rule
  - name: shuffled
    what: the same with Terra's readings permuted across the training frames (the control)
command: |
  set -e
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  P=/home/yezus/agent/runs/lab/Q4-health/20261031-135209
  Q=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207
  ~/venvs/gpu/bin/python scripts/hurt.py pick --head $Q/health/health.pt --labels $P/levels,$Q/levels2 --suspect 200 --unsure 150 --random 50 --seed 43 --device cuda:0 --out ../strips.json > ../pick.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py label --strips ../strips.json --out ../levels3 > ../label.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py score --labels ../levels3 > ../score.json 2> ../score.log
  ~/venvs/gpu/bin/python scripts/hurt.py fit --labels $P/levels,$Q/levels2,../levels3 --arm health --device cuda:0 --out ../health > ../fit_health.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py fit --labels $P/levels,$Q/levels2,../levels3 --arm shuffled --device cuda:0 --out ../shuffled > ../fit_shuffled.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py read --arms health=../health,shuffled=../shuffled --device cuda:0 --out ../read > ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/health_look.py --head ../health/health.pt --device cuda:0 --out ../look > ../look.log 2>&1
---

**Why (R284).** The sense is about right - 83 percent of losses caught, 81 percent of pains real, units 1.21 times true - and its
weights look at the POWER meter (saliency and occlusion). The misses are hits taken at full health where the meter pops up showing 7,
blue like 8; the false pains are blue 7-or-8 wobbles and swimming, some of them confident, which the hesitation picker cannot find.

**Two changes, both telemetry-free.**
- **Labels.** The pick step runs R284's head and the new pain rule over training bodies 0-23 and takes 12-s strips around its pains
  that heal again within 3 s (200), around ticks where it hesitates (150), and random ones (50), skipping labelled frames.
- **The pain rule (couch/agent/squirrel.py Pain).** A loss counts once at least 7 of the last 10 readings are confident and all
  confident ones agree on the lower level (a second is Terra's own resolution; a reading below the gate neither confirms nor blocks); it
  is paid at the tick the lower reading first appeared, so the 3-s credit still sees the decisions before the hit. The live loop writes
  the pain back to that replay row.
