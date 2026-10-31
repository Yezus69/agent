---
id: Q4-health2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: R282's health sense pays false pains because it hesitates between neighbouring units it saw too few of (true 3 units read right 28 percent of the time; Terra labelled 194 such training frames) and because every reading counts, however unsure. Labelling the strips where the head itself hesitates and counting only readings at a confidence whose accuracy on Terra's validation labels is 99 percent passes R282's bars on the same held-out bodies.
falsifier: R282's bars, unchanged - on held-out bodies 24-31 (telemetry for scoring only) the health arm's recall below 0.85 overall or below 0.85 under water, precision below 0.85, more than 3 false pains per body-hour, sensed units outside 0.8-1.2 of the true units, or recall not at least 0.40 above the shuffled arm's.
primary: none - an instrument; R282's lines
base_rate_source: R282
base_rate: 31
effect: none - an instrument; R282 recall 0.85 (water 0.75), precision 0.35, 50 false pains per body-hour, units 3.1 times true
exposure_body_hours_per_arm: 0
p_success: 0.45
codex_budget_pct: 2
max_hours: 1
stop: a crash, the Codex meter at 80 percent; otherwise the pick, the labels, their score, the two fits, the read and the look
arms:
  - name: health
    what: the same Health head trained on R282's labels plus this card's (class-balanced, 3,000 steps); its confidence gate is the lowest of 0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99 and 0.999 at which its readings of Terra-labelled frames of validation bodies 20-23 are 99 percent right (nothing is set on telemetry); below the gate a reading does not count
  - name: shuffled
    what: the same with Terra's readings permuted across the training frames (the control)
command: |
  set -e
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  P=/home/yezus/agent/runs/lab/Q4-health/20261031-135209
  ~/venvs/gpu/bin/python scripts/hurt.py pick --head $P/health/health.pt --labels $P/levels --unsure 300 --random 100 --seed 41 --device cuda:0 --out ../strips.json > ../pick.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py label --strips ../strips.json --out ../levels2 > ../label.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py score --labels ../levels2 > ../score.json 2> ../score.log
  ~/venvs/gpu/bin/python scripts/hurt.py fit --labels $P/levels,../levels2 --arm health --device cuda:0 --out ../health > ../fit_health.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py fit --labels $P/levels,../levels2 --arm shuffled --device cuda:1 --out ../shuffled > ../fit_shuffled.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py read --arms health=../health,shuffled=../shuffled --device cuda:0 --out ../read > ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/health_look.py --head ../health/health.pt --device cuda:0 --out ../look > ../look.log 2>&1
---

**Why (R282).** The sheets of false pains show a steady meter on screen while the reading wobbles between neighbouring units of one
colour. At 10 Hz the head is 98.4 percent right when its confidence is 0.99 or more (90 percent of ticks) and 46-75 percent right below
0.9; nearly all its errors are at true 3 units, which Terra labelled in 194 training frames. Two changes, both telemetry-free:
- **Labels where the head hesitates.** The pick step runs R282's head over every tick of training bodies 0-23 and takes 12-s strips
  around ticks where it is not the unknown class and its top unit has probability below 0.9 (300 strips), plus 100 random ones, skipping
  frames already labelled. Terra reads them with the same prompt.
- **A confidence gate.** A reading counts only at a confidence whose readings of Terra's validation frames (bodies 20-23) are 99
  percent right; an unsure reading is treated like a frame with no health display, so the pain rule waits for a sure one. The gate is
  stored in the head (a buffer) and used live.

**Look.** scripts/health_look.py reads the fitted head's weights: gradient saliency and 3 x 3 occlusion over the token grid on 3,000
held-out frames (telemetry only selects in-play frames and scores). If the head learned the display, both point at the top centre where
the meter is drawn, and blanking that window costs most of its accuracy.
