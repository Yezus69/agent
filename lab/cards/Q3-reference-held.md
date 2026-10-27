---
id: Q3-reference-held
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Fixed local scene-reference and visible-body sensing generalizes to fresh own-play clips at sufficient precision and supply to support an action-consequence test.
falsifier: Fewer than22/24 held clips correctly accepted or rejected, accepted geometry precision below0.9, fewer than12 usable clips, any accepted absent reference or body projection, or any frame mismatch. Uncertain cases do not count correct; no prompt revision after held output.
primary: Independent looked-at accepted joint geometry precision, classification accuracy and usable labels per24 exact held clips; approximate12px localization tolerance, resolution split, nonzero motion supply and direction reported.
base_rate: R093 body boxes plausible34/35 non-null; fixed command-point label supply2/12. Local-reference development measured separately.
base_rate_source: R093
effect: Validate retrospective screen-relative local motion only; this is not a contact or goal-completion sensor, fast vision, or useful-control result.
max_hours: 0.75
codex_budget_pct: 2
p_success: 0.55
stop: Twenty-four clips answered, integrity or spending failure, or45minutes. No game or optimizer updates.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m scripts.outcome_sense /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --source /home/yezus/agent/runs/lab/Q3-motor-sense/20261027-095148/sensors --out ../sensors --count 24 --held --seed 20261028 --points 2 --reference > ../sensors.log 2>&1
---

The sample excludes all24 R088 inspected triplets, chosen by fixed seed before calls. No telemetry or human training coordinates. Use the unchanged Q3-reference-sense prompt and model. All abstentions count in the supply denominator. Screenshots, model output and reviewer classifications remain evidence. A visual failure prevents real-label learning and another learner fleet.
