---
id: Q3-region-held
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The unchanged visible-region visual outcome sense generalizes to new own-play clips and rejects missing or ambiguous targets while providing enough usable labels.
falsifier: Fewer than 22 of24 held clips have correct acceptance or rejection, accepted geometry precision below0.9, fewer than12 clips usable, or any accepted obvious absent target, invented body projection or frame mismatch. Uncertain inspection is not correct. No prompt revision after held output.
primary: Independent looked-at precision of accepted target-region/body triplets, rejection accuracy and usable labels per24 selected clips, split by full-resolution and thumbnail evidence.
base_rate: R088 at most3/12 correct under old visual signal; development outcome reported separately.
base_rate_source: R088
effect: A valid retrospective local visual label, not a fast sensor or gameplay learning claim.
max_hours: 0.75
codex_budget_pct: 2
p_success: 0.45
stop: Twenty-four retained clips answered, first integrity or spending failure, or45 minutes. No new game, optimizer or timing measurement.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m scripts.outcome_sense /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --source /home/yezus/agent/runs/lab/Q3-motor-sense/20261027-095148/sensors --out ../sensors --count 24 --held --seed 20261028 --points 2 --region > ../sensors.log 2>&1
---

The sample excludes all24 prior inspected R088 triplets and is selected with a fixed seed before model calls. Neither model confidence nor an evaluator field selects it. The same model, prompt and geometry parser as the development card are used. Body and target region edges must be within approximately12 original pixels of visible evidence; an inferred or absent polygon is wrong. Report nonzero geometry and changes in both directions separately. A failure blocks a fleet and real-label motor updates.
