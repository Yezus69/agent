---
id: Q3-goal-completion-probe
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The retained own attempt-completion labels contain transferable goal-specific information about executability beyond visual context alone and shuffled feedback.
falsifier: Full-data held-body Brier error is not at least5percent lower than both context-only and shuffled feedback with paired-body95percent intervals below0, or later examples do not improve over half-data. This is a sense/data diagnostic, never useful gameplay or winning by itself.
primary: Leave-one-body-out completion prediction on actual executed goals; equal-body Brier error vs context-only, five matched outcome-shuffled fits and constant frequency. Half/full chronological training prefixes; unchanged held observations.
base_rate_source: R137
base_rate: 0.318919
effect: Fivepercent relative Brier reduction vs context-only and mean shuffled error, with paired-body95percent contrasts and a later-data gain. No first-star claim is powered.
exposure_body_hours_per_arm: 0
p_success: 0.2
codex_budget_pct: 0
max_hours: 0.25
stop: One predetermined offline fit/read or error. Only after the active real-time comparison ends. No hyperparameter search or positive-only filtering.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python scripts/goal_completion_probe.py --run /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --out ../probe
---

Prior: lab.py prior completion, Skills, goal value, affordance and held goal. The old shared Skills counts do not condition on the exact visual context and alternatives; VRL spread one delayed grade across many pad chunks. This probe uses one already recorded completion grade per exact whole attempt, with the original randomized choice/context. It tests predictive information in those records, not counterfactual pad credit or utility. All59yes and126no labels are eligible;25partly labels are excluded as ambiguous. All eight bodies are held out in turn. There are at most185observations, so modest effects may be underpowered. No new model/human labels, game play, evaluator telemetry or replacement of objective values.

The same97fixed features and ridge2 as the existing goal scorer are used; context-only deletes goal and context×goal features. Five deterministic label permutations use identical rows/features perfold. Brier errors average bodies equally; the bootstrap resamples paired bodies,10000draws seed47261. AUC is secondary. Each half-data prefix is chronological among the seven training bodies; labels are retrospectively available and these are not native training-time checkpoints. The fitted weights, permutations, source hashes and held predictions are retained as diagnostics, never copied into the main lifetime. Passing only justifies considering a separate executability estimate alongside objective utility; it cannot turn trivial completed goals into reward for winning.

Sizing limitation: with positive rate59/185, a constant predictor has expected Brier about0.2172;5percent is about0.0109. Eight paired body clusters would have nominal80percent power at two-sided5percent only if the body-level difference SD were about0.011or smaller (normal approximation,0.0109*sqrt(8)/2.8). That assumption is unmeasured and optimistic; this is a fixed available-data instrument. If intervals include the target gain and no gain, classify that contrast underpowered rather than proving absence. Report the paired full-minus-half interval as well. Overlapping leave-one-body-out training folds also limit interpreting the bootstrap as uncertainty across independent training lifetimes.
