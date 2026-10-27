---
id: Q3-adjacent-forward
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: A compact forward learner can recover action consequences when the target preserves adjacent-frame motion instead of endpoint correspondence.
falsifier: At1s the final held executed-action rank is below0.55 or less than0.05 above any shuffled-action copy, or source/continuation integrity fails. The0.3s horizon is reported separately, not substituted after reading.
primary: Forward prediction of mean adjacent image motion, executed-action rank on512 held clips, curves at0/128/512/1536 training clips; MSE and wrong-action MSE also reported.
base_rate: R121 endpoint-motion inverse rank0.515305 vs before-only0.513263; subsequent read-only adjacent-effect audit has1s train-held covariance cosine0.744 vs endpoint0.058, maxT p0.0099, with past controls null.
base_rate_source: R121
p_success: 0.65
codex_budget_pct: 0
max_hours: 0.25
stop: One fixed ridge fit and three shuffled-action controls finish all four reads, first integrity failure or15minutes. No tuning, gameplay, telemetry, thinker or judge.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m scripts.motion_probe /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn /home/yezus/agent/runs/lab/Q3-cause-motion/20261027-134254/adjacent_flow_review.npz --out ../probe
---

This is a diagnostic of the measured action-information bottleneck, not a B1 test or a replacement for R114/R120's failed future-token bars. The exact command is its instrument trace. A linear residual predictor has an identity ridge prior of1, sufficient statistics retained across chronological exposure marks, and no fit/tuning on held bodies. Inputs are only two preceding image-motion fields, prior and already-staged pads, horizon and candidate action descriptors. Actual future appears only as the target. Target averages actual adjacent flows after the staged action, matching the selected candidate prefix; it is a motion rate, not composed physical displacement.

The correction is justified by the independently computed candidate-randomization audit. Average adjacent motion preserves action effects that long-gap flow lost; response appears after action application and the pre-action controls stay null. Prior hits include failed transported water labels, R107's overfit local geometry head, R118's memorizing inverse probe and R121's endpoint-flow probe. This fit uses neither semantic labels nor selected visible-body geometry. Learned and shuffled arms see exactly the same observations, targets, exposure and regularization. Only action descriptors are shuffled within horizon and the current exposure tranche. One deterministic learning fit is reported honestly; the three control permutations are not counted as three learning replications.

R122 found a control-provenance defect: early curves drew action descriptors from later training rows. The amended command shuffles only the current exposure tranche, saves all substituted action-source indexes, and labels frozen curves with their evaluated exposure. It reports training fit beside held fit. Primary thresholds, predictor, regularization, source rows and stopping rule remain unchanged.
