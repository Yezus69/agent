---
id: Q3-motor-audit
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The retained pointer trial predicts step outcomes better than chance without establishing useful motor-action ranking; its sensor-prediction losses have no gradient path to the action chooser, its scored two-second candidates are not fully executed, and the rank AUC instrument must handle tied ranks without depending on row order.
falsifier: Independent saved-row counts disagree, a one-tick or suffix-mismatch mutation escapes the execution instrument, the decomposition cannot distinguish known action information from a state-only predictor, or AUC fails the pairwise tied-score definition or changes when rows are reordered. A measured useful action contribution would narrow the diagnosis rather than be discarded.
primary: Saved decision-to-pad agreement, decision-to-grade delay, state-only versus full and within-state candidate-permuted BCE, corrected within-decision rank AUC, gradient routes, and sensitivity to candidate suffixes never committed by the controller.
base_rate: R085 recorded 2513 body updates, zero action-gate weight, Q ranking AUC 0.483 versus shuffled 0.530 despite improved pointer-assisted navigation. The recorded AUC has a discovered tied-rank defect and is reproduced only as historical evidence.
base_rate_source: R085, R086
effect: Diagnose the local credit path and repair the AUC instrument; no claim of better play or a passed rung.
max_hours: 0.1667
codex_budget_pct: 0
p_success: 0.9
stop: Complete the specified checks and one saved-checkpoint read, any failed assertion or evidence mismatch, or ten minutes. CPU only, one numerical thread. No optimizer updates, game launches, thinker calls or timing benchmark.
command: |
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m pytest -xq couch/tests/test_motor_audit.py --basetemp=../pytest --junitxml=../tests.xml > ../tests.log 2>&1 || exit 1
  ~/venvs/gpu/bin/python -m scripts.motor_audit /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --out ../audit.json > ../audit.log 2>&1
---

The owner requested a diagnosis before further learning expenditure. This instrument reads the existing lifetime checkpoint and own-experience rows; it never starts Body.load, a thinker, or an emulator. The live-head snapshot is used because it is the source of the saved gate check. The published controller and all learned state remain unchanged. Each candidate-permuted BCE averages every alternative in the same preceding state, retaining the actual recorded outcome; it is an action-information diagnostic, not an observed counterfactual.

The saved execution field contains submitted pads. Training was lock-step; the separate real-time acknowledgment defect cannot explain this training null and remains unresolved. Prefix agreement is reported separately from the unexecuted suffix. A one-second randomized intervention can be meaningful under its continuation policy; the mismatch does not prove it is the sole cause of a failed learner.

The shared AUC helper formerly assigned different ranks to equal scores. Tests compare with the positive-negative pairwise definition, require invariance to row order, and reject the original implementation. This is an instrument correction only; gates are not forced open and historical results are not overwritten.

Prior: lab.py prior credit; R010, R052, R073, R081, R085. Material difference: directly separates scene-only prediction from action-specific prediction in the existing checkpoint, and traces which learned losses can reach a control choice. No new architecture or outcome label is introduced.
