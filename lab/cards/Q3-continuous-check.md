---
id: Q3-continuous-check
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Continuous consequence learning preserves exact observed action intervals, updates its visual representation and action recurrence, uses predicted outcomes in candidate choices, and resumes optimizer/replay/randomness without resetting learned state.
falsifier: Any independent corruption, future leakage, gradient, action ordering or duration, segmentation equivalence, frozen-state, exact-resume or existing Body regression check fails.
primary: Independent falsifier tests and current Body continuation regressions; no gameplay claim.
p_success: 0.65
codex_budget_pct: 0
max_hours: 0.5
stop: Test command completion or first failed test or30minutes. No game or thinker call. Synthetic optimizer tests run only within this launch.
command: |
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m pytest tests/test_continuous_review.py couch/tests/test_body_resume.py couch/tests/test_body_readonly.py couch/tests/test_motor_credit.py -q -x > ../checks.log 2>&1
---

Prior: R087, R091, R104, R107; lab.py prior consequence, Dyn, continuous. The new model predicts actual future token maps from preceding observations and applied pads with durations. It receives no grade or geometry label. The existing own Foot sense is only an observation-derived input to the retained Dyn encoder; it does not provide the prediction target. The planner cost directly compares predicted sensory outcomes to a remembered sensory goal. Native intervals retain mixed inputs, merge equivalent held-pad segmentations in the predictor, and censor resets and gaps. Replay stores observations so representation updates re-encode them.

This is the first exact command trace, not a learning-speed verdict. The original lifetime remains intact. New weights, optimizer, replay, sampling RNG and published inference state are saved as a continuation descendant. Live control stays disabled until a separate held-action instrument passes. A stored visual-goal API is not an autonomous goal-selection result.
