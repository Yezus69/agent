---
id: Q3-goal-control-check
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Whole-attempt image-only feedback can update a context-dependent choice among independent goals, preserve exact learner state, and leave the previous navigator unchanged when disabled.
falsifier: Goal-independent updates, future-image leakage, crossed body or attempt identities, duplicate payment, fitting during frozen choice, lost state on continuation, or changes to disabled-mode navigation.
primary: Independent goal-choice integration falsifiers and previous controller regressions.
base_rate_source: R134
p_success: 0.7
codex_budget_pct: 0
max_hours: 0.25
stop: Tests finish or first assertion failure; no game.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  ~/venvs/gpu/bin/python -m pytest -q tests/test_goal_control_review.py tests/test_motion_control.py couch/tests/test_body.py
---

The goal scorer learns from the agent's own thinker looking at exactly matched attempt frames. These grades are a proxy, never the gameplay verdict. Completion of an easy subgoal does not pay the goal scorer. Existing HUD coin/star reads and the telemetry-tuned Ledger are excluded. Old navigation weights, replay and optimizer remain intact; only the new goal scorer fits in this mode. The shuffled scorer receives the identical chosen-context/goal rows and a permutation of each batch's outcomes.
