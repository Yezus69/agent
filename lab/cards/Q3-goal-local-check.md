---
id: Q3-goal-local-check
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The local thinker performs encoding away from the pad thread and preserves its provider across continuation without a Codex meter or budget.
falsifier: Blocked image encoding blocks ask, local load initializes Codex, zero-budget local loading fails, or resume silently changes provider.
primary: Independent asynchronous-encoder and real Body.load provider tests plus goal integration regressions.
base_rate_source: R139
p_success: 0.8
codex_budget_pct: 0
max_hours: 0.25
stop: Tests finish or fail; no game or model calls.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m pytest -q tests/test_goal_local_review.py tests/test_goal_control_review.py tests/test_motion_control.py
---
