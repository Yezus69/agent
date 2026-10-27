---
id: Q3-motion-control-check
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Adjacent-motion predictions can select the actual next pad at every tick, including in a frozen controller, without changing its weights or depending on a future observation.
falsifier: Frozen sensing fits a row, motion scores cannot change the sent pad, future targets affect current choice, or saved goals/RNG/statistics/replay fail continuation.
primary: Independent motion-control falsifiers plus existing motion and continuous-learning regression checks.
base_rate_source: R126
p_success: 0.8
codex_budget_pct: 0
max_hours: 0.25
stop: Tests finish or first failed assertion; no game or timing benchmark.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  ~/venvs/gpu/bin/python -m pytest -q tests/test_effects.py tests/test_continuous_review.py tests/test_motion_control.py
---

The repaired component is prediction-to-choice wiring, not a new representation. Frozen reads use current adjacent pixels and applied-pad history but admit no learning rows. All candidate pad factors remain available. The only goals are sealed one-second motion outcomes from the agent's R128 experience. Every three seconds a seeded draw chooses a remembered outcome. This generic practice objective is not a claim of useful navigation; separate frozen gameplay evaluation must decide that.
