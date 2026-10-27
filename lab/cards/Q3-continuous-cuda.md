---
id: Q3-continuous-cuda
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Explicit retained GRU equations permit visual-encoder and recurrent gradients after frozen inference on CUDA while preserving timing, candidate-choice and exact continuation semantics.
falsifier: Any CUDA backward failure, mismatch to original GRU gate equations, lost encoder/recurrent gradient, wrong interval alignment, choice mismatch or persistence failure.
primary: Independent CUDA and CPU consequence integration checks; no gameplay or real-data learning claim.
p_success: 0.8
codex_budget_pct: 0
max_hours: 0.25
stop: Test completion, first failed assertion or15minutes. No game, thinker calls or timing benchmark.
command: |
  export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  ~/venvs/gpu/bin/python -m pytest tests/test_continuous_review.py -q -x > ../checks.log 2>&1
---

Prior R108 passed CPU instrumentation but R109 failed on the first cuDNN backward. The repair uses the same retained reset/update/new GRU weights through ordinary differentiable tensor operations. It does not enable dropout during replay and does not alter the preregistered data, loss, controls, optimizer or held bars.
