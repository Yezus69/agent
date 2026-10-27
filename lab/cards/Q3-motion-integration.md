---
id: Q3-motion-integration
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The measured adjacent-motion learner can consume actual applied native actions asynchronously and retain its learned statistics, replay and partial minibatch exactly across continuation.
falsifier: A target includes the staged interval, a context includes future motion, held segmentation changes action features, a source/checkpoint changes on resume, or any regression assertion fails.
primary: Production motion stream alignment, time segmentation invariance, gap rejection, action-dependent changed choices and exact continuation, plus existing44 continuous learner checks.
base_rate: R123 forward motion retrieval passes development1s instrument; existing continuous storage checks pass at R119.
base_rate_source: R123
p_success: 0.8
codex_budget_pct: 0
max_hours: 0.25
stop: Targeted tests finish, first failure or15minutes. Run after fresh collection ends; no timing benchmark or gameplay.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  ~/venvs/gpu/bin/python -m pytest -q tests/test_effects.py tests/test_continuous_review.py
---

The same retained linear sufficient-statistic model from R123 moves into the shared controller's consequence module. Each update learns from unjudged adjacent pixel-motion rates and complete applied-pad intervals. Image encoding/flow and fitting run on the existing learner thread. A1.5 nominal-tick correspondence-gap bound rejects delayed images rather than repeating the failed long-gap measurement; rejection counts and all admitted source rows are kept. Two preceding motions supply context. The first subsequent interval belongs to the staged pad and is excluded from the candidate target. All later applied action segments and durations remain exact.

No new model replaces original retained parameters; old checkpoints add an empty new statistics head and retain old state. The candidate scoring API can retrieve a remembered motion target, but it is not enabled in gameplay. Useful goal selection, frozen real-time controller integration and retention remain unestablished; this card cannot pass B1. No repeated full training/evaluation follows these unit instruments unless the native integration or new evidence requires it.
