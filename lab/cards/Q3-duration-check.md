---
id: Q3-duration-check
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Elapsed action time composes the retained recurrent transition at its trained0.1s cadence instead of collapsing a hold into one saturated step, while preserving physical segmentation and old checkpoint semantics.
falsifier: A0.3s/1s hold differs from3/10 original recurrent steps, equivalent partitions differ, any mixed action order or fractional duration is lost, legacy checkpoint behavior changes silently, or shared gradients/continuation fail.
primary: Independent time-composition and persistence falsifiers; no gameplay or learning-effect claim.
base_rate: R114 VN and read-only causality_review.json show a1s/3s held-input hidden difference of2.57e-10 under the saturated old rule.
base_rate_source: R114
p_success: 0.85
codex_budget_pct: 0
max_hours: 0.25
stop: Completion, first failed assertion or15minutes. No game, judge or timing benchmark.
command: |
  export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  ~/venvs/gpu/bin/python -m pytest tests/test_continuous_review.py -q -x > ../checks.log 2>&1
---

Missing dynamics metadata in a prior consequence checkpoint means legacy hold semantics, never an implicit conversion. New learners use repeated0.1s transitions. Duration experiments explicitly select the new rule; old R114 commands retain their hold default. Architecture tensors, learned weights and replay are preserved. The temporal repair is not assumed to explain the broader action-learning failure; the following matched-data ablation measures that separately.
