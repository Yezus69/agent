---
id: Q3-continuous-disk
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Append-only disk replay retains every consequence and exact continuation while keeping replay payloads out of long-lived controller RAM.
falsifier: A restored prefix changes after another writer appends, a stored row is silently corrupted, sampling or the next update changes versus identical memory replay, or full Body persistence fails.
primary: Independent ownership, corruption, equivalence and full-controller CPU/CUDA checks; no new learning-effect claim.
base_rate: R113 27 CPU/CUDA checks and R115 native full continuation pass; unbounded RAM replay remains a long-run defect.
base_rate_source: R115
p_success: 0.8
codex_budget_pct: 0
max_hours: 0.25
stop: Test completion, first failed assertion or15minutes. No game, judge, thinker or timing benchmark.
command: |
  export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  ~/venvs/gpu/bin/python -m pytest tests/test_continuous_review.py -q -x > ../checks.log 2>&1
---

Offline R114 replay remains unchanged. Production online replay uses immutable logical file prefixes in each full checkpoint and creates a new append-only segment on resume. Old checkpoints and sibling continuations retain their own row counts. Rows have checksums; a bounded pending queue fails explicitly if disk writing cannot keep up. All prior native checkpoints and original lifetime data remain retained.

After these integration checks, rerun the exact bounded Q3-continuous-native command to exercise actual streaming and disk-backed continuation. Do not rerun or tune the completed R114 comparison: its model, source, loss and sampling are unchanged.
