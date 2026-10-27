---
id: Q3-point-score
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The frozen-read evaluator retains all four requested arms, computes rates from each body's counts and exact exposure, and resamples bodies rather than treating repeated events as independent.
falsifier: An arm is omitted, missing grades are counted as confirmed success or hidden, summed event rates become means of body rates, a collapsed-body mutation preserves the uncertainty width, or missing requested data is silently accepted.
primary: Analytic count and missingness fixtures, clustered uncertainty and collapsed-body negative control, four-arm CLI output and missing/empty-arm failure, completed-exposure metadata despite a partial minute log, followed by the evaluator on existing live and completed evidence.
base_rate: R035 established body-clustered ladder reads; the old bodyread main only emitted learn/twin and pooled all bodies, so it could not provide the prepared four-arm frozen comparison.
base_rate_source: R035
effect: Complete evaluation output and valid body-level denominators; no gameplay gain claimed.
max_hours: 0.25
codex_budget_pct: 0
p_success: 0.9
stop: First failed assertion, command completion or 15 minutes. CPU only, no game, training, external model calls or timing benchmark.
command: |
  set -e
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m pytest -xq couch/tests/test_bodyread.py --basetemp=../pytest --junitxml=../tests.xml > ../tests.log 2>&1
  ~/venvs/gpu/bin/python scripts/bodyread.py /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820 --arms learn twin --clustered --out ../comparison.json > ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/bodyread.py /home/yezus/agent/runs/lab/Q3-point-trace/20261026-211826 --arms learn twin --clustered --out ../completed.json > ../completed.log 2>&1
---

This reuses R035's whole-body resampling approach for the pointer card's target-step and water-exit rates. All telemetry stays in the evaluator. The new output also exposes ungraded target steps, which currently differ between arms. It does not change the registered primary or turn training-time comparisons into frozen gameplay evidence.
