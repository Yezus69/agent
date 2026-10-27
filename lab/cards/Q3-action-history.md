---
id: Q3-action-history
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Every native input record can be reconstructed into exact capture-to-capture pad segments including old-pad tails, intermediate commands and holds; the live loop preserves them and refuses to relabel a mixed interval as its latest pad.
falsifier: A dropped RGB loses actions, segment durations do not sum to the observation interval, delayed or held pads receive invented duration, corruption/reset crosses continuity, evaluator fields reach history, or the latest-pad learner admits a mixed interval.
primary: Exact record parser and production live-loop integration against known application boundaries, with mutations for sequence, time, version, missing records and malformed visual output.
base_rate: R090 latest acknowledgment can represent only33ms of100ms; R091 censors all unattested RT windows.
base_rate_source: R090
effect: Complete action evidence and safe consumption, not a gameplay claim.
max_hours: 0.25
codex_budget_pct: 0
p_success: 0.9
stop: Specified tests complete, first failure or15minutes. CPU fixtures only; no game or real-data update.
command: |
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m pytest -xq couch/tests/test_action_history.py couch/tests/test_adapter_sm64.py couch/tests/test_motor_credit.py --basetemp=../pytest --junitxml=../tests.xml > ../tests.log 2>&1
---

The native source appends one input-only record per rendered iteration before RGB publication; a UUID file per game process preserves all records across image drops and restarts. Actual start_ns supplies application boundaries; capture_ns bounds observed prefixes; client_ns is provenance only. The last pad remains active until the next application and its terminal unresolved tail is right-censored. The parser reads only through the selected image's frame sequence, with no bounded ring or silent overflow. Full logs are evidence and are never deleted.

The legacy motor_v1 path cannot consume mixed-duration intervals, so those rows remain censored even when the new history is complete. A new duration-aware learner must consume every segment before claiming real-time motor readiness. Recording is independent of the optional learner and of telemetry. Native smoke and concurrent H5 measurement are separate after visual validation; no fleet starts from this card.
