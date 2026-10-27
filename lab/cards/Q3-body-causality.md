---
id: Q3-body-causality
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The consequence predictor can use executed pads before its outcome frame while predictions, training features, held-out loss and candidate ranking cannot read pads sent at or after that frame. The existing model and optimizer tensors remain compatible.
falsifier: Changing pads at or after the outcome changes its prediction or held-out loss, the production update uses future pads, changing the last permitted pad cannot affect predictions, or the boundary tests accept either the legacy 20-pad shortcut or a one-tick boundary error.
primary: Temporal intervention tests on production consequence features, update, held-out scoring and candidate scoring; continuation equivalence and frozen shared-memory checks. R080 supplies the completed existing body regressions; unchanged pointer regressions remain covered by R077.
base_rate: R073 consequence prediction was diagnostic; integration review before Q3-point-learn found that the same 20-pad feature predicted both 10-tick and 20-tick outcomes, including pads sent after those frames.
base_rate_source: R073, R077
effect: Remove future-outcome leakage without reinitializing model parameters. No gameplay gain or causal-control claim.
max_hours: 0.25
codex_budget_pct: 0
p_success: 0.85
stop: All specified checks complete, any failed assertion, or 15 minutes. CPU only, one numerical thread, no game, no thinker calls and no latency benchmark alongside live play.
command: |
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m pytest -xq couch/tests/test_body_causality.py couch/tests/test_body_resume.py couch/tests/test_body_readonly.py --basetemp=../pytest --junitxml=../tests.xml > ../tests.log 2>&1
---

At decision tick t, Body queues the chosen chunk for t+1. Its replay exe[j] is the pad sent at t+1+j. The outcome frame at t+h is observed before the pad at t+h is sent. Therefore only exe[:h-1] may enter that outcome's feature: 9 pads for the 10-tick outputs, 19 for the 20-tick outputs. The initial latent already includes the staged pad at t. This is a bound on future information, not proof of causal action credit: within-window reactive actions and aggregate outcomes still require randomized-experiment controls.

The same horizon-specific feature is used for updates, held-out loss and candidate scores. Model parameter shapes and optimizer state do not change; existing lifetime checkpoints remain usable. The running D026 pointer experiment stays on its committed launch snapshot, and its consequence scores remain diagnostics. Neither its card nor the protected question changes.

R078 stopped on a test-capture defect, repaired by selecting the training call before the copied probe calls. R080 passed 58 tests, including every changed-body and continuation test, but the CPU-only broad selection timed out in unchanged pointer tests. This final run closes the directly affected paths and their integration with R079's read-only repair without repeating those expensive unchanged learning tests. It does not claim the R080 full suite completed.
