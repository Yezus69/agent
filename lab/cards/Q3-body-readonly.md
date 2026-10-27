---
id: Q3-body-readonly
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Frozen Body reads cannot learn shared skill statistics from thinker grades or own arrival/death outcomes, while training still records those outcomes and frozen controller/pointer switches retain their saved values.
falsifier: Settling an outcome during a frozen read changes the shared skill table or another body's prompt, training stops updating skills, an unguarded-update negative control escapes detection, or frozen checkpoint switches change on load.
primary: Production Body.settle and Commands.text checks for grades, arrivals and deaths, a training positive control, a missing-read-guard negative control, and existing frozen load and step-grading integration tests.
base_rate: Integration review found that Body.settle updates shared Skills even when Commands.read is true; only notebook disk writes and reflection were guarded.
base_rate_source: R077
effect: An evaluation instrument repair; no gameplay improvement or rung claimed.
max_hours: 0.25
codex_budget_pct: 0
p_success: 0.9
stop: Completion, first failed assertion or 15 minutes. CPU only, one numerical thread, no game, no external model calls, no latency measurements.
command: |
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m pytest -xq couch/tests/test_body_readonly.py couch/tests/test_body.py::test_a_frozen_twin_steers_from_its_saved_yoked_switch_and_threshold couch/tests/test_body.py::test_a_graded_step_credits_its_decisions_up_to_at_and_the_did_line_relabels_all_of_them --basetemp=../pytest --junitxml=../tests.xml > ../tests.log 2>&1
---

The shared skill table is part of the thinker's learned memory. Preventing disk writes alone did not freeze it: a grade from one body could alter the SKILLS prompt seen by another. Frozen reads still record evaluation evidence and each body's recent reports, but cannot accumulate arm-wide skill counts. Training continues to update and persist those counts.
