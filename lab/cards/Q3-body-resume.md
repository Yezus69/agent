---
id: Q3-body-resume
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The active body can continue learning from a full checkpoint in its original run without resetting weights, Adam state, replay, phrase IDs, random streams or gates. Under an identical deterministic replay/update schedule its continuation matches uninterrupted training. Saving is queued off the action thread and published atomically.
falsifier: A resumed deterministic update differs from uninterrupted training, an incompatible or incomplete continuation is silently accepted, a closed gate is reopened, warm-up overwrites restored RNG, serialization holds the action lock, the checkpoint loses mature replay, or a physical restart reuses stale visual/outcome windows. Tests must detect reset optimizer state and omitted continuation fields. Any such failure is a broken instrument, not a gameplay verdict.
primary: Deterministic continuation equivalence and corruption rejection through production Body.save/load, Pointer and Words persistence, the production live-start boundary and async saving; existing body and pointer regression tests.
base_rate: Current body checkpoints reject training continuation; R073 showed no established gameplay learning gain despite improving consequences, and R074 was a pointer pipeline instrument only.
base_rate_source: R073, R074
effect: Instrument repair only; no gameplay improvement, latency guarantee or rung claimed.
max_hours: 0.5
codex_budget_pct: 0
p_success: 0.75
stop: Completion of the suite, an execution failure preventing the suite, or a 30 minute limit. Any failed assertion makes this a broken instrument. No game or external thinker calls. Deterministic CPU continuation tests and existing local synthetic tests only; retain logs and pytest artifacts in this run.
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
  ~/venvs/gpu/bin/python -m pytest -q couch/tests/test_body_resume.py couch/tests/test_body.py couch/tests/test_point.py --basetemp=../pytest --junitxml=../tests.xml > ../tests.log 2>&1
---

This fixes the continuation contradiction found in the biological-learning audit. The mature replay prefix and exact word vectors travel with the canonical learner checkpoint; routine evaluation checkpoints remain smaller inference-only artifacts. Old checkpoints without optimizer/replay state stay frozen-readable and cannot claim an exact continuation. Resume retains the current ordinary game save and notebook in place, clears live physical history, and does not restore an emulator state. Passing this card establishes a persistence instrument, not useful control. The next gameplay claim still requires the charter's frozen-parent and shuffled comparisons, exposure denominators, retained skill and inspected play.

R075: 55 tests passed, but independent integration review found inconsistent concurrent word snapshots and a missing restart marker in the recorded replay. The second run requires regression tests for both, plus preserving an absolute gate-source path when a shuffled arm resumes from a different launch directory. No gameplay result is inferred from either run.
