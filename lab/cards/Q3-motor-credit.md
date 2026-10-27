---
id: Q3-motor-credit
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Local consequence credit can use acknowledged prefixes of 1/2/3/9 pads, including interrupted sequences, and its learned predictions can directly change the matching candidate choices while preserving all prior learned state and deterministic continuation. The currently failed visual outcome sense cannot enable training or control.
falsifier: Unexecuted suffixes or an outcome-time pad affect a score, interruption credits an abandoned suffix, a repeated/held pad with unknown duration is accepted, legacy delayed labels still update or choose in the new mode, the consequence update cannot improve synthetic choices over a shuffled-action control, a restart changes the next deterministic update, or the failed visual sense can admit training labels or activate choices.
primary: Production prefix/acknowledgment/update/choice/save path with mutation checks; known synthetic consequence-to-choice accuracy against frozen and shuffled-action copies; real visual precheck from R088 (Q3-motor-sense) remains a separate prerequisite.
base_rate: R087 found none of344 held randomized rows executed the full scored plan and consequence loss could not reach choices. The current retained visual precheck failed its10/12 same-target-and-body triplet bar before any optimizer work on game labels.
base_rate_source: R087
effect: Instrument correctness and controlled synthetic learning only. No gameplay improvement, real sensor learning gain or ladder rung is claimed.
max_hours: 0.25
codex_budget_pct: 0
p_success: 0.8
stop: Specified tests complete, first assertion failure or15 minutes. CPU only, one numerical thread. No game, real-data optimizer updates, thinker calls or timing benchmark.
command: |
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m pytest -xq couch/tests/test_motor_credit.py couch/tests/test_body_causality.py couch/tests/test_body_resume.py couch/tests/test_body_readonly.py --basetemp=../pytest --junitxml=../tests.xml > ../tests.log 2>&1
---

An added motor head warm-starts from the current consequence head without resizing or resetting any existing weights or optimizer. Its input is the predecision visual state, initial target-relative position, and actual acknowledged pad prefix with duration. Its output predicts the next relative position. This same predictor scores candidate prefixes directly. A replan near the next scheduled decision uses the actual remaining commitment. No abandoned suffix receives credit; mixtures after an interruption are modelled as the actual sequence, not relabelled as the original candidate.

The new mode freezes the legacy C/Q/R/D training path while retaining its state, notebook, pointer and game save. Pointer updates remain asynchronous. Motor updates also run on the existing learner thread; publication swaps an inference copy. An invalid acknowledgment, held interval, reset, target change or visual loss censors the window and retains its evidence. No emulator restore is introduced.

R090 found that the real-time adapter reports only the latest applied pad, not the full interval history. Real-time motor windows now additionally require an adapter attestation that the complete interval is known; absent that capability they are censored. Latest-pad history is still corrected. No current real-time fleet can supply this attestation, so no real-time training-readiness claim follows from this repair. The fake adapter test provides an explicit positive control and rejects an otherwise matching on-time but unattested interval. Continuation tests begin with populated legacy optimizers/replay and verify these remain unchanged.

The sensor gate is closed. Q3-motor-sense found absent/switched targets and inaccurate body anchors in exact saved frames. These rows cannot become motor-training data merely because the pointer is confident. Synthetic labels in this card are test fixtures, never game experience or parents of a playable checkpoint. The synthetic comparison measures a clear known action effect; predictions with a squared-distance margin no larger than0.5 abstain at the frozen50% expectation, so tiny shuffled noise is not counted as learned competence.

Prior: lab.py prior credit; R010, R014, R052, R073, R087. Material difference: actual acknowledged and interrupted action prefixes supply the model, and the learned consequence output directly supplies candidate costs. The failed real visual precheck prevents a real learning conclusion and another fleet run.
