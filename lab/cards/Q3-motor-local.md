---
id: Q3-motor-local
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Accurately aligned own visual consequences contain an action effect that the repaired motor head can learn beyond frozen predictions and an action-shuffled twin on a withheld body.
falsifier: Wrong observation/pad/outcome alignment, no parameter update or choice change, lifetime parent mutation, or held error failing to improve by10% against both frozen and shuffled copies. Held error must also be at least5% lower than the same trained model with candidate actions permuted across held states. All three optimizer seeds must meet the numerical bar. A positive result remains a local dynamics instrument, not gameplay learning.
primary: Mean Euclidean error in pixels for visible body-to-fixed-reference displacement at0.3s and1.0s on body3, versus frozen and shuffled controls; hypothetical candidate ranking changes reported separately.
base_rate: R103 corrected visual sense had10/24 usable clips, below planned supply. The larger fixed-sensor collection has completed192 normal and12 duplicate clips; its independent audit is a prerequisite, not an assumed pass. R091 establishes only synthetic action learning and exact continuation.
base_rate_source: R103, R091
effect: At least10% lower held error than both controls and5% advantage over wrong held actions, without future frames in inputs. No estimate of gameplay success or ladder passage.
max_hours: 0.25
codex_budget_pct: 0
p_success: 0.25
stop: All three fixed seeds and both trainable arms finish64 replay uses per admitted row, or first integrity failure or15minutes. No tuning or early stop on held performance; no thinker calls, live game or timing benchmark.
arms:
  - name: learn
    what: Warm-started local motor head from retained150-minute consequence weights, batch16, replay64, AdamW3e-4 and existing dropout/decay.
  - name: frozen
    baseline: q3_body_parent
    what: Registered Dyn stays frozen; the new head at zero local updates is scored beside every trained point. Original full lifetime checkpoint remains unchanged.
  - name: control
    what: Identical warm-start, labels, states, seeds, batches and update count; executed pad prefixes shuffled among training rows within each horizon. Staged action in h0 remains fixed.
command: |
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m scripts.motor_local --parent /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn/body/final.pt --source /home/yezus/agent/runs/lab/Q3-sense-supply/20261027-112023/samples --labels /home/yezus/agent/runs/lab/Q3-sense-supply/20261027-112023/sensors/labels.jsonl --out ../motor --replay 64 --seeds 641040,641041,641042 > ../motor.log 2>&1
---

Launch only after Q3-sense-supply passes its full independent audit. This first exact command is an instrument trace, using retained real experience and the admitted composite sensor. It cannot open the live motor gate. No reviewer coordinates enter replay. Duplicate controls and all rejected clips are excluded. Visual boundary flags throughout each window censor rows. No small-motion filtering is applied.

Each row begins at an exact observation. The already-staged pad executes for0.1s and is already represented in h0; the newly chosen prefix begins at t+1. The0.3s label uses two chosen pads, the1s label nine. All match recorded executed pads. First-frame relative reference position is an input; only later positions supply the label. Full future images select the retrospective landmark, so this does not prove that a fast online sensor can select or keep that landmark. The stationary visual reference is a dynamics instrument, never a new navigation goal. Hypothetical choices minimize its screen distance solely to test the predictor-to-choice path; they are not useful-action or contact claims.

Bodies0..2 supply training rows; body3 is never sampled for updates. Both horizons of a clip stay together. At most ten held clips are available, clustered within one body, so estimates are descriptive and cannot pass B1. Zero, quarter, half and final replay snapshots are scored, without selecting a winner. Each isolated diagnostic checkpoint retains motor weights, optimizer, replay, RNG and budget; sensor/control gates are saved off. Original full weights, optimizers, replay, notebook and saves are retained byte-for-byte.

Prior: lab.py prior credit; R010, R052, R073, R087, R088 and R091. The material difference is verified visible-body/fixed-reference labels at the actual short pad times, plus a predictor whose output reaches candidate costs. If only the scene becomes more predictable, the shuffled and held-action-permutation controls should expose it.
