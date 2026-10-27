---
id: Q3-continuous-local
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Updating the shared visual encoder and timed action recurrence from raw own-observation consequences learns action-sensitive predictions on withheld bodies beyond frozen and action-shuffled copies.
falsifier: A timing or future-input leak, lost continuation, mutation of the original lifetime, or failure in any of three seeds of the final learned predictor to improve held MSE by10% over both frozen and shuffled controls and by5% over its wrong-action input. Additionally the executed randomized candidate must beat distinct alternatives in at least55% of within-state pairs and exceed the shuffled learner by5percentage points. Choices changing without these effects are insufficient.
primary: Frozen checkpoint visual-feature prediction MSE and within-state randomized-action retrieval on bodies3 and7; curves after0,25,50,100percent of the declared own-experience supply. This is a causal-dynamics instrument, not a gameplay rate or B1 claim.
base_rate: R107 real motor head failed held transfer, learned58.086px versus frozen57.019px. Here unchanged-frame feature prediction and chance pairwise rank0.5 are measured at time zero, not assumed equivalent to the old metric.
base_rate_source: R107
effect: At least10percent lower held feature MSE against both controls,5percent wrong-action advantage, and5percentage-point rank advantage over shuffled above0.55.
p_success: 0.2
codex_budget_pct: 0
max_hours: 2
stop: Three registered seeds and both trainable arms finish8replay uses per admitted row, or first integrity failure, hardware failure, or2hours. No tuning, seed selection, human/model grading, game launches or thinker calls.
arms:
  - name: learn
    what: Retained Dyn visual encoder and action recurrence plus new zero-initialized residual visual decoder; own randomized applied actions train against actual future DINO token maps. Entire new encoder/recurrence/decoder path updates; existing lifetime parent retained.
  - name: frozen
    baseline: q3_body_parent
    what: Identical retained Dyn and zero-update new consequence model; unchanged-frame predictions scored beside each subsequent frozen checkpoint. Same registered ancestor as the continuing lifetime, which is separately hashed.
  - name: control
    what: Same initialization, training rows, sample indexes and update budget; only candidate action suffixes shuffled within equal-length batches. Staged first pad, observation, target and durations stay fixed. Separate shuffle RNG cannot change replay sampling.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  SOURCE=/home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn
  for SEED in 641050 641051 641052; do
    ~/venvs/gpu/bin/python -m scripts.continuous_probe "$SOURCE" --out "../learn_$SEED" --device cuda:0 --seed "$SEED" --limit 256 --replay 8 > "../learn_$SEED.log" 2>&1 &
    LEARN_PID=$!
    ~/venvs/gpu/bin/python -m scripts.continuous_probe "$SOURCE" --out "../control_$SEED" --device cuda:1 --seed "$SEED" --limit 256 --replay 8 --shuffle > "../control_$SEED.log" 2>&1 &
    CONTROL_PID=$!
    wait "$LEARN_PID" || exit 1
    wait "$CONTROL_PID" || exit 1
  done
---

The exact command is first run as this instrument. Full trace is retained in every report and checkpoint. Source was paced lock-step: each applied pad governed0.1 simulation seconds. Native mixed-duration consumption has separate production falsifiers; this source does not establish native real-time learning or latency.

Read-only extraction found3394 randomized clips with complete fixed prefixes. Select256clips per body using seed641050 before inspecting outcomes; bodies0,1,2,4,5,6 give1536training clips/3072rows and bodies3,7 give512held clips/1024rows. Both0.3s and1.0s horizons of a clip remain in the same split. Training supply arrives chronologically at25,50,100percent marks; no held row enters any update. Both held bodies are insufficient for a general gameplay claim; all curves are descriptive diagnostics. No omitted failed action or unsuccessful attempt is selected by a score. Only reset/cut/death boundaries, missing inputs, timing integrity and candidate-execution mismatch exclude a clip.

The current observation is t, preceding frames are t-2,t-1,t, past pads t-2,t-1, and predicted pads start with the already staged pad at t. Candidate prefixes start at t+1. Targets are observations t+3 and t+10. All candidate actions in the compared prefix were chosen before those outcomes; the unexecuted20-tick suffix is excluded. The future observation is a label and a retrospective goal for the action-retrieval diagnostic, never an input to the predictor. Retrieval is not proof that a useful future goal could have been selected online.

Prior: R010 prediction did not improve control; R019 camera novelty exploitation; R052 action-indifferent hindsight; R087 actual-prefix and frozen-feature defects; R107 head overfit. Unlike those local head updates, this path re-encodes observation replay and updates the temporal visual representation; no semantic, body-box, fixed-reference or judge label is used. The old own Foot model is an input only, inherited from the parent. No telemetry enters selection, targets or losses.

Each checkpoint preserves model, optimizer, raw observation replay, replay/shuffle RNG, update budget and parent hash. A separate continuation copy tests the exact next update, then is discarded as an in-memory test branch; original saved checkpoints and the owner's lifetime remain unchanged. Live consequence control remains disabled. If this instrument fails, it does not authorize a gameplay learning claim or autonomous remembered-goal rollout.
