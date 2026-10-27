---
id: Q3-duration-local
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Correct time composition alone restores held-body action sensitivity in the R114 forward predictor.
falsifier: Any R114 final criterion fails in any seed after changing only the recurrent time rule; or continuation/source integrity fails.
primary: Exactly R114 held prediction MSE and randomized-action pairwise rank after0/25/50/100percent supply, compared with frozen and matched shuffled arms and retained R114 hold curves. Development diagnostic only.
base_rate: R114 final mean MSElearn0.242482,frozen0.243539,shuffled0.242507; rank0.50861vs0.50048.
base_rate_source: R114
effect: R114 bars unchanged;10percent error improvement vs both controls,5percent correct-action advantage,rank0.55and0.05above shuffled.
p_success: 0.1
codex_budget_pct: 0
max_hours: 1
stop: Three paired seeds finish at8replay uses per row, first integrity failure or1hour; no tuning, gameplay or judge.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  SOURCE=/home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn
  for SEED in 641050 641051 641052; do
    ~/venvs/gpu/bin/python -m scripts.continuous_probe "$SOURCE" --out "../learn_$SEED" --device cuda:0 --seed "$SEED" --limit 256 --replay 8 --dynamics ticks > "../learn_$SEED.log" 2>&1 &
    LEARN_PID=$!
    ~/venvs/gpu/bin/python -m scripts.continuous_probe "$SOURCE" --out "../control_$SEED" --device cuda:1 --seed "$SEED" --limit 256 --replay 8 --dynamics ticks --shuffle > "../control_$SEED.log" 2>&1 &
    CONTROL_PID=$!
    wait "$LEARN_PID" || exit 1
    wait "$CONTROL_PID" || exit 1
  done
---

Launch only after Q3-duration-check passes. This is a one-variable intervention on the R114 model: same initial learned ancestor, residual decoder initialization, raw observation supply, samples, update budget, action shuffle, targets and held split. The old split is now diagnostic development data, not a new independent confirmation. Old parent and lifetime states remain unchanged; the repaired checkpoints remain diagnostic. The exact previous real-data trace and new instrument trace jointly cover the path.
