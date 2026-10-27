---
id: Q3-motion-control-native
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The retained R128 motion learner can steer continuously, continue learning across ordinary restarts, and run a frozen eight-body read without any human or model grades.
falsifier: No actual pad changes, lost old replay or statistics, action/observation mismatch, a frozen update, future information used to pick a pad, or the eight-body controller cannot sustain 10Hz.
primary: Two one-minute continuing learning legs and one-minute eight-body frozen read; exact pad trace, learned-state continuity and capture-to-pad latency.
base_rate_source: R128
p_success: 0.65
codex_budget_pct: 0
max_hours: 0.3
stop: Both one-minute legs and frozen read complete; stop for integrity failure, constraint breach or18minutes. No stopping for a flat or negative result.
command: |
  set -e
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  ROOT=/home/yezus/agent
  LIFE=$ROOT/runs/lab/Q3-motion-native/20261027-142927/native
  ~/venvs/gpu/bin/python scripts/motion_control.py prepare "$LIFE/learner.pt" ../sealed
  A="--run $LIFE --learner ../sealed/parent.pt --learner-module couch.agent.body --goals reflex --consequence 1 --motion-control 1 --motion-goals ../sealed/goals.npz --point 0 --judge none --sol-audit 0 --film 1 --gpus 2 --envs 1 --minutes 1 --seed 641330 --device cuda:0 --learner-dev cuda:1 --rt 1 --resume 1"
  ~/venvs/gpu/bin/python scripts/drive.py $A > ../first.log 2>&1
  cp "$LIFE/learner.pt" ../first.pt
  ~/venvs/gpu/bin/python scripts/drive.py $A > ../second.log 2>&1
  cp "$LIFE/learner.pt" ../second.pt
  ~/venvs/gpu/bin/python scripts/drive.py --run ../frozen --learner ../second.pt --learner-module couch.agent.body --goals reflex --consequence 1 --motion-control 1 --motion-goals ../sealed/goals.npz --point 0 --judge none --sol-audit 0 --film 1 --gpus 2 --envs 8 --minutes 1 --seed 713021 --device cuda:0 --learner-dev cuda:1 --rt 1 --resume 0 --frozen 1 > ../frozen.log 2>&1
---

The existing R128 lifetime, ordinary save and replay are continued in their original directory; its prior immutable first.pt and second.pt remain preserved. No model or game state is reset. The original Q3-point lifetime is untouched. All eight frozen bodies begin naturally on new seeds, with no thinker, thinker-written controller or judge. Frozen sensing supplies context and audit outcomes only. The goal repertoire is sealed before training, sampled without labels, and identical for future parent/learned/shuffled comparisons. This is a first-window instrument; it cannot establish gameplay improvement or pass B1.
