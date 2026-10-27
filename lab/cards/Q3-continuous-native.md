---
id: Q3-continuous-native
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The production shared controller consumes native applied action histories and future observations into continuous consequence updates, and retains those updates across a full checkpoint and natural game restart.
falsifier: No consequence updates in either leg, old replay or optimizer state lost on resume, incomplete intervals admitted, learned or published parameters missing, human/model grading used, or any original lifetime mutation.
primary: Real native rows and shared encoder/recurrent updates in two consecutive one-minute legs; exact replay prefix and increasing update budget across resume. This is a learning integration instrument, not useful action or gameplay improvement.
base_rate: R113 CPU/CUDA persistence checks pass; real native learning path unrun.
base_rate_source: R113
p_success: 0.7
codex_budget_pct: 0
max_hours: 0.25
stop: Two one-minute legs finish or first integrity failure or15minutes. One body. No placement, restore, judge, thinker calls or control promotion. Native test starts only after the offline comparison finishes.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  P=/home/yezus/agent/runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt
  A="--run ../native --learner $P --learner-module couch.agent.body --goals reflex --consequence 1 --point 0 --judge none --sol-audit 0 --film 1 --gpus 2 --envs 1 --minutes 1 --seed 641060 --device cuda:0 --learner-dev cuda:1 --rt 1"
  ~/venvs/gpu/bin/python scripts/drive.py $A --resume 0 > ../first.log 2>&1 || exit 1
  cp ../native/learner.pt ../first.pt
  cp ../native/meta.json ../first_meta.json
  ~/venvs/gpu/bin/python scripts/drive.py $A --resume 1 > ../second.log 2>&1 || exit 1
  cp ../native/learner.pt ../second.pt
  cp ../native/meta.json ../second_meta.json
---

The experiment forks the registered own-play ancestor into an isolated diagnostic lifetime. It never replaces the owner's full continuing lifetime, its notebook, ordinary saves or weights. The second leg resumes the entire first-leg diagnostic learner, optimizer, replay and RNG; the simulator restarts naturally with its ordinary save. No emulator restore occurs.

Both legs use the existing reflex controller to produce their own experience. The consequence pathway learns in the background; its candidate-control switch remains off because offline action sensitivity has not passed. This run cannot establish improving gameplay, goal selection, or a B1 pass. No frozen gameplay comparison is claimed. The original lifetime checkpoint is hashed before and after the instrument.

Each emitted future token map is a machine-produced label from the next observations, not a human or model judgement. Source intervals remain append-only in action_intervals.jsonl and the native input-only history. Replay and optimizer are retained in first.pt and second.pt. Inspect an actual row back to its stored tokens and native durations, and inspect the observed frames before the verdict. No new sensory thresholds are fitted from this run.

The two-minute cap bounds this instrument. After R115, production replay moves to append-only disk segments with immutable checkpoint prefixes; the second run must retain every first-leg row without loading the full replay into memory. This instrument does not establish indefinite unattended operation. Prior: R108 timing integration, R109/R110/R112 broken GPU/persistence instruments, R113 repaired ownership, R010 prediction without control, and R114 continuous-local negative.
