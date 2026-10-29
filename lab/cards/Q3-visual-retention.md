---
id: Q3-visual-retention
question: Q3
kind: instrument
author: codex
charter: 36824df8b90e
hypothesis: The observation-grounded full-model updates from R183 preserve the existing player's ability to enter the castle and course when their saved weights actually play the game.
falsifier: Visual arm enters the castle before first death in at least eight fewer bodies than the unchanged parent, or runtime failures prevent a complete read. Smaller differences are unresolved at this diagnostic size; no positive result passes H5 or a rung.
primary: Castle entries before first death per 32 bodies from power-on within six game-minutes; beside it painting-room and course entries, deaths and stars, with looked-at contact sheets.
base_rate_source: R177
base_rate: 0.8125
effect: Detect gross retention failure of at least eight of 32 castle entries; prior R177 rate 39 of 48 on another seed and checkpoint read protocol is context only, the contemporaneous frozen parent is the comparison.
exposure_body_hours_per_arm: 3.2
p_success: 0.5
codex_budget_pct: 0
max_hours: 0.3
stop: Six game-minutes per body, no updates; stop earlier only for runtime failure or constraint breach. Never extend training based on this read.
arms:
  - name: visual
    what: R183 observation-target continuation at update78533; actor alone, no thinker-written code.
  - name: control
    what: R183 matched auxiliary-action-shuffled continuation at update78533.
  - name: frozen
    baseline: squirrel_practice_castle
    what: Unchanged R177 parent at update78333.
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  R=/home/yezus/agent/runs/lab/Q3-visual-credit/20261028-203632
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../visual --ckpt "$R/visual/learner.pt" --device cuda:0 --gpus 0 --frozen 1 --rt 0 --envs 32 --hours 3.2 --seed 231029 --goals 0 --plan 1 --stick 0.75 --archive 1 --log-every 20 > ../visual.log 2>&1 &
  p1=$!
  sleep 10
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../parent --ckpt "$P" --device cuda:1 --gpus 1 --frozen 1 --rt 0 --envs 32 --hours 3.2 --seed 231029 --goals 0 --plan 1 --stick 0.75 --archive 1 --log-every 20 > ../parent.log 2>&1 &
  p2=$!
  sleep 10
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../control --ckpt "$R/control/learner.pt" --device cuda:2 --gpus 2 --frozen 1 --rt 0 --envs 32 --hours 3.2 --seed 231029 --goals 0 --plan 1 --stick 0.75 --archive 1 --log-every 20 > ../control.log 2>&1 &
  p3=$!
  wait "$p1"
  wait "$p2"
  wait "$p3"
  ~/venvs/gpu/bin/python scripts/ladder.py ../visual --out ../visual_score.json > ../visual_score.log
  ~/venvs/gpu/bin/python scripts/ladder.py ../parent --out ../parent_score.json > ../parent_score.log
  ~/venvs/gpu/bin/python scripts/ladder.py ../control --out ../control_score.json > ../control_score.log
  ~/venvs/gpu/bin/python scripts/squirrel_sheet.py ../visual --out ../visual.jpg
  ~/venvs/gpu/bin/python scripts/squirrel_sheet.py ../parent --out ../parent.jpg
  ~/venvs/gpu/bin/python scripts/squirrel_sheet.py ../control --out ../control.jpg
---

R183 ended the candidate's training at its predeclared budget after the prediction gate failed. This separate, read-only
instrument checks the owner's requested endpoint, actual gameplay of the resulting weights, including possible forgetting.
It is not a continuation of training or an exception to that failed gate. No star, object skill or learning-speed claim is
pre-registered from this sample. No thinker exists in this driver; thinker-written code is off in every arm.

The squirrel real-time driver does not consume the adapter's complete native action intervals (independent review,
runs/reviewer_20261028). Therefore this read deliberately uses aligned lock-step inputs and is not H5 evidence. No timing
benchmark runs beside it. Telemetry is saved by the evaluator and scored only after the frozen play; it never changes inputs,
rewards, sampling, action selection or weights. Natural deaths and persistent game saves only; no restores or placement.
