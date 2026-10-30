---
id: Q3-capture-check
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: The new frame capture (scripts/squirrel.py --frames 1) saves one 256x192 frame per body per game-second under the tick of the evaluator's telemetry row that describes the same game state, so frames can be joined to telemetry for Step 1 of lab/proposals/2026-10-29-one-learner.md.
falsifier: On a labelled sheet of 20 captured frames from this run (scripts/frames.py, chosen across zones), any frame shows a place other than its joined telemetry zone (castle grounds, castle door, castle, painting room, course), or the frame count is not one per body per 10 ticks.
primary: Frames whose picture matches their joined telemetry zone, of 20 looked at; frames saved per body per 10 ticks.
p_success: 0.85
codex_budget_pct: 0
max_hours: 0.5
stop: The run ends by itself after 3 game-minutes per body; earlier only for a crash.
arms:
  - name: read
    what: R177's final weights (squirrel_practice_castle) played frozen from power-on with the frozen-read settings of R218 (lock-step, presses held at 0.75, no camera buttons, plan 1), 16 bodies x 3 game-minutes, seed 9001, with the frame capture on
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read --frozen 1 --rt 0 --envs 16 --hours 0.8 --ckpt $P/learn/learner.pt --device cuda:2 --gpus 2 --seed 9001 --goals 0 --archive 0 --size S --kappa 0.01 --plan 1 --plan-q 0 --log-every 15 --no-camera 1 --stick 0.75 --frames 1 > ../read.log 2>&1
---

**Why.** Step 1 of the one-learner plan scores gpt-6.1-terra on pairs of the agent's own frames whose progress is known from the
evaluator's telemetry. The join of frame to telemetry is new code; the owner's rule is that every new component runs on real game
frames before a launch (R217). This card runs it on 16 frozen bodies for 3 game-minutes; the 20 frames are looked at beside their
telemetry before the capture card (Q3-capture) is launched.
