---
id: Q3-squirrel-practice5
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: Continuing R176's lineage (weights and replays resumed) with 6-minute practice lives, the same sense and learner turn the painting room visits (18-28 of 48) into Bob-omb Battlefield entries, so frozen bodies from power-on enter the course more often as practice grows, without losing castle or painting-room reach, while the outcome-blind twin does not.
falsifier: In frozen lock-step reads from power-on (actor alone, presses held at 0.75, 48 bodies x 6 game-minutes, seed 9001, evaluator telemetry only) of the 5-minute checkpoints, the learner's Bob-omb Battlefield entries before a first death do not rise across checkpoints (one-sided rank slope not positive) or its last four checkpoints pooled exceed four times its start read by fewer than 6 of 192; or its castle or painting-room reach falls below its start read's (forgetting).
primary: Bodies of 48 entering Bob-omb Battlefield before their first death within 6 game-minutes of power-on, per checkpoint and arm; beside it castle entries, deaths, water share; during practice own sensed arrivals per body-hour.
base_rate_source: R176
base_rate: 0
effect: R176 - the starting learner's last four checkpoints reached the painting room in 76 of 192 and Bob-omb Battlefield in 8 of 192 within 5 game-minutes.
exposure_body_hours_per_arm: 0
p_success: 0.45
codex_budget_pct: 0
max_hours: 2
stop: The cap (90 live minutes); earlier for a crash, NaN losses or a constraint breach.
arms:
  - name: learn
    what: Q3-squirrel-practice4 learn's final weights and replay (R176), 32 bodies practising from power-on with a game restart every 6 game-minutes, split learner on cuda:0, batch 32 x 64, half of each batch from the stores, focus 0.5, self-imitation 0.05, presses held at 0.75
  - name: control
    what: Q3-squirrel-practice4 twin's final weights and replay with the identical schedule on cuda:1
  - name: frozen
    baseline: squirrel_imitate_s
    what: both starts read at the beginning with the same protocol
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice4/20261028-143348
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0.5 --ratio 8 --envs 32 --minutes 105 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $P/learn/learner.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --shuffle 1 --ckpt $P/twin/learner.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$P/learn/learner.pt,twin_start=$P/twin/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** R176: with 5-minute lives the lineage learned the painting room (7 -> 18-28 of 48 before a first death) and began
entering Bob-omb Battlefield (1-3 of 48 per read from about 40 minutes on) while keeping the castle (23 -> 28-35). The painting jump
is the next act; 6-minute lives give bodies that reach the painting room in 3-4 minutes time to try it in every life. Nothing else
changes.
