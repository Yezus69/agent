---
id: Q3-squirrel-practice4
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: Continuing R174's lineage (weights and replays resumed) with 5-minute practice lives instead of 3, so that bodies that enter the castle in about 1.5 minutes have several minutes inside it, the same sense (+1 for a scene new to the life) and the same learner teach the next stretch, so frozen bodies from power-on reach the painting room and enter Bob-omb Battlefield more often as practice grows, without losing castle entries, while the outcome-blind twin does not.
falsifier: In frozen lock-step reads from power-on (actor alone, presses held at 0.75, 48 bodies x 5 game-minutes, seed 9001, evaluator telemetry only) of the 5-minute checkpoints, the learner's painting-room-or-beyond stage before a first death does not rise across checkpoints (one-sided rank slope not positive) or its last four checkpoints pooled exceed its start read by fewer than 6 of 192; or its castle entries before a first death fall below its start read's (forgetting).
primary: Bodies of 48 reaching the painting room and entering Bob-omb Battlefield before their first death within 5 game-minutes of power-on, per checkpoint and arm; beside it castle entries, deaths, water share; during practice own sensed arrivals per body-hour.
base_rate_source: R175
base_rate: 0
effect: R175 real-time read of the starting learner - painting room 5 of 24, Bob-omb Battlefield 1 of 24, castle 11 of 24 within 5 minutes.
exposure_body_hours_per_arm: 0
p_success: 0.4
codex_budget_pct: 0
max_hours: 1.9
stop: The cap (90 live minutes); earlier for a crash, NaN losses or a constraint breach.
arms:
  - name: learn
    what: Q3-squirrel-practice3 learn's final weights and replay (R174), 32 bodies practising from power-on with a game restart every 5 game-minutes, split learner on cuda:0, batch 32 x 64, half of each batch from the stores, focus 0.5, self-imitation 0.05, presses held at 0.75
  - name: control
    what: Q3-squirrel-practice3 twin's final weights and replay with the identical schedule on cuda:1
  - name: frozen
    baseline: squirrel_imitate_s
    what: both starts read at the beginning with the same protocol
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice3/20261028-130200
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0.5 --ratio 8 --envs 32 --minutes 90 --restart-every 5 --keep-min 5 --archive 0 --cap 900000 --gpus 2"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $P/learn/learner.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --shuffle 1 --ckpt $P/twin/learner.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$P/learn/learner.pt,twin_start=$P/twin/learner.pt --envs 48 --minutes 5 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** R174/R175: 97 minutes of the agent's own practice took it from entering the castle in 2-4% of lives to 41-46%, in
real time too, and it began reaching the painting room (5 of 24) and once Bob-omb Battlefield. With 3-minute practice lives and
castle entry at about 1.5 minutes, each life leaves about 1.5 minutes inside the castle; 5-minute lives give the learner time to
find the painting room and the painting from its own play. Nothing else changes: the arrival in a new scene (the course) is
already the paid sense, and the lineage keeps its weights and replays.
