---
id: Q3-squirrel-practice6
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: With the new-scene sense no longer farmable (a scene pays only if it looks unlike every view seen earlier in the life, sampled every 2 s, not only the views at fades), R177's lineage stops collecting repeat lobby payments and spends its practice pushing to scenes it has not reached, turning painting room visits into Bob-omb Battlefield entries, so frozen bodies from power-on enter the course more often as practice grows, without losing castle or painting-room reach, while the outcome-blind twin does not.
falsifier: In frozen lock-step reads from power-on (actor alone, presses held at 0.75, 48 bodies x 6 game-minutes, seed 9001, evaluator telemetry only) of the 5-minute checkpoints, the learner's Bob-omb Battlefield entries before a first death do not rise across checkpoints (one-sided rank slope not positive) or its last four checkpoints pooled exceed four times its start read by fewer than 6 of 192; or its castle or painting-room reach falls below its start read's (forgetting).
primary: Bodies of 48 entering Bob-omb Battlefield before their first death within 6 game-minutes of power-on, and (instrument check) paid castle arrivals per practice life by the evaluator's level after each fade, which should fall to about 1, per checkpoint and arm; beside it castle entries, deaths, water share; during practice own sensed arrivals per body-hour.
base_rate_source: R177
base_rate: 0
effect: R177 - last four checkpoints castle 124/192, painting room 89/192, Bob-omb Battlefield 5/192 within 6 game-minutes; practice paid 1.6 castle arrivals per life (1,705 of 2,123 paid arrivals).
exposure_body_hours_per_arm: 0
p_success: 0.45
codex_budget_pct: 0
max_hours: 2
stop: The cap (90 live minutes); earlier for a crash, NaN losses or a constraint breach.
arms:
  - name: learn
    what: Q3-squirrel-practice5 learn's final weights and replay (R177), with scene snapshots every 2 s in the new-scene sense, 32 bodies practising from power-on with a game restart every 6 game-minutes, split learner on cuda:0, batch 32 x 64, half of each batch from the stores, focus 0.5, self-imitation 0.05, presses held at 0.75
  - name: control
    what: Q3-squirrel-practice5 twin's final weights and replay with the identical schedule and sense on cuda:1
  - name: frozen
    baseline: squirrel_imitate_s
    what: both starts read at the beginning with the same protocol
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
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

**Why.** R177: the lineage's castle and painting-room reach kept rising (last checkpoint 39 and 27 of 48) but course entries
did not, and the evaluator's levels showed the new-scene sense being farmed - 1.6 paid castle arrivals per life, because walking
back into the lobby from the courtyard shows lobby views unlike the few views the sense kept (the life's start, each arrival and
each scene left at a fade). The sense now also keeps a snapshot of the view every 2 s outside fades (couch/agent/climb.py Sense
every=20; scripts/squirrel.py), so a return to anywhere walked through earlier in the life does not pay; a plumbing check on fake
frames shows the old sense paying such a return and the new one not. No threshold changed and no telemetry was used to set it.
