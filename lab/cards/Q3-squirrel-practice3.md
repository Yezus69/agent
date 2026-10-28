---
id: Q3-squirrel-practice3
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: Continuing R170's live phase (both arms' weights and replays resumed), deliberate practice from power-on with self-imitation of fresh decisions that beat the critic (held presses 0.75, credit cut at deaths, half of each batch from the stored own play) keeps raising the learner's frozen castle entries over 80 more minutes while the outcome-blind twin stays flat, so the learning curve that R170 began (learner 3, 0, 4 of 48 vs twin 0, 0, 0 in its first 17 live minutes) continues.
falsifier: In frozen lock-step reads from power-on (actor alone, presses held at 0.75, 48 bodies x 3 game-minutes, seed 9001, evaluator telemetry only) of the 5-minute checkpoints, the learner's castle entries before a first death do not rise across its checkpoints (one-sided rank slope not positive), or its last four checkpoints pooled do not exceed the twin's last four pooled by at least 8 of 192.
primary: Bodies of 48 inside the castle before their first death within 3 game-minutes of power-on, per checkpoint and arm; beside it the door stage, Bob-omb Battlefield entries, deaths, water share; during practice the agent's own sensed arrivals and deaths per body-hour.
base_rate_source: R170
base_rate: 0
effect: R170's live phase - learner 3, 0, 4 of 48 (7 of 144) vs twin 0 of 144 in 17 minutes; both starts read again here.
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 0
max_hours: 1.75
stop: The cap (80 live minutes); earlier for a crash, NaN losses or a constraint breach.
arms:
  - name: learn
    what: Q3-squirrel-clone learn's live weights and replay (offline self-imitation of stored successes, then 17 live minutes), 32 bodies practising from power-on (restart every 3 game-minutes), split learner on cuda:0, batch 32 x 64, half of each batch from the stores, focus 0.5, self-imitation 0.05
  - name: control
    what: Q3-squirrel-clone twin's live weights and replay with the identical schedule on cuda:1; pooled targets, outcome-blind focus and random-row imitation of equal strength
  - name: frozen
    baseline: squirrel_imitate_s
    what: both starts read at the beginning with the same protocol
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  K=/home/yezus/agent/runs/lab/Q3-squirrel-clone/20261028-113343
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0.5 --ratio 8 --envs 32 --minutes 80 --restart-every 3 --keep-min 5 --archive 0 --cap 900000 --gpus 2"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $K/learn/learner.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --shuffle 1 --ckpt $K/twin/learner.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$K/learn/learner.pt,twin_start=$K/twin/learner.pt --envs 48 --minutes 3 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** Every one-shot mechanism tried today failed to make a better player on its own: live self-imitation from random
successes (R169), offline imitation of stored successes (R170, runs at the castle and into the moat), and a place-map navigator
(R171-R172: the map learned some layout and pulled bodies to the door once, but its progress critic did not discriminate presses,
and a toy check shows the map does not order positions reliably). The one signal that kept separating the arms was practice
itself: R166 (castle 8/128 vs 3/256) and R170's live phase (7/144 vs 0/144, stopped at 17 minutes). This card measures whether
that keeps rising when the same lineage practises 80 more minutes, as a learning curve against its twin.
