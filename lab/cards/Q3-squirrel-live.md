---
id: Q3-squirrel-live
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: Starting from Q3-squirrel-optimism's last checkpoints (10000 updates) and acting by search on the critic mean (R161, R163), live lock-step play with learning on (exact returns written back along the replay when an own-sensed arrival or death lands, half of each batch from the stored play) makes the learner a better player from power-on within 45 minutes, and its shuffled-outcome twin does not improve the same way.
falsifier: In frozen lock-step reads with search from power-on (16 bodies x 3 game-minutes, seed 9001, evaluator telemetry only), learn's last live checkpoint (32 bodies) reaches the castle before its first death in no more bodies than learn's start read the same way, or the twin's last live checkpoint improves on its own start by as much.
primary: Bodies (of 16) inside the castle before their first death within 3 game-minutes of power-on, frozen lock-step reads of every 5-minute live checkpoint of each arm, plus the Bob-omb Battlefield stage; own-sensed arrivals and deaths per live body-hour in each arm (the agent's own play, not the evaluator's).
base_rate_source: R159
base_rate: 0
effect: Each arm's start (Q3-squirrel-optimism 10000 updates) is read first in the same protocol; R163 mean-ranked search there gave learners castle 3/64 door 3/64 deaths 12, twins castle 0/64 door 2/64.
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 0
max_hours: 1.25
stop: The cap; earlier for a crash, NaN losses or a constraint breach.
arms:
  - name: learn
    what: squirrel S resumed from Q3-squirrel-optimism learn (seed 41) last checkpoint, 45 min of live lock-step learning, 16 bodies rendering on GPU 2, learner on cuda:0, acting by search (plan 32, explore 0.2), curiosity 0.01, own events replayed with priority, game restart every 10 game-minutes (save kept)
  - name: control
    what: the twin resumed from Q3-squirrel-optimism twin (seed 41) last checkpoint, identical schedule on cuda:1, outcome targets from independent pools, replay focus outcome-blind
  - name: frozen
    baseline: squirrel_imitate_s
    what: read in Q3-squirrel-exact in the same protocol
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  X=/home/yezus/agent/runs/lab/Q3-squirrel-optimism/20261028-065120
  A="--offline 0 --old 0.5 --focus 0.25 --batch 16 --ratio 16 --envs 16 --gpus 2 --minutes 45 --restart-every 10 --keep-min 5 --labels $L --plan 32 --plan-q 0 --explore 0.2 --goals 0 --beta 0.01 --kappa 0.01 --seed 21"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $X/learn/parent.pt --device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --ckpt $X/twin/parent.pt --shuffle 1 --device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$X/learn/parent.pt,twin_start=$X/twin/parent.pt --envs 32 --minutes 3 --device cuda:2 --gpus 2 --seed 9001 --plan 32 --plan-q 0 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1 $p2
  touch ../TRAINED
  wait $p3
  Q="--rt 1 --frozen 1 --envs 16 --minutes 5 --gpus 2 --seed 9001 --goals 0 --plan 32 --kappa 0.01 --archive 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../rt_learn_live $Q --ckpt ../learn/learner.pt --device cuda:0 > ../rt_learn_live.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../rt_twin_live $Q --ckpt ../twin/learner.pt --device cuda:1 > ../rt_twin_live.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../rt_learn_offline $Q --ckpt $X/learn/parent.pt --device cuda:0 > ../rt_learn_offline.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../rt_parent $Q --ckpt /home/yezus/agent/runs/lab/Q3-squirrel-imitate/20261027-221409/learn/parent.pt --device cuda:1 > ../rt_parent.log 2>&1 &
  wait
  for k in learn_live twin_live learn_offline parent; do ~/venvs/gpu/bin/python scripts/ladder.py ../rt_$k --hours wall --out ../rt_ladder_$k.json > ../rt_ladder_$k.log 2>&1 || true; ~/venvs/gpu/bin/python scripts/squirrel_sheet.py ../rt_$k --out ../rt_$k.jpg || true; done
---

**Why.** The owner: the system must keep learning from its own play, not only from stored play. This is the loop running live:
own senses mark arrivals and deaths, the exact discounted return is written back along the replay at that moment, the critic and
the self-imitation weights pick it up on the next updates, and every 5 minutes a frozen copy is read from power-on by the
evaluator (never seen by the agent).
