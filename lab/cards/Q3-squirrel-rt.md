---
id: Q3-squirrel-rt
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: R174's practised learner keeps its gain when played frozen in real time on the real-time fleet (H5, frame-to-pad latency reported), on a new seed and with 5 game-minutes per body - it enters the castle before a first death far more often than its own starting weights and the outcome-blind twin, and some bodies reach the painting room or Bob-omb Battlefield.
falsifier: In real-time frozen reads from power-on (actor alone, presses held at 0.75, 24 bodies x 5 minutes, seed 9101, evaluator telemetry only), the final learner enters the castle before a first death in no more than 6 more of 24 bodies than its starting weights, or capture-to-pad p99 exceeds 100 ms.
primary: Bodies of 24 inside the castle before their first death within 5 minutes of power-on, per checkpoint; beside it the painting room and Bob-omb Battlefield stages, deaths, water share, capture-to-pad p50/p99 and frame age.
base_rate_source: R174
base_rate: 0
effect: R174 lock-step reads - learner start 1 of 48, last four checkpoints 78 of 192; twin last four 0 of 192.
exposure_body_hours_per_arm: 0
p_success: 0.75
codex_budget_pct: 0
max_hours: 0.5
stop: The cap; earlier for a crash.
arms:
  - name: learn
    what: Q3-squirrel-practice3 learn's final weights (learner.pt, 97 live practice minutes in all), real-time fleet on cuda:0
  - name: control
    what: Q3-squirrel-practice3 twin's final weights on cuda:2
  - name: frozen
    baseline: squirrel_imitate_s
    what: the learner's starting weights for practice3 (Q3-squirrel-clone learn learner.pt) on cuda:1
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice3/20261028-130200
  K=/home/yezus/agent/runs/lab/Q3-squirrel-clone/20261028-113343
  R="--frozen 1 --rt 1 --envs 24 --hours 2.0 --seed 9101 --goals 0 --archive 1 --plan 1 --stick 0.75 --log-every 15"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../rt_learn $R --ckpt $P/learn/learner.pt --device cuda:0 --gpus 0 > ../rt_learn.log 2>&1 &
  p1=$!
  sleep 20
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../rt_start $R --ckpt $K/learn/learner.pt --device cuda:1 --gpus 1 > ../rt_start.log 2>&1 &
  p2=$!
  sleep 20
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../rt_twin $R --ckpt $P/twin/learner.pt --device cuda:2 --gpus 2 > ../rt_twin.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  wait $p3
  ~/venvs/gpu/bin/python scripts/ladder.py ../rt_learn ../rt_start ../rt_twin --hours wall --out ../rt_ladder.json > ../rt_ladder.log 2>&1
  for x in rt_learn rt_start rt_twin; do ~/venvs/gpu/bin/python scripts/squirrel_sheet.py ../$x --out ../$x.jpg; done
---

**Why.** R174 is the first time the agent's own practice made a clearly better player (frozen castle entries from power-on
1 of 48 -> 16-22 of 48, lock-step). The charter counts a result only from frozen play paced in real time on the real-time
fleet with frame-to-pad latency reported (H5); this card is that read, on a seed none of the earlier reads used, with 5 minutes
per body so the next stretch (painting room, Bob-omb Battlefield) can show.
