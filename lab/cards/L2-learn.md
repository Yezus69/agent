---
id: L2-learn
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With task rewards weighted above novelty (coin +0.2, star +20, death -2, place novelty 0.2), smaller PPO steps (lr 1e-4, two segments per update) and a 0.999 discount, the lean agent's frozen play from power-on improves over its warm-start copy within 20 minutes of its own play, held near its warm start by a KL anchor on live and rehearsed own play - more coins per body-hour and more ground covered in the course, with no more deaths and no fewer course entries.
falsifier: Any of - a crash or NaN; the last two checkpoints' frozen reads (seed 9001, 48 bodies x 6 game-minutes) below the warm-start copy's read in coins per body-hour; deaths per body-hour above 1.5 times the copy's; course entries before a first death below 80 percent of the copy's; surgery showing dead units above 10 percent or no credit before coins.
primary: none - an instrument; coins per body-hour and course grid cells in frozen reads of each 10-minute checkpoint beside the warm-start copy, deaths and course entries beside them
p_success: 0.45
max_hours: 2
codex_budget_pct: 0
stop: 20 live minutes and the reads of every checkpoint; earlier only for a crash or a constraint breach
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  F=/home/yezus/agent/runs/lab/L0-fit/20261031-180224/fit
  H=/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit
  A="--reader $H/reader.pt --place $F/place.pt --gpus 2"
  ~/venvs/gpu/bin/python scripts/lean.py --run $LAB_RUN/learn --init $F/bc.pt --envs 64 --minutes 20 --seed 1 --keep-min 5 $A --device cuda:1 --learn-device cuda:0 > $LAB_RUN/learn.log 2>&1 &
  p=$!
  sleep 20
  ~/venvs/gpu/bin/python scripts/lean_watch.py --out $LAB_RUN/watch --run $LAB_RUN/learn --until $LAB_RUN/learn/meta.json --ref bc=$F/bc.pt $A --device cuda:2 > $LAB_RUN/watch.log 2>&1 &
  w=$!
  wait $p
  wait $w
---

Owner override D040. Changed against L1-trace's 15 live minutes (where novelty was about 10 times the task in the update, stick entropy
rose 1.7 -> 2.2 nats and deaths rose): the reward weights above, lr 1e-4 instead of 2.5e-4, two 64-tick segments of all 64 bodies per
update, entropy bonuses 0.003 / 0.001 / 0.001, KL stop 0.02, discount 0.999 for the task stream, and the counter reader v2 (multi-digit
coins). Telemetry is written for evaluation only.

Added after L1-trace's frozen read (course before a first death 0/48 after 15 learning minutes, warm start 43/48; A pressed 66 percent,
camera 41-47 percent): the learner forgot the castle walk while most bodies were in the course. Now a frozen copy of the warm start
anchors the policy by KL(policy || anchor) at weight 0.5 on every live minibatch and on 8 rehearsed 64-tick sequences of the old
agent's own play per minibatch (they cover the castle walk); entropy bonuses off; 40 value-only updates first.
