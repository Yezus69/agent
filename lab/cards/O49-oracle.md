---
id: O49-oracle
question: Q4
kind: instrument
diagnostic: oracle
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Rung B0 for the closed-form actor-critic (R466). If what blocks the pound is the outcome sense and not the learner, then paying each pound landing on the Chain Chomp's post 3.0 from telemetry (a quarantined diagnostic oracle, D004) into the same critic beside the HUD pays and deaths makes the learner pound the post more within the hour than the same learner with the same oracle pays credited to another body's decisions
falsifier: in minutes 30-60 the oracle-solve arm's pound landings on the post are at most 1.3 times the shuffled arm's - then even the true outcome does not teach this learner the pound in an hour of its own play and the learner or the exposure blocks; an instrument failure (a crash, no solve, fewer than 10 oracle pays in either arm)
primary: pound landings on the post in minutes 30-60 (telemetry, scripts/post_read.py tick list split at the tick of minute 30), oracle-solve against oracle-shuffled, both seed 9191 from the start network, lock-step, 32 bodies each. Without the oracle at the same seed (R466) 17 and 22 landings over the whole hour. Beside it stake-top seconds and episodes, course time within 1,000 u of the post, lives with 2 or more pounds, deaths, coins, stars, the oracle's pays by 15 minutes
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.4
stop: instrument failures only; the planned end at 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  F="--frozen 1 --envs 32 --minutes 60 --seed 9191 --archive 1 --ckpt $S --ev-pay 0 --write 100 --write-progress 0 --oracle-pound 3"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/solve --device cuda:0 --gpus 0 $F > $LAB_RUN/solve.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuffled --device cuda:1 --gpus 1 $F --write-shuffle 1 > $LAB_RUN/shuffled.log 2>&1 &
  wait
  for r in solve shuffled; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-07 10:50, 0 Codex, the owner's "Yes, run it". One change against O48-solve (R466): the oracle pay. Quarantined (H1, D004):
the solved layers of both arms are never an input, label, reward, threshold, baseline or parent of anything; the result answers
B0 for this learner and passes no rung. --ev-pay 0, so no event head pays (R457's confound). In frozen-write runs the oracle pay
enters the critic as a counter pay (scripts/one.py), so --write-progress 0 keeps it.
