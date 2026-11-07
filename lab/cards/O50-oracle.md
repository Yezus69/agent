---
id: O50-oracle
question: Q4
kind: instrument
diagnostic: oracle
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Rung B0 for the closed-form actor-critic once deaths cost only the lost life. R467 paid each pound 3.0 from telemetry and the learner still pounded half as often as its shuffled twin, deaths fell 44 percent and it kept away from the post; a critic fit on stored play without the fixed -1 per death rates the post area above the course. If the -1 per death and not the learner blocks the pound, the same oracle with --death-cost 0 makes the solve arm pound the post more within the hour than the same learner with the oracle pays credited to another body's decisions
falsifier: in minutes 30-60 the oracle-solve arm's pound landings on the post are at most 1.3 times the shuffled arm's - then the fear is not the only block and the learner or the exposure blocks; an instrument failure (a crash, no solve, fewer than 8 oracle pays in either arm)
primary: pound landings on the post in minutes 30-60 (telemetry, scripts/post_read.py tick list split at the tick of minute 30), oracle-solve against oracle-shuffled, both seed 9191 from the start network, lock-step, 32 bodies each. With the -1 per death at the same seed (R467) 4 and 8. Beside it stake-top seconds and episodes, course time within 1,000 u of the post, lives with 2 or more pounds, deaths, coins, stars, the oracle's pays by 15 minutes
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.45
stop: instrument failures only; the planned end at 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  F="--frozen 1 --envs 32 --minutes 60 --seed 9191 --archive 1 --ckpt $S --ev-pay 0 --write 100 --write-progress 0 --oracle-pound 3 --death-cost 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/solve --device cuda:0 --gpus 0 $F > $LAB_RUN/solve.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuffled --device cuda:1 --gpus 1 $F --write-shuffle 1 > $LAB_RUN/shuffled.log 2>&1 &
  wait
  for r in solve shuffled; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-07, 0 Codex, D059 (the owner: "Bro just figure it out, I want results"). One change against O49-oracle (R467): --death-cost 0,
so a sensed death or a lost-body reset pays nothing; a death still ends the life in the critic, so it costs the value of the life
it ends. Quarantined (H1, D004): the solved layers of both arms are never an input, label, reward, threshold, baseline or parent
of anything; the result answers B0 for this learner and passes no rung. Runs beside O51-hud0 on the PRO 5000.
