---
id: W6-scratch
question: Q4
kind: instrument
author: claude-fable-5-2
charter: c4e53746f436
hypothesis: Continued from W3-scratch's weights on the same code as the main arm (curiosity's value now runs on past a death), the agent that was given nothing keeps gaining purposeful movement from power-on - further per half minute, into the castle, into a course - by its world model's uncertainty alone
falsifier: after 3 more hours net travel per 30 s and the levels reached are no higher than W3-scratch's first 20 minutes (a random pad - median about 930, castle grounds only); or the loop does not hold up
primary: by half hour - net travel per 30 s, levels reached and course time (telemetry, for reads only), deaths, coins, stars; actor entropy, curiosity bonus, critic values, world-model losses, per-part gradients; a sheet of frames at each read
base_rate: W3-scratch - first 20 game-minutes net travel median 924-944 and castle grounds only; by game-minute 20-25 median 1,136-1,247 and the first body inside the castle
base_rate_source: R553
max_hours: 240
codex_budget_pct: 0
p_success: 0.4
stop: a crash or a broken part; otherwise it runs until its STOP files are touched (each actor directory and the pool)
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=~/venvs/gpu/bin/python
  W=/home/yezus/agent/runs/lab/W3-scratch/20261110-125759/pool/world.pt
  A=/home/yezus/agent/runs/agent/scratch
  test -f $W || { echo "missing $W"; exit 1; }
  mkdir -p $A/pool $A/saves
  test -f $A/pool/world.pt || cp $W $A/pool/world.pt
  rm -f $A/pool/STOP
  $P scripts/learn.py --out $A/pool --online 1 --gb 12 --warm 50000 --minutes 14390 --every 1000 --device cuda:0 > $LAB_RUN/learn.log 2>&1 &
  for k in 0 1 2; do
    $P scripts/act.py --run $LAB_RUN/a$k --pool $A/pool --name a$k --saves $A/saves/a$k --envs 24 --minutes 14400 --device cuda:1 --gpus 1 --seed $((51 + k)) --archive $((k == 0)) > $LAB_RUN/a$k.log 2>&1 &
  done
  wait
---
11-10, D065. The agent from nothing, continued: W3-scratch's network (kept from now on in runs/agent/scratch/pool, with
saves in runs/agent/scratch/saves) on the code the main arm runs. It is the general case - a new game has no recorded
play to start from - and the control for the main arm: what the same learner does without the old policy's behaviour.
No recorded play, no copied pads, no telemetry in the loop.
