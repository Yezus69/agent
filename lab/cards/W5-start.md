---
id: W5-start
question: Q4
kind: instrument
author: claude-fable-5-2
charter: c4e53746f436
hypothesis: The new actor, after only copying the old policy's pads from recorded play (W1), plays like the old policy when it is run by itself from power-on - it enters the castle and reaches the course at about the old policy's rate
falsifier: over 25 minutes from power-on its course share is under a third of the old policy's (0.27-0.30 in the first 20 minutes, O103-dump b09a and b09d) or its net travel per 30 s is no higher than a random pad's (median about 900) - then copying the pads did not carry the behaviour over and the main arm starts from less than was thought
primary: share of ticks by level, course share, net travel per 30 s, path height held, deaths, coins (scripts/watch.py --moved; telemetry for reads only); one sheet of frames
base_rate: the old policy frozen from power-on - course share 0.27-0.30 in its first 20 minutes, net travel per 30 s median 1,270-1,370
base_rate_source: R553
max_hours: 0.6
codex_budget_pct: 0
p_success: 0.5
stop: the planned end at 25 minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  W=/home/yezus/agent/runs/lab/W1-world/20261110-124325/fit/world.pt
  test -f $W || { echo "missing $W"; exit 1; }
  ~/venvs/gpu/bin/python scripts/act.py --run $LAB_RUN/a0 --frozen $W --envs 24 --minutes 25 --device cuda:1 --gpus 1 --seed 41 --archive 1 > $LAB_RUN/a0.log 2>&1
---
11-10, D065. A frozen read of the main arm's starting point: the world model and actor exactly as W1 left them, 24
bodies from power-on with fresh saves, no learning. It is the copy to hold every later checkpoint of the main arm
against, and the first check that copying the recorded pads into the new actor carried the old behaviour over.
