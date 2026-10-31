---
id: L1-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The lean agent runs end to end - 64 bodies in lock-step, its own screen senses writing coin, star and death rewards and place novelty into 64-tick segments, a PPO learner on the other GPU updating and publishing weights - and its warm start plays from power-on like the old agent it copied.
falsifier: A crash or NaN; no learner updates; rewards never written or more than 5 percent late; segments waiting on the learner more than half the wall time; the warm start's frozen read entering the course before a first death in fewer than half the bodies.
primary: none - an instrument; steps per second, learner updates, rewards written, the frozen read of the warm start and of the 15-minute learner
p_success: 0.5
max_hours: 1.5
codex_budget_pct: 0
stop: the planned reads; earlier only for a crash or a constraint breach
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  F=/home/yezus/agent/runs/lab/L0-fit/20261031-180224/fit
  A="--reader $F/reader.pt --place $F/place.pt --gpus 2"
  ~/venvs/gpu/bin/python scripts/lean.py --run $LAB_RUN/bc_read --init $F/bc.pt --frozen 1 --envs 48 --hours 4.8 --seed 9001 --restart-every 100 $A --device cuda:1 > $LAB_RUN/bc_read.log 2>&1
  ~/venvs/gpu/bin/python scripts/lean_score.py $LAB_RUN/bc_read > $LAB_RUN/bc_read_score.log 2>&1
  ~/venvs/gpu/bin/python scripts/lean.py --run $LAB_RUN/learn --init $F/bc.pt --envs 64 --minutes 15 --seed 1 --keep-min 5 $A --device cuda:1 --learn-device cuda:0 > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/lean_score.py $LAB_RUN/learn > $LAB_RUN/learn_score.log 2>&1
  ~/venvs/gpu/bin/python scripts/lean.py --run $LAB_RUN/learn_read --init $LAB_RUN/learn/pub.pt --frozen 1 --envs 48 --hours 4.8 --seed 9001 --restart-every 100 $A --device cuda:1 > $LAB_RUN/learn_read.log 2>&1
  ~/venvs/gpu/bin/python scripts/lean_score.py $LAB_RUN/learn_read > $LAB_RUN/learn_read_score.log 2>&1
---

Owner override D040. Telemetry is written for evaluation only (telem/, the score files); the agent reads only the screen. Rewards:
+0.1 per coin and +10 per star from the counter reader with a per-visit and per-save ratchet, -1 per death from the lives reader and the
fade sense, place novelty 1/sqrt(lives that visited the cell) for each cell's first visit in a life, weighted 0.5 against the task.
