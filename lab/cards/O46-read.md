---
id: O46-read
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: O45-hud's writing arm improved its own play as it played (R463 - coins +17 percent, post pounds 17 vs 7, a star). If what it wrote is kept in its weights, the written network (the start network plus the fast layer O45 wrote; no writer, no learner, no LLM) plays better frozen, in real time from power-on at a new seed, than the start network
falsifier: over minutes 15-90 the written network collects coins per body-h no more than 15 percent above the start network's and lands no more pounds on the Chain Chomp's post (body-clustered p above 0.2); an instrument failure (a crash, mean late pads above 5 percent in either arm)
primary: coins per body-h over minutes 15-90 of frozen real-time play at seed 9301, written network against start network (same seed, both on the 4090s); beside it pound landings on the post (body-clustered), post-top lives, stars, deaths, castle and course lives per body-h, still share, late pads
max_hours: 1.8
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned read at 90 minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  W=/home/yezus/agent/runs/lab/O45-hud/20261107-073118/write/net.pt
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  F="--frozen 1 --rt 1 --envs 32 --minutes 90 --seed 9301 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/read_written --device cuda:0 --gpus 0 $F --ckpt $W > $LAB_RUN/read_written.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/read_start --device cuda:1 --gpus 1 $F --ckpt $S > $LAB_RUN/read_start.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/read_written $LAB_RUN/read_start > $LAB_RUN/frozen_read.txt 2>&1
  for r in read_written read_start; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-07 08:40, 0 Codex. The sealed frozen read of O45's written network: weights only (the fast layer is part of them), real time,
from power-on, a seed neither network has played. O47-hud2 runs lock-step on the PRO 5000 at the same time; if either arm here
shows mean late pads above 5 percent in its first window, O47 is stopped, not this read.
