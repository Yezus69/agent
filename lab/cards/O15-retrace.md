---
id: O15-retrace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With the memory unrolled by one fused GRU call per window (a39b276b) the complete system's exact Terra-on command runs as O15-trace's did and the learner gets back near O13-train's 290 updates per minute (O15-trace with the per-tick loop - 189)
falsifier: Read from learn.log, learn.jsonl and log.jsonl after 10 live minutes - a crash or NaN; fewer than 250 learner updates per minute after minute 3; the memory's read-out still all zero at the end; the star head agreeing with the teacher on fewer than half of the body-ticks in the last log row; fewer than 400 env steps per second
primary: learner updates per minute after minute 3; beside them every loss term, the memory read-out's norm in the end checkpoint, task agreement, LLM calls per body-hour
max_hours: 0.5
codex_budget_pct: 1
p_success: 0.8
stop: instrument failures only
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  NET=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn/net.pt
  cp -r $B/saves/o8 $LAB_RUN/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 10 --ckpt $NET --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 651 --check-rate 20 --screen 0.8 --audit 0.05 --mem 1 --task 1 --archive 1 --saves $LAB_RUN/saves --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
---

11-05 evening. O15-trace ran the memory as a per-tick Python loop inside each 384-tick learner window, and the learner fell from
O13-train's 290 updates per minute to 189 (a third less learning per hour). The memory's update never depends on its own
read-out, so the window now runs through one fused GRU call; play keeps the same gate maths one tick at a time (test: the two
agree to 1e-5). This re-trace checks the exact O15-on command again before the 2-hour arms, on a copy of the saves.
