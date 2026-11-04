---
id: O8-trace2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With the four links O8-trace found broken fixed - own pay by competence (each step of a life's progress pays the share of recent lives that never reached it, so the drowned commute pays until it is learned), Terra naming the milestone's place from its own list and arrival by the place head, the reading heads stopped from pulling the world model, still candidates mostly in practice - v7 continued from O8-trace's end state makes the act at the post in its first 30 minutes
falsifier: In 30 live minutes, read by scripts/window_read.py (telemetry for evaluation only), any of these - castle-grounds lives reaching the course below 60% (R373 37.9%); practice decisions within 300 u of the post below 4% of in-course practice (R373 0.35%); no still-stick decision on the stake top (R373 7); no pound on the post (R373 0). Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels or place labels, a part without gradient
primary: window_read.py's four first-window checks and lives with two and three pounds; beside them the share of in-course decisions that are practice, goals reached vs timed out, Terra's named milestone places, own pay per minute, the surgery
max_hours: 2
codex_budget_pct: 2
p_success: 0.45
stop: instrument failures only; the planned read is window_read.py, post_read.py and the surgery after 30 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O8-trace/20261103-223010/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 30 --ckpt $TR/net.pt --resume-from $TR --restart-every 20 --keep-min 10 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 602 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-03, the owner's "Build it all": the second first window, after R373. It resumes O8-trace's replay, reserve, success store,
frontier, Terra's places, milestones and lives (own pay's history) and its final network, so its 30 minutes of learning carry on.
