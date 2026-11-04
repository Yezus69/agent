---
id: O8-trace3
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With the three links O8-trace2 found broken fixed - goals as the best next step from here (progress gain over the body's own progress times the goal head's reach, no global rank), milestone spots only from the places Terra names (its 'at' frames keep their advice but no longer tag the gate), and an event head that pays only when sure (p 0.95, 0.5 per firing, 3 per life, milder positive weight) - v7 continued from O8-trace2's end state makes the act at the post in its first 30 minutes
falsifier: In 30 live minutes, read by scripts/window_read.py (telemetry for evaluation only), any of these - castle-grounds lives reaching the course below 60% (R374 35.9%); practice decisions within 300 u of the post below 4% of in-course practice (R374 0.92%); no still-stick decision on the stake top (R374 15); no pound on the post (R374 0). Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels or place labels, a part without gradient
primary: window_read.py's four first-window checks and lives with two and three pounds; beside them the share of in-course decisions that are practice, goals reached vs timed out, event-head firings vs Terra's named events, own pay per minute, the surgery
max_hours: 2
codex_budget_pct: 2
p_success: 0.35
stop: instrument failures only; the planned read is window_read.py, post_read.py and the surgery after 30 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O8-trace2/20261103-231807/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 30 --ckpt $TR/net.pt --resume-from $TR --restart-every 20 --keep-min 10 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 603 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04, the owner's "Build it all": the third first window, after R374. It resumes O8-trace2's replay, reserve, success store,
frontier, Terra's places, milestones and lives and its final network. If it fails too, the run stops here and the owner gets the
evidence and the options before anything else is built.
