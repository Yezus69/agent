---
id: O10-trace2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With every clip of a try near Terra's frontier spot checked (24 a minute; R381 checked 10 of about 20 and missed its one pound), practice at Terra's spots giving 80% of its prior to Terra's advised moves, each move of several presses also tried quick (each press 0.3 s after the last - R381's second pound from the stake top failed with Z 1.3 s after A), and Terra's picks for other milestones used as waypoints instead of 3-minute practice spots, v9.1 continued from O10-trace's state has Terra verify pounds on the post and practises more at the post, without losing R381's gain in course time
falsifier: In 30 live minutes, read by check_read.py, post_read.py and window_read.py (telemetry for evaluation only) and clips.jsonl - fewer than half of the pounds on the post inside a checked clip (once 2 or more pounds); Terra's recall below 0.5 on pounds inside checked clips (once 2 or more); precision of its pound claims below 0.5; practice within 300 u of the post below 4% of in-course practice (R381 2.46%); course share of body time below 0.45 (R381 0.462). Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient
primary: the share of pounds on the post that Terra checks and verifies, and their pay; beside them pounds and lives with two and three, quick tries and Terra-advised tries at the spot, practice within 300 u, stake-top episodes, waypoints passed, course share, deaths and drownings, the surgery's credit to rewarded actions (R381 +0.013)
max_hours: 1.5
codex_budget_pct: 4
p_success: 0.3
stop: instrument failures only; the planned read is check_read.py, post_read.py, window_read.py and the surgery after 30 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O10-trace/20261104-103135/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 30 --ckpt $TR/net.pt --resume-from $TR --keep-min 10 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 609 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04, after R381 (v9's first window: course share 46.2% vs 40.2%, castle-grounds lives reaching the course 63.3% vs 45.6%,
credit to rewarded actions positive for the first time, Terra specific on 256 checks, but its one pound never checked). It
resumes O10-trace's replay, frontier, Terra's picks, places, milestones, lives and final network. Defaults changed in code:
--check-rate 24, --check-inflight 14, --judge-workers 20, --judge-zoom 3, --practise 30.
