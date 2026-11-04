---
id: O10-trace5
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With a body that is near Terra's spot for the frontier milestone by its own senses starting practice there (R384 - on the stake top 45 decisions, 0 Z presses in the air above it, because bodies were travelling: in-course practice 2.4%), with Terra's close-up checks also rating every frame of a try at the frontier spot (dense full-resolution progress labels where the move is made, where the progress sense could not tell the stake top from beside it - R376, R380), every clip checked (60 a minute), practice weighting Terra's advised moves by how often it advised them, and goals for Terra's milestones kept to the star it works on (R384 - bodies spent three quarters of course time more than 2,500 u from the post, partly on other stars' waypoints), v9.4 continued from O10-trace4's state verifies pounds on the post, and its pounds per 30 live minutes rise from the first window to the last
falsifier: Read by post_read.py's 30-minute windows, check_read.py and window_read.py (telemetry for evaluation only) after 90 live minutes - pounds on the post in the last 30-minute window no more than in the first, or fewer than 3 in all; fewer than half of the pounds inside a checked clip; Terra's recall or precision on pound claims below 0.5 (once 2 or more); the current milestone anything but the first stake pound for more than 5 live minutes; course share of body time below 0.45. Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient
primary: pounds on the post per 30-minute window and Terra's verification and pay of them; beside them lives with two and three pounds, stake-top episodes and course time within 300 u per window, quick and Terra-advised tries, check ratings written, course share, deaths, the surgery's credit to rewarded actions (R381 +0.013)
max_hours: 2
codex_budget_pct: 8
p_success: 0.2
stop: instrument failures only; the planned read is post_read.py, check_read.py, window_read.py and the surgery after 90 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O10-trace4/20261104-112620/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 90 --ckpt $TR/net.pt --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 612 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04, after R384 (O10-trace4, v9.3: the frontier milestone held for 30 minutes; see its row). A 90-minute window to measure
whether pounds rise once they are verified and paid, before any odds for a 10-hour run are claimed above about 15%. It resumes
O10-trace4's replay, frontier, Terra's picks, places, milestones, milestone votes, lives and final network.
