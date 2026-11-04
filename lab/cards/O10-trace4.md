---
id: O10-trace4
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With the current milestone voted as the furthest step along the chosen star's ladder that at least 3 of the last 24 reviewed lives name (R382, R383 BR - Terra names 'Enter Bob-omb Battlefield' for about half the lives that reached the stake and died, so any count of its answers flips), saved across runs and seeded from the source run's reviews; every clip of a try near Terra's frontier spot checked (R381 checked 10 of about 20 a minute and missed its one pound); practice at Terra's spots giving 80% of its prior to Terra's advised moves, each move of several presses also tried quick (R381's second pound from the stake top failed with Z 1.3 s after A); and Terra's picks for other milestones used as waypoints, v9.3 continued from O10-trace's state has Terra verify pounds on the post and practises more at the post, without losing R381's gain in course time
falsifier: The current milestone anything but the first stake pound for more than 5 live minutes; or in 30 live minutes, read by check_read.py, post_read.py and window_read.py (telemetry for evaluation only) and clips.jsonl - fewer than half of the pounds on the post inside a checked clip (once 2 or more pounds); Terra's recall below 0.5 on pounds inside checked clips (once 2 or more); precision of its pound claims below 0.5; practice within 300 u of the post below 4% of in-course practice (R381 2.46%); course share of body time below 0.45 (R381 0.462). Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient
primary: the share of pounds on the post that Terra checks and verifies, and their pay; beside them pounds and lives with two and three, quick tries and Terra-advised tries at the spot, practice within 300 u, stake-top episodes, waypoints passed, course share, deaths and drownings, the surgery's credit to rewarded actions (R381 +0.013)
max_hours: 1.5
codex_budget_pct: 4
p_success: 0.3
stop: instrument failures only; the planned read is check_read.py, post_read.py, window_read.py and the surgery after 30 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O10-trace/20261104-103135/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 30 --ckpt $TR/net.pt --resume-from $TR --keep-min 10 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 611 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04, after R383 (O10-trace3 BR: the saved, depth-squared vote still flipped to 'Enter Bob-omb Battlefield' at 6 minutes,
because Terra names that step for about half the lives that reach the stake and die - the life ends back in the castle) and
R382 (the same flip from fresh-start reviews). The vote now follows the star's ladder order; a test replays O10-trace3's 24
reviews and keeps the first stake pound. It resumes O10-trace's replay, frontier, Terra's picks, places, milestones, lives and
final network (not O10-trace2's or O10-trace3's, which paid the painting jump).
