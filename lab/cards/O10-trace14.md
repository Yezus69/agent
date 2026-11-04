---
id: O10-trace14
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With Terra checking a body's presses only while its progress sense, raw or smoothed, is at least the 75th percentile of recent lives' peaks (R394 - gated by the smoothed sense at the 25th percentile, 4,442 clips were made for 30 checks a minute, 2,649 were dropped, and the only two-pound life ever, body 10 pounding twice from the post top with A+Z and the stick still 1.2 s apart, got no clip because its smoothed sense lagged 1 s behind its landing; so 3 of 4 pounds were never paid or imitated) and whole-life reviews every 4 minutes instead of 2 (Codex - 4 points of the weekly meter per hour in R394), v10.1 continued from O10-trace13's state checks most pounds, pays and imitates them (R394 - the imitation term raised actions before verified steps by +0.733 in log-probability against -0.023 for random played actions), and pounds the post more in its second 30-minute window than in its first
falsifier: Read by post_read.py, check_read.py and the surgery (telemetry for evaluation only) after 60 live minutes - fewer than 5 pounds on the post in all; no more pounds in the second 30-minute window than in the first; fewer than 3 of 4 pounds inside a checked clip; the surgery's credit to the 3 s before verified steps not above that to random played actions; castle-grounds share above 35% in the second window; the Codex weekly meter rising more than 3 points over the run. Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient
primary: pounds on the post per 30-minute window, those from its top, lives with two and three, and the share of pounds inside a checked clip; beside them verified ladder steps and their pay, the credit to actions before verified steps against random ones, clips made, checked and dropped, Codex meter points, castle-grounds share, course time within 300 u of the post, decisions on the post top
max_hours: 1.5
codex_budget_pct: 3
p_success: 0.3
stop: instrument failures only; the planned read is post_read.py, check_read.py, window_read.py and the surgery after 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O10-trace13/20261104-151328/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 60 --ckpt $TR/net.pt --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 621 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04 evening, after R394 (O10-trace13, v10, 60 live minutes, PP: the learner learns its verified successes, the first
two-pound life, the grounds share halved; falsified by check coverage, 1 of 4 pounds checked). It resumes O10-trace13's replay,
frontier, vault, Terra's picks, places, milestone votes, lives and final network.
