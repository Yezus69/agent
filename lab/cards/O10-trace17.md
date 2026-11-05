---
id: O10-trace17
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With practice at the frontier scoring a try by the current star's pay and deaths only, not by steps toward other stars (R397 - on the post top bodies jumped straight up with the stick still 21 times and pressed Z once by minute 20, because practice counted the red coin above the post), and Terra's check clips running 3 s past the last press (R397 - the clip of the first three-pound life ended before the release showed, and Terra said the stake had not sunk), v10.3 continued from O10-trace16's state pounds the post more than R397 did (5 in 60 minutes), makes lives with three pounds, and Terra verifies the third pound
falsifier: Read by post_read.py, check_read.py and the surgery (telemetry for evaluation only) after 90 live minutes - fewer than 9 pounds on the post in all; no life with three pounds; fewer than 3 of 4 pounds inside a checked clip; the surgery's credit to the 3 s before the current star's verified steps (before_verified) not above that to random played actions; castle-grounds share above 35% in any window after the first; the Codex weekly meter rising more than 5 points over the run. Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient
primary: pounds on the post per 30-minute window, lives with two and three pounds, releases of the Chain Chomp and what the body does after them (time in the opened enclosure, a star touched), the share of pounds inside a checked clip; beside them the moves tried on the post top, the credit before verified steps against random ones, Codex meter points, castle-grounds share
max_hours: 2
codex_budget_pct: 5
p_success: 0.35
stop: instrument failures only; the planned read is post_read.py, check_read.py, window_read.py and the surgery after 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O10-trace16/20261104-172643/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 90 --ckpt $TR/net.pt --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 624 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04 evening, after R397 (O10-trace16, v10.2, PP: the first three-pound life - body 8 released the Chain Chomp, then lived 38 game-minutes without entering the opened enclosure; all 5 pounds checked; falsified by 5 pounds against a bar of 6). It resumes O10-trace16's replay, frontier, vault, Terra's picks, places, milestone votes, lives and final network.
