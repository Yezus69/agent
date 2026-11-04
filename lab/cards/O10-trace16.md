---
id: O10-trace16
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With a step of the current star's ladder that Terra verifies labelled apart, kept in the success vault, its training windows drawn around those steps, and imitated at full weight while steps toward other stars are paid 0.3 instead of 1.0, kept in the reserve and imitated at a tenth (today 507 of 525 verified steps were the red coin above the Chain Chomp's post and 11 were pounds; the first-in-first-out vault lost the pounds to the coins within about 80 minutes), a quarter of each training batch drawn from windows around the top 10% of Terra-rated moments (98% of training rows were commuting and dying), and Terra checking presses at or above the median of recent lives' peaks of the progress sense, raw or smoothed (R394 and O10-trace14 - 1 of 4 pounds inside a checked clip), v10.2 continued from O10-trace14's state checks most pounds, its learner raises the actions before the current star's verified steps more than random played actions, and it pounds the post more in its second 30-minute window than in its first
falsifier: Read by post_read.py, check_read.py and the surgery (telemetry for evaluation only) after 60 live minutes - fewer than 6 pounds on the post in all; no more pounds in the second 30-minute window than in the first; fewer than 3 of 4 pounds inside a checked clip; the surgery's credit to the 3 s before the current star's verified steps (before_verified) not above that to random played actions; castle-grounds share above 35% in the second window; the Codex weekly meter rising more than 4 points over the run. Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient
primary: pounds on the post per 30-minute window, those from its top, lives with two and three, and the share of pounds inside a checked clip; beside them the current star's verified steps and steps toward other stars, the imitation rows of each, frontier rows per batch, the credit before verified steps, before other steps and to random actions, Codex meter points, castle-grounds share, decisions on the post top
max_hours: 1.5
codex_budget_pct: 4
p_success: 0.3
stop: instrument failures only; the planned read is post_read.py, check_read.py, window_read.py and the surgery after 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O10-trace14/20261104-161903/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 60 --ckpt $TR/net.pt --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 623 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04 evening, after R396 (O10-trace15 stopped at 4 minutes: the vault still served old red-coin steps, 1 current-star row per batch against 57; vault windows are now drawn around current-star steps). After O10-trace14 (v10.1). The owner (17:00): odds must be far higher before a long run; find what the agent
learns and what it needs more of, efficiently. It resumes O10-trace14's replay, frontier, vault, Terra's picks, places,
milestone votes, lives and final network; its old steps paid as the current star's are relabelled at load.
