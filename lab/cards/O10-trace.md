---
id: O10-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With a death costing 1.0 again (owner D032, absent since v4) and priced into the planner and the resumed replay, Terra checking the agent's own tries at its frontier spot close up (full 320x240 frames 0.2 s apart around the agent's own presses) against its own milestone ladder, verified steps paying 3.0 and labelling the event sense with hard negatives, and game overs restarting after 25 s instead of 60 s, v9 continued from O9-trace4's state has pounds on the Chain Chomp's post verified and paid, and spends more of its time in the course
falsifier: In 30 live minutes, read by check_read.py, post_read.py and window_read.py (telemetry for evaluation only) - fewer than 60 checks answered; precision of Terra's done verdicts below 0.5 against telemetry pounds inside the checked clip; a pound inside a checked clip called not done (recall below 0.5 once 2 or more such clips exist); no pound on the post (R380 1, R379 2); course share of body time below 0.42 (R380 0.402). Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient
primary: the checks' precision and recall on pounds and their pay; beside them pounds on the post and lives with two and three, course and grounds share, drownings and game-over idle time, course deaths by distance to the post, practice within 300 u, the surgery's credit to rewarded actions (R380 -0.03)
max_hours: 1.5
codex_budget_pct: 3
p_success: 0.3
stop: instrument failures only; the planned read is check_read.py, post_read.py, window_read.py and the surgery after 30 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O9-trace4/20261104-082123/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 30 --ckpt $TR/net.pt --resume-from $TR --keep-min 10 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 608 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04, after R380 (Terra saw the pound up close at 256x192 in a whole-life review and still named only the red coin) and an
independent read of v8: the policy did not move toward rewarded actions (surgery credit -0.03), deaths were free so 45.6% of body
time went to the castle grounds (half of it swimming) and all 80 lives-unreadable resets were game overs idle for 60 s, and 279 of
352 course deaths were within 1,200 u of the post (post_read's death distance read the reset position 0,0,0; fixed). Defaults
changed in code: --death-cost 1.0, --stuck 250, --restart-every 60, --mile-share 0.8, --ev-pay 1.0 (provisional), --cdmg 0.1.
It resumes O9-trace4's replay, frontier, Terra's picks, places, milestones, lives and final network.
