---
id: O10-trace13
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With every body whose own progress sense is at least the 90th percentile of recent lives' peaks (8.7) trying Terra's moves where it is on 70% of its decisions, whatever its goal (R392 - practice was 0.4% of all decisions and 5 of 217 moments on the post top, the rest travel; the progress sense ranks the post top highest - 8.9, beside it 8.35, the Chain Chomp's reach 7.1, the course start 5.3, the castle 3.0, the grounds 0.2-0.8; the 90th percentile leaves alone the habit that made 3 of R392's 4 pounds - knocked back beside the post, then crouch, backflip and pound onto it), a body below the 10th percentile that has not passed its own life's best for 3 game-minutes restarting at a death's cost (R392 - 48% of all body time went to castle-grounds visits over 10 game-minutes, mostly swimming in the moat, until the hourly restart), Terra checking only presses made at or above the 25th percentile (R392 - 74% of 1,588 checks were more than 300 u from the post) at 30 a minute at most, and the goal pull and the random escapes removed (no effect, R390, R391), v10 continued from O10-trace12's state practises on the post top, pounds the post from its top, and spends less time lost on the grounds
falsifier: Read by post_read.py (telemetry for evaluation only) after 60 live minutes - practice in fewer than 30% of the decisions made on the post top; fewer than 3 pounds on the post in all, or none of them started from its top; castle-grounds share of body time above 35% in the second 30-minute window; fewer than half of the pounds inside a checked clip, or Terra's precision or recall on pound claims below 0.5 (once 2 or more). Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient
primary: pounds on the post per 30-minute window, those started from its top, and lives with two and three; beside them the share of practice among decisions on the post top, frontier tries a minute, lost restarts, castle-grounds share, course time within 300 u of the post, checks a minute and the share of checked clips within 300 u, the surgery's credit to rewarded actions
max_hours: 1.5
codex_budget_pct: 4
p_success: 0.45
stop: instrument failures only; the planned read is post_read.py, check_read.py, window_read.py and the surgery after 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O10-trace12/20261104-133440/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 60 --ckpt $TR/net.pt --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 620 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04 evening, after R392 (O10-trace12, v9.10, 90 live minutes). Read on R392's own data before building: 19 s on the post top
in 54 body-hours, every pound improvised from the ground (a running jump, two backflips beside the post), no move on the top was
practised; the network at 142,737 updates predicts the same outcome on the top for A then Z, Z then A then Z and doing nothing
(probe in the session scratchpad), so neither the planner nor the policy can choose the act until it is tried there. It
resumes O10-trace12's replay, frontier, vault, Terra's picks, places, milestone votes, lives and final network.
