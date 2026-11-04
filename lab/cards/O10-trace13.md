---
id: O10-trace13
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With the learner imitating the pads pressed in the 3 s before each step Terra verified, averaged over those rows alone (R392 - the outcome-weighted term was 8% of the policy's pull, and actions 0.3 s before a pay gained less log-probability, +0.022, than random played actions, +0.091), every body whose own progress sense is at least the 90th percentile of recent lives' peaks (8.7) trying Terra's moves on 70% of its decisions whatever its goal (R392 - the progress sense ranks the post top highest, 8.9; beside it 8.35, the Chain Chomp's reach 7.1, the course start 5.3, the castle 3.0, the grounds 0.2-0.8; the 90th percentile leaves alone the habit that made 3 of R392's 4 pounds, knocked back beside the post, then crouch, backflip and pound onto it), a body below the 10th percentile that has not passed its own life's best for 3 game-minutes restarting at a death's cost (R392 - 48% of body time went to castle-grounds visits over 10 game-minutes, swimming in the moat until the hourly restart), Terra checking only presses made at or above the 25th percentile, ranked by the progress sense, 30 a minute at most (R392 - 72% of checked clips were more than 300 u from the post), and the goal pull and the random escapes removed (no effect, R390, R391), v10 continued from O10-trace12's state pounds the post more often than R392 did (4 in 90 minutes), pounds it from its top, and its learner raises the log-probability of the actions before verified steps more than that of random played actions
falsifier: Read by post_read.py, check_read.py and the surgery (telemetry for evaluation only) after 60 live minutes - fewer than 4 pounds on the post, or none started from its top; castle-grounds share of body time above 35% in the second 30-minute window; the surgery's credit to the 3 s before verified steps (before_verified) not above that to random played actions, judged against the same measure on O10-trace12 (surgery_parent.json); no rows of verified steps reaching the imitation term (sil_rows 0 throughout learn.jsonl) while the vault holds verified steps; fewer than half of the pounds inside a checked clip, or Terra's precision or recall on pound claims below 0.5 (once 2 or more). Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient
primary: pounds on the post per 30-minute window, those started from its top, and lives with two and three; beside them the credit to actions before verified steps against random ones (this run and its parent), the imitation term's rows and pull, frontier tries a minute, decisions on the post top and the share that are practice, lost restarts, castle-grounds share, course time within 300 u of the post, checks a minute and the share of checked clips within 300 u
max_hours: 1.5
codex_budget_pct: 4
p_success: 0.35
stop: instrument failures only; the planned read is post_read.py, check_read.py, window_read.py and the surgery after 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O10-trace12/20261104-133440/learn
  ~/venvs/gpu/bin/python scripts/one_surgery.py $TR --device cuda:1 --out $LAB_RUN/surgery_parent.json > $LAB_RUN/surgery_parent.log 2>&1
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 60 --ckpt $TR/net.pt --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 620 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04 evening, after R392 (O10-trace12, v9.10, 90 live minutes, VN). Read on R392's own data before building: 32.5 s on the
post top in 99 body-hours; practice made 62% of the 45 decisions there but none pounded (hanging bodies pressed Z and dropped,
standing ones moved the stick or pressed A without Z); every pound came from the ground; the network at 142,737 updates predicts
the same outcome on the top for A then Z, a backflip and doing nothing (probe in the session scratchpad). R392's numbers line
labels the surgery's credit groups in seconds; they are ticks: before_3 is 0.3 s and before_10 is 1 s before a pay. It resumes
O10-trace12's replay, frontier, vault, Terra's picks, places, milestone votes, lives and final network.
