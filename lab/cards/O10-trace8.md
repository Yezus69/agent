---
id: O10-trace8
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With a travelling body that sees almost the same view for 20 s giving up that goal for another (R386 - up to 12 bodies, 48% of course time, walked into two steep slopes far from the post for minutes), travel scored by the goal head's reach whenever the goal is within about a minute (far-reach 0.02, instead of only within 3.3 s), and the replay's old deaths that Terra rated within 5 points of a typical life's peak repriced to the frontier's 0.2 (the critic had learned the Chain Chomp's area at 1.0 a death), v9.6 continued from O10-trace6's state keeps its bodies out of slope traps and in the Chomp's area, verifies pounds on the post, and its pounds per 30 live minutes rise from the first window to the last
falsifier: Read by post_read.py's 30-minute windows, check_read.py and window_read.py (telemetry for evaluation only) after 90 live minutes - more than 10% of course time in R386's two slope traps in any 30-minute window; course time within 1,200 u of the post below 8% in any 30-minute window; pounds on the post in the last 30-minute window no more than in the first, or fewer than 3 in all; fewer than half of the pounds inside a checked clip; Terra's recall or precision on pound claims below 0.5 (once 2 or more); castle-grounds lives drowning above 30%; course share of body time below 0.45. Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient
primary: pounds on the post per 30-minute window and Terra's verification and pay of them; beside them lives with two and three pounds, course time within 300 and 1,200 u of the post and in the slope traps per window, goals given up as jammed, travel plans by reach, stake-top episodes, deaths near the frontier and elsewhere, course share, drownings, the surgery's credit to rewarded actions
max_hours: 2
codex_budget_pct: 8
p_success: 0.2
stop: instrument failures only; the planned read is post_read.py, check_read.py, window_read.py and the surgery after 90 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O10-trace6/20261104-121900/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 90 --ckpt $TR/net.pt --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 615 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04, after R387 (O10-trace7 BR, mine: at resume the repricing charged 77 frontier deaths again and found no old frontier deaths to discount; both fixed and tested) and R386 (O10-trace6, v9.5, stopped at 17 minutes: course time within 1,200 u of the post held better than R385,
but a slope trap far from the post grew to 48% of course time; it was 1.4% in v8 and grew with the death cost: 6.8% R381,
12.7% R384). It resumes O10-trace6's replay, frontier, vault (with R385's verified pound), Terra's picks, places, milestone
votes, lives and final network.
