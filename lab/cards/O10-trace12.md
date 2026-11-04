---
id: O10-trace12
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With a Terra-picked goal taken only when the best one is at least 5% as reachable and promising as the best frontier spot, else the best reachable step (R391 - the slope trap is a pit at y 0 with 700-1,000 u walls and one exit ramp; bodies inside were given the stake, out of reach), 3 s of random stick and presses after a body gives up a goal it was stuck on (R390 - in the slope trap every candidate of the policy and the goal policy walked into the wall, so giving up the goal and the goal pull changed nothing; the trap frames match general frontier spots that were never goals), travel to goals more than 3.3 s away scored by the critic plus three times the goal head's reach at the end of each imagined path (R389 - scored by the critic alone the slope trap came back, 0.9, 3.5, 17.8% of course time by 5-minute stretch; by reach alone the commute fell to 69%), a move that Terra verifies completing the frontier milestone becoming that milestone's first advice at every spot and taking over 60% of practice there (saved across runs), quick moves pressing at once (A, then Z 0.3 s later - on the stake top the Chain Chomp allows about 1 s), travel to goals more than 3.3 s away scored again by the critic, which knows the moat (R388 - scoring it by the goal head's reach cut castle-grounds lives reaching the course from 77.1% to 68.3%), and a body whose view barely changes for 20 s giving up its goal (R388 - the slope traps fell from 48% to 3-11% of course time), v9.7 continued from O10-trace8's state verifies pounds on the post and its pounds per 30 live minutes rise from the first window to the last
falsifier: Read by post_read.py's 30-minute windows, check_read.py and window_read.py (telemetry for evaluation only) after 90 live minutes - pounds on the post in the last 30-minute window no more than in the first, or fewer than 3 in all; more than 10% of course time in R386's two slope traps in any 30-minute window; course time within 1,200 u of the post below 8% in any 30-minute window; castle-grounds lives reaching the course below 70%; fewer than half of the pounds inside a checked clip; Terra's recall or precision on pound claims below 0.5 (once 2 or more); course share of body time below 0.45. Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient
primary: pounds on the post per 30-minute window and Terra's verification and pay of them; beside them lives with two and three pounds, proven moves and their tries, stake-top episodes, course time within 300 and 1,200 u of the post and in the slope traps per window, goals given up as jammed, deaths near the frontier and elsewhere, course share, grounds lives reaching the course and drowning, the surgery's credit to rewarded actions
max_hours: 2
codex_budget_pct: 8
p_success: 0.2
stop: instrument failures only; the planned read is post_read.py, check_read.py, window_read.py and the surgery after 90 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O10-trace11/20261104-132353/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 90 --ckpt $TR/net.pt --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 619 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04, after R391 (O10-trace11, v9.9, stopped at 8 minutes: random escapes did not get bodies out of the trap, 0.0, 13.2, 20.9% of course time; the level's collision mesh shows it is a pit whose only exit is a ramp at its south-east) and R390 (O10-trace10, v9.8, stopped at 9 minutes: the goal pull did not stop the slope trap, 0.3, 3.6, 17.4% of course time) and R389 (O10-trace9, v9.7, stopped at 8 minutes: the slope trap came back under critic-scored travel while the commute recovered, course share 60-67%) and R388 (O10-trace8, v9.6, stopped at 21 minutes: jams beat the slope traps, reach-scored travel hurt the commute, no
pound). It resumes O10-trace11's replay (frontier deaths already repriced), frontier, vault (with R385's verified pound), Terra's
picks, places, milestone votes, lives and final network.
