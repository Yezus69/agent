---
id: O10-trace6
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With a death within 10 s of being near Terra's spot for the frontier milestone costing 0.2 instead of 1.0 - in the pay, in the search (each body its own price) and in the dreamer's rehearsals (a per-row near-the-frontier flag) - because going for a new star dies more and a uniform 1.0 taught the bodies to leave the Chain Chomp's area (R385 - course time within 1,200 u of the post fell from 16.4% to 4.3% in 16 minutes), while deaths elsewhere (the moat) still cost 1.0, v9.5 continued from O10-trace5's state (its first verified pound, R385) verifies more pounds on the post and its pounds per 30 live minutes rise from the first window to the last, without losing the course time gained since R381
falsifier: Read by post_read.py's 30-minute windows, check_read.py and window_read.py (telemetry for evaluation only) after 90 live minutes - pounds on the post in the last 30-minute window no more than in the first, or fewer than 3 in all; course time within 1,200 u of the post falling below 6% in any 30-minute window; fewer than half of the pounds inside a checked clip; Terra's recall or precision on pound claims below 0.5 (once 2 or more); castle-grounds lives drowning above 30% (R384 23.8%); course share of body time below 0.45. Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient
primary: pounds on the post per 30-minute window and Terra's verification and pay of them; beside them lives with two and three pounds, course time within 300 and 1,200 u of the post per window, stake-top episodes, deaths near the frontier and elsewhere, quick and Terra-advised tries, course share, drownings, the surgery's credit to rewarded actions
max_hours: 2
codex_budget_pct: 8
p_success: 0.2
stop: instrument failures only; the planned read is post_read.py, check_read.py, window_read.py and the surgery after 90 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O10-trace5/20261104-120001/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 90 --ckpt $TR/net.pt --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 613 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04, after R385 (O10-trace5, v9.4, stopped at 16 minutes: the first pound verified by Terra end to end - body 18 climbed the
stake, jumped and pounded from its top, Terra 'ground-pounded the stake, sinking it partway', paid 3.0 and pinned - but the
uniform death cost taught the bodies to leave the Chomp's area). It resumes O10-trace5's replay, frontier (with the pinned
spot), vault, Terra's picks, places, milestone votes, lives and final network.
