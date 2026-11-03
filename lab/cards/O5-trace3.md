---
id: O5-trace3
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Practice that starts when progress reaches the chosen frontier moment's level (or its view) and holds the frame where it started (637dd63f) keeps bodies at the frontier - continued from O5-trace2's network and memory, more of the course time is spent within 300 u of the Chain Chomp's post than in O5-trace2 and O3-run (0.114%), visits there last longer than O3-run's 0.6 s median, and the system still runs end to end
falsifier: Course time within 300 u of the post at or below O3-run's 0.114%, or visits there no longer than 0.6 s at the median; a crash or NaN; no learner updates; a part whose weights do not change or that gets no gradient; no Terra pay or no rated rows; no return ever reached; Terra's buttons never pressed; env steps per second below half of O3-run's (526).
primary: instrument checks - frontier size and place size, goals, returns planned and reached, timeouts, Terra-pressed and random decisions, Terra rounds, relabels and rated rows, learner updates per second, goal losses and reach on reached goals vs other frames, weight change and gradient pull per part, credit before Terra's pay vs random; beside them (telemetry, evaluation only) the share of course time within 300 u of the Chain Chomp's post, visits, ground pounds by distance and pounds on the post
max_hours: 1
codex_budget_pct: 2
p_success: 0.6
stop: instrument failures only; the planned read is the surgery and the post read after 20 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  F=/home/yezus/agent/runs/lab/O5-trace2/20261103-001629/learn/net.pt
  M=/home/yezus/agent/runs/lab/O5-trace2/20261103-001629/learn/frontier.npz
  S=/home/yezus/agent/runs/core/saves
  T3=/home/yezus/agent/runs/lab/O5-trace2/20261103-001629/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 20 --ckpt $F --restart-every 20 --keep-min 10 --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 471 --archive 1 --frontier-from $M --saves $S/learn --reserve-from $T3/reserve.npz --bar-from $T3/judge.jsonl --judge-rubric-dir $T3/rubrics > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
---

Session 2 of 11-02 (11-03 00:45). O5-trace2 (R365) still practised almost nowhere: 30-32 of 32 bodies were always travelling to the exact view of a remembered moment. Single arm; the owner (11-02 night): "don't waste time testing and comparing results with long runs".
