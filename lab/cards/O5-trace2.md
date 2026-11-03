---
id: O5-trace2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: After R364's fixes (the frontier ranked by Terra's own ratings and a progress sense anchored to them; practice only at the chosen moment, planning back when the body drifts; returns proposed by both policies; 5-s places), the complete system continued from O5-trace's network and memory concentrates practice at the frontier - more of its course time within 300 u of the Chain Chomp's post than O5-trace (0.059%) and O3-run (0.114%) - while it still runs end to end - bodies fill the frontier memory, return to chosen moments by search toward them and reach them, practise there with Terra's named buttons pressed for real, Terra reviews and pays, the learner trains every part including the goal heads - and model surgery reads every part at the end.
falsifier: Course time within 300 u of the post at or below O3-run's 0.114%; a crash or NaN; no learner updates; a part whose weights do not change or that gets no gradient; no Terra pay or no rated rows; no return ever reached; Terra's buttons never pressed; env steps per second below half of O3-run's (526).
primary: instrument checks - frontier size and place size, goals, returns planned and reached, timeouts, Terra-pressed and random decisions, Terra rounds, relabels and rated rows, learner updates per second, goal losses and reach on reached goals vs other frames, weight change and gradient pull per part, credit before Terra's pay vs random; beside them (telemetry, evaluation only) the share of course time within 300 u of the Chain Chomp's post, visits, ground pounds by distance and pounds on the post
max_hours: 1
codex_budget_pct: 2
p_success: 0.6
stop: instrument failures only; the planned read is the surgery and the post read after 20 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  F=/home/yezus/agent/runs/lab/O5-trace/20261102-234944/learn/net.pt
  M=/home/yezus/agent/runs/lab/O5-trace/20261102-234944/learn/frontier.npz
  S=/home/yezus/agent/runs/core/saves
  T3=/home/yezus/agent/runs/lab/O5-trace/20261102-234944/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 20 --ckpt $F --restart-every 20 --keep-min 10 --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 461 --archive 1 --frontier-from $M --saves $S/learn --reserve-from $T3/reserve.npz --bar-from $T3/judge.jsonl --judge-rubric-dir $T3/rubrics > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
---

Session 2 of 11-02 (11-03 00:25). R364: the first trace ran clean but practice did not reach the frontier. The exact command of the complete system's long run for 20 live minutes (single arm: the owner, 11-02 night,
"don't waste time testing and comparing results with long runs"). Codex meter 94 at 23:30; Terra stops at 98.
