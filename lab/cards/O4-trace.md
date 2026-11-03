---
id: O4-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The completed one system (v3, lab/proposals/2026-11-02-one-v3.md) runs its long-run command end to end from O3-run's final learn network - every body plans with search on its own scale and the improved-policy lesson stored on every decision, Terra reviews inside the run with its carried notebook, bar and reserve, lives it cannot answer still train, every part of the network learns - and model surgery reads every part at the end, for both the learn arm and the Terra-off control.
falsifier: A crash or NaN; no learner updates; a part of the network whose weights do not change or that gets no gradient; no Terra pay or no rated rows with Terra on; a body that never plans; search that never departs from its policy (plan w_max at its uniform value); env steps per second below half of O3-run's (526); surgery that cannot read the run.
primary: instrument checks - env steps per second per arm, plans per body, plan typical spread and w_max, learner updates per second, Terra rounds, relabels, rated rows and kept lives, weight change and gradient pull per part, credit before Terra's pay vs random, value correlation (pooled), executed-vs-shuffled AUC by horizon
max_hours: 1
codex_budget_pct: 2
p_success: 0.6
stop: instrument failures only; the planned read is the surgery after 20 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  O=/home/yezus/agent/runs/core/baselines/o3_learn.pt
  S=/home/yezus/agent/runs/core/saves
  T3=/home/yezus/agent/runs/lab/O3-run/20261102-160902/learn
  C="--envs 32 --minutes 20 --ckpt $O --restart-every 20 --keep-min 10 --death-cost 0.1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn $C --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 421 --saves $S/learn --reserve-from $T3/reserve.npz --bar-from $T3/judge.jsonl --judge-rubric-dir $T3/rubrics > $LAB_RUN/learn.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control $C --device cuda:2 --gpus 2 --learn-device cuda:0 --seed 422 --judge-every 0 --saves $S/control > $LAB_RUN/control.log 2>&1 &
  p2=$!
  wait $p1 $p2
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/control --device cuda:0 --out $LAB_RUN/surgery_control.json > $LAB_RUN/surgery_control.log 2>&1 &
  wait
---

Session 2 of 11-02 (the independent review). The exact command of the complete system's long run (O4-run) for 20 live minutes,
from O3-run's final learn network (baseline o3_learn), carrying Terra's notebook, bar and reserve from O3-run. If the 122M network
passes O4-fit and its frozen read, the start changes to it and this trace is re-run on that start.
