---
id: O2-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The complete one system runs its long-run command end to end - every part of the network learns in the run (eyes' encoder, memory, imagination, decoder and every head), Terra reviews the agent's lives inside the run and its ratings pay them and train the progress sense, half the bodies play by search with the agent's own world model, the memory is rebuilt after each weight reload, pain and deaths pay - and model surgery reads every part at the end, for both the learn arm and the Terra-off control.
falsifier: A crash or NaN; no learner updates; a part of the network whose weights do not change or that gets no gradient; no Terra pay or no rated rows with Terra on; no plans on the planning half; a memory rebuild that stalls play by more than a third; surgery that cannot read the run.
primary: instrument checks - learner updates per second and replay ratio; weight change and gradient pull per part (surgery); Terra rounds, relabels, rated rows and progress pairs; plans, plan spread and the planner's best gap; pain units, deaths and coins sensed; env steps per second per arm
max_hours: 1
codex_budget_pct: 2
p_success: 0.6
stop: instrument failures only (a crash, NaN, a stalled learner); the planned read is the surgery after 20 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  O=/home/yezus/agent/runs/core/o1/S_net.pt
  S=/home/yezus/agent/runs/core/saves
  C="--envs 32 --minutes 20 --ckpt $O --restart-every 20 --keep-min 10 --death-cost 0.1 --plan half"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn $C --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 211 --saves $S/learn > $LAB_RUN/learn.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control $C --device cuda:2 --gpus 2 --learn-device cuda:0 --seed 212 --judge-every 0 --saves $S/control > $LAB_RUN/control.log 2>&1 &
  p2=$!
  wait $p1 $p2
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/control --device cuda:0 --out $LAB_RUN/surgery_control.json > $LAB_RUN/surgery_control.log 2>&1 &
  wait
---

Session 1 of 11-02 (lab/proposals/2026-11-02-one.md, v2). The first live run of the whole one system, from O1-fit's S network (28M; it beat the 122M one on every held-out gate at equal time, R349)
(fitted on the agent's own L8/L9 replays, copying L9's choices). Both players and all 64 games share the RTX PRO 5000; each arm's
learner has its own 4090. Pay: Terra's records above its bar (carried from runs/core/terra/judge.jsonl) and its named events, coins
0.1, stars 50, deaths 0.1, pain 0.1/8 per health unit. The planning half is bodies 0, 1, 4, 5, ... (both value parities).
