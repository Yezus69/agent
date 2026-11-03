---
id: O5-fit
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Fitted for 30 minutes on O3-run's own replays from o3_learn, the goal heads of the completed system (v4, lab/proposals/2026-11-02-one-v4.md) learn to get back to moments the agent reached before - the time-to-goal head scores frames the agent really reached later in the same life above frames from other lives, and the goal policy learns the pads that led there - while every other part keeps training as before.
falsifier: A crash or NaN; the goal loss or the goal-policy loss does not fall from its first logged minute to its last; at the end reached goals do not score above other lives' frames (reach_pos <= reach_neg).
primary: goal loss, goal-policy loss, reach on reached goals vs other lives' frames by minute; the other losses beside their first values
max_hours: 1
codex_budget_pct: 0
p_success: 0.8
stop: instrument failures only; the planned read is the fit log
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  R3=/home/yezus/agent/runs/lab/O3-run/20261102-160902
  ~/venvs/gpu/bin/python scripts/one.py fit --run $LAB_RUN/fit --init /home/yezus/agent/runs/core/baselines/o3_learn.pt --minutes 30 --lr 1e-4 --warm 500 --device cuda:0 --replays $R3/learn/learner_replay.npz $R3/control/learner_replay.npz $R3/learn/reserve.npz --pp - - - --held 32 > $LAB_RUN/fit.log 2>&1
---

Session 2 of 11-02, the owner (11-02 night): "complete the system in a way that given infinite compute ... it WILL get ... ALL star". The
goal heads start untrained; this warm start lets the live system return to its frontier from its first minute instead of spending
the first live half hour learning to. Training on the agent's own replays, not a comparison.
