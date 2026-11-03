---
id: O5-smoke
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The v4 live loop (return and practise, lab/proposals/2026-11-02-one-v4.md) runs end to end on 4 bodies - the frontier memory fills and calibrates its place size, bodies choose moments, plan toward them, reach some and practise, random pads fire, the learner trains the goal heads live, weights reload and the memory is saved; exit 0.
falsifier: A crash or NaN; the frontier memory stays empty; no body ever plans toward a goal; no learner update; no frontier.npz at the end.
primary: frontier size, place similarity, goals chosen, returns planned, reached, timeouts, random pads, learner updates and goal losses
max_hours: 0.5
codex_budget_pct: 0
p_success: 0.7
stop: instrument failures only; the planned read is the log
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 4 --minutes 3 --ckpt /home/yezus/agent/runs/core/baselines/o3_learn.pt --device cuda:1 --gpus 1 --learn-device cuda:1 --seed 441 --judge-every 0 --practise 20 --return-max 30 --keep-min 0 --pub-every 15 --log-every 30 > $LAB_RUN/learn.log 2>&1
---

Session 2 of 11-02. Plumbing before the 20-minute trace of the exact long-run command; Terra off, so its pressed buttons wait
for the trace.
