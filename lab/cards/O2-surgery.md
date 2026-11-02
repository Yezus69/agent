---
id: O2-surgery
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Model surgery reads the O2-trace run (both arms) after its own step crashed - every part of the network changed in 20 live minutes, each loss pulls the parts it should, the heads read the agent's own frames, and credit reaches the choices before Terra's pay more than random choices.
falsifier: The surgery fails again, or a part of the network shows no weight change.
primary: weight change and gradient pull per part and loss; heads on the agent's frames (value correlation, executed vs shuffled AUC by horizon, death AUC, progress rank correlation within reviewed lives, KL to what was played, plan-policy agreement); dlogp of executed pads before paid rows vs random rows, start to end
max_hours: 0.5
codex_budget_pct: 0
p_success: 0.7
stop: the two reports
command: |
  T=/home/yezus/agent/runs/lab/O2-trace/20261102-141502
  ~/venvs/gpu/bin/python scripts/one_surgery.py $T/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/one_surgery.py $T/control --device cuda:0 --out $LAB_RUN/surgery_control.json > $LAB_RUN/surgery_control.log 2>&1 &
  wait
---

The O2-trace surgery step crashed on a part list that missed the first-flag input (fixed; the surgery now finds parts from the
weights, with a test that runs every surgery function on a small saved run).
