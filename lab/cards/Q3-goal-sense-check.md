---
id: Q3-goal-sense-check
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: A goal-blind endpoint preference sense can distinguish useful changes without being led by the attempted goal, gives no improvement for identical images, and reverses preference when endpoints are reversed.
falsifier: Provider failure, false progress on identical images, inconsistent reversal, invented visible events, or any training before the sense is read.
primary: Eight own attempts times forward/reversed/identical pairs; provider identity, valid coverage, invariance and inspected grounding. No gameplay or fitting.
base_rate_source: R139
p_success: 0.4
codex_budget_pct: 0
max_hours: 0.35
stop: 24queries, provider failure, or21minutes. Preserve all answers; no training.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python scripts/goal_sense.py --run /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --out ../claude --provider claude --model haiku --limit 8 > ../probe.log 2>&1
---

Owner explicitly authorized Claude or local RTX models as additional resources in this chat. The installed CLI's Haiku alias is used; the actual returned model identity is recorded, rather than presuming that a particular version exists. Tools/MCP/project settings/session persistence are disabled; only the brief and the agent's exact own images are provided, from an empty temporary working directory. No external communication or human gameplay inputs.

R139 localQwen produced densely signed feedback but hallucinated a shadow as a pit/death and claimed bridge arrivals. This probe removes attempted-goal and notebook phrasing from outcome sensing and tests order/identity invariants before any label could fit. The comparison is between endpoint usefulness toward the brief's objective, not completion of an arbitrary chosen subgoal. Prior potential/goal-value failures remain relevant; even a valid sense cannot establish learned winning without frozen gameplay improvement.
