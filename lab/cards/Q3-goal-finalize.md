---
id: Q3-goal-finalize
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The retained eleven pending own outcomes can finish one update without changing any prior replay or body state, yielding the later point for a frozen gameplay curve.
falsifier: Lost rows, changed old networks or divergent real/shuffled batches.
primary: Complete all27retained outcomes; no new data/model labels/gameplay.
base_rate_source: R137
p_success: 0.9
codex_budget_pct: 0
max_hours: 0.1
stop: One partial batch completes or integrity failure.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python scripts/goal_finalize.py /home/yezus/agent/runs/lab/Q3-goal-control-native/20261027-171118/final.pt ../final.pt
---

Only the original27admitted own observations are used:25unchanged,2negative,0positive. No failed local/Claude probe labels are used. This is completion of retained work, not a new positive experience or an independent sample. Main lifetime remains unchanged until explicit continuation from this full checkpoint. Frozen middle/final differences will be interpreted against these actual fitted-row counts; more solver work is not itself gameplay learning.
