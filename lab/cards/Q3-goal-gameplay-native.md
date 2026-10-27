---
id: Q3-goal-gameplay-native
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The authorized Claude Haiku5.5 thinker can supply goal alternatives to the frozen existing navigator and retained goal selector while the real-time controller remains independent of its latency.
falsifier: Invalid/no model answers, silent provider change, fitting or shared notebook changes during frozen play, mismatched selected goal/pad, or failure to sustain10Hz.
primary: Eight natural-start frozen bodies for two minutes; provider/goal/pad trace and capture-to-pad latency. Gameplay diagnostic only.
base_rate_source: R140
p_success: 0.75
codex_budget_pct: 0
max_hours: 0.2
stop: Two minutes, model failure, constraint breach, or12minutes. No stopping for poor gameplay.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  P=/home/yezus/agent/runs/lab/Q3-goal-control-native/20261027-171118/final.pt
  N=/home/yezus/agent/runs/lab/Q3-goal-control-native/20261027-171118/sealed/notebook
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  ~/venvs/gpu/bin/python scripts/drive.py --run ../native --learner "$P" --learner-module couch.agent.body --goals think --goal-select learn --thinker claude --thinker-model haiku --notebook "$N" --points 0 --lives "$L" --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 2 --gpus 2 --envs 8 --minutes 2 --rt 1 --seed 527101 --xp 0.05,0.05 --device cuda:0 > ../native.log 2>&1
---

The owner's additional-model authorization is used via existing claude.ai authentication, not an API key or new purchase. Native actual model identity and API-equivalent usage are logged. Tools, MCP and project settings are disabled for thinker inference. Every frozen comparison arm will use the same provider and sealed notebook; moving from Terra training to Haiku evaluation is an explicit transfer condition. Failed outcome-sense probes never enter these weights. All old experience remains intact.
