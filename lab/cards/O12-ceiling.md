---
id: O12-ceiling
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The decisive change at the post is in the agent's own state, so a step sense and a step-aware progress sense can be trained on it - a linear probe on the final network's state separates a sunk post top from an unsunk one, and the moments after a Terra-verified step from those before it in the same life, on bodies it never saw (24-31)
falsifier: Held-out-body AUC below 0.75 for the post's state on the final network's state (then the representation must learn it first, and a progress sense on top of it cannot), or the shuffled-label control above 0.6 (a leaky probe); a crash
primary: held-out-body AUC of a linear probe (L2, standardized features), labels vs shuffled labels, on the final network's state, the start-of-night network's state and the raw DINOv3 tokens; post state from telemetry (evaluation only - the probe is an evaluator and never enters the agent), steps from Terra's verified-step labels in the replay
max_hours: 0.5
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only; the planned read is ceiling.json
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  R=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/ceiling.py $R/O11-6/20261105-060124/learn "start=$R/O10-trace18/20261104-201145/learn/net.pt,final=$R/O11-6/20261105-060124/learn/net.pt" cuda:0 $LAB_RUN/ceiling.json > $LAB_RUN/ceiling.log 2>&1
---

11-05 late morning, after R407. Offline probes of the night's three networks on the same post-top moments of O11-6's replay:
the advice head names "A then Z" on the post top in 100% of moments (all three); the progress sense does not move with a pound
(8.8 unsunk vs 8.75 sunk, +0.08 after a real pound); no head separates a sunk post top from an unsunk one (AUC 0.41-0.54); the
world model imagines the same future for "jump then pound" and "stand" from a post-top moment (score gap 0.003-0.037); the
final network's reward head predicts the pay of the exact pads of the night's real pounds (1.26 vs 0.53 standing), in sample
only. Before building a step sense on the state, check that the state holds the step (the owner's ceiling-test rule of 10-24).
