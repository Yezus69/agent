---
id: O21-probe
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The DINOv3 tokens the agent already sees carry the three facts that decide the pound on the Chain Chomp's post - Mario on the post top or beside it, in the air or standing on the top, and whether the post has been pounded this life - so a segmentation model such as SAM 3 would add no understanding of them; a linear probe on the stored tokens, cross-validated by life, separates each pair
falsifier: Any of the three grouped-CV AUCs below 0.85 on O18-dense's stored tokens (that fact is weak or missing in what the agent sees, so a sharper eye could add value), or a shuffled-label control above 0.60 (a leak in the probe, the read is void)
primary: grouped-CV AUC per fact, a ridge classifier on the top 256 principal components of the 15x20x64 stored tokens, folds by life (labels from telemetry, evaluation only - never used by the agent)
max_hours: 1
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned read is probe.txt
command: |
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  nice -n 19 ~/venvs/gpu/bin/python /home/yezus/agent/runs/lab/O18-dense/20261106-042245/diag/token_probe.py /home/yezus/agent/runs/lab/O18-dense/20261106-042245/learn > $LAB_RUN/probe.txt 2>&1
---

11-06 09:15, the owner on SAM 3: "we only want to add it if it is going to improve our agents understanding of the world and in
return its gameplay improves. we dont want to make system complex on purpose. it must add real value". This read decides whether
SAM 3 could add understanding at the decisive act before anyone downloads it: if the tokens already carry all three facts, the gap
is credit (an effect sense learned from our own world model), not eyes. CPU only, 0 Codex, beside O20-still at the lowest priority.
Data: O18-dense's replay (the last 56,250 ticks of 32 bodies), telemetry aligned by tick. On the top = within 60 u of the post and
above y 800; beside = 60-300 u and at or below y 800; in the air = the action's air flag; pounded = a pound landing on the post
earlier in the same life.
