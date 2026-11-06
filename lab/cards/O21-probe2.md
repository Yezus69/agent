---
id: O21-probe2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The facts that decide the pound are in the patches around Mario even though a whole-frame probe missed them (R428) - a linear probe on the centre 8x8 of the 15x20 token grid, where the camera keeps Mario, cross-validated by life, separates on the post top vs beside it and in the air vs standing on the top
falsifier: Both of those AUCs below 0.80 on the centre patches (whether by their 256 principal components or by all 4,096 values) - then the agent's stored eyes do not carry them and a sharper eye could add real value; a shuffled-label control above 0.60 voids the read
primary: grouped-CV AUC per fact on the centre 8x8 patches (rows 5-12, columns 6-13), ridge on 256 PCs and on all values (labels from telemetry, evaluation only)
max_hours: 1
codex_budget_pct: 0
p_success: 0.45
stop: instrument failures only; the planned read is probe.txt
command: |
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  nice -n 19 ~/venvs/gpu/bin/python /home/yezus/agent/runs/lab/O18-dense/20261106-042245/diag/token_probe2.py /home/yezus/agent/runs/lab/O18-dense/20261106-042245/learn > $LAB_RUN/probe.txt 2>&1
---

11-06 09:15, the owner on SAM 3: "we only want to add it if it is going to improve our agents understanding of the world and in
return its gameplay improves. we dont want to make system complex on purpose. it must add real value". This read decides whether
SAM 3 could add understanding at the decisive act before anyone downloads it: if the tokens already carry all three facts, the gap
is credit (an effect sense learned from our own world model), not eyes. CPU only, 0 Codex, beside O20-still at the lowest priority.
Data: O18-dense's replay (the last 56,250 ticks of 32 bodies), telemetry aligned by tick. On the top = within 60 u of the post and
above y 800; beside = 60-300 u and at or below y 800; in the air = the action's air flag; pounded = a pound landing on the post
earlier in the same life.
11-06 09:12, after R428 (whole-frame probe: on top vs beside 0.61, in the air vs standing 0.51): the whole frame's main
components can drop the 1-4 patches the post covers, so this read looks only at the centre patches, where the camera keeps Mario.
