---
id: O4-smoke
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The completed one live loop (v3, lab/proposals/2026-11-02-one-v3.md - every body plans with search on its own scale, no policy-only half, no exploration boost, the improved-policy target) runs end to end on 4 bodies from R356's trained network - plans on every body with the typical spread tracked, Terra's round, the learner training every part, weight reloads with the memory rebuild, and the replay and network saved at the end.
falsifier: A crash or NaN; no plans on some body; no learner updates; plan w_max at its uniform value throughout (search never chooses).
primary: plans per body, plan typical spread and w_max, learner updates, Terra answers, exit code
max_hours: 0.5
codex_budget_pct: 1
p_success: 0.7
stop: instrument failures only
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/smoke --ckpt /home/yezus/agent/runs/lab/O2-trace/20261102-154437/learn/net.pt --envs 4 --minutes 4 --device cuda:2 --gpus 2 --learn-device cuda:2 --seed 401 --judge-every 60 --judge-review 4 --judge-zoom 1 --pub-every 20 --log-every 30 --keep-min 2 --cap 40000 --reserve 20000 --min-life 10 > $LAB_RUN/smoke.log 2>&1
---

Session 2 of 11-02. Plumbing check of the completed loop before O4-read and the complete system's trace; 4 bodies beside O3-run's
64 on the PRO 5000 (both of its arms share that GPU equally).
