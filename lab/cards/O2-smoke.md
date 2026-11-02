---
id: O2-smoke
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The one live loop runs end to end on 4 bodies with an untrained small network - senses, pain, deaths, coins, the planner on half the bodies, Terra's reviews and relabels, the learner process training every part, weight reloads with the memory rebuild, and the replay and reserve saved at the end - so the real trace (O2-trace) does not spend its slot on plumbing.
falsifier: A crash, NaN, a learner that never updates, a reload that fails, no plans on the planning half, or no replay saved at the end.
primary: plumbing only - log rows, learner rows, plans, Terra rounds, the saved replay
max_hours: 0.5
codex_budget_pct: 0.5
p_success: 0.5
stop: the run ends after 4 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/smoke --ckpt fresh:S --envs 4 --minutes 4 --device cuda:2 --gpus 2 --learn-device cuda:2 --seed 301 --plan half --judge-every 60 --judge-review 4 --judge-zoom 1 --pub-every 20 --log-every 30 --keep-min 2 --cap 40000 --reserve 20000 --min-life 10 > $LAB_RUN/smoke.log 2>&1
---

A plumbing check of the live loop while O1-fit trains on the 4090s (everything here runs on the RTX PRO 5000). Its result never
says anything about learning.
