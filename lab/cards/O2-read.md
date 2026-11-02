---
id: O2-read
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The frozen-read path works for one (frozen play from power-on, telemetry for evaluation only, archive, contact sheet, scores), and O1-fit's S network (28M, the better of the two sizes, R349), which copied L9's choices on L9's own replays, walks like L9 from power-on with its policy alone; with search on every body it plays at least as well.
falsifier: A read that fails or scores nothing; or the fitted network's policy alone enters the castle before a first death in under half as many bodies as L9 on the same seed.
primary: castle and course before a first death, bodies reaching the frontier (within 300 u of the post or above y 1,600), deaths, per read (32 bodies x 4 game-minutes, seed 9001) - one policy only, one with search on every body, L9's habit
max_hours: 0.5
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only; the planned read is the three scores
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  O=/home/yezus/agent/runs/core/o1/S_net.pt
  W="--envs 32 --minutes 4 --device cuda:2 --gpus 2 --stick 0.75 --reader /home/yezus/agent/runs/core/senses/reader.pt --seed 9001"
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --driver one.py --ref "policy=$O" --extra "--plan off" --out $LAB_RUN/policy > $LAB_RUN/policy.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --driver one.py --ref "plan=$O" --extra "--plan all" --out $LAB_RUN/plan --delay 40 > $LAB_RUN/plan.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --driver squirrel.py --ref "l9=/home/yezus/agent/runs/core/baselines/l9_habit.pt" --out $LAB_RUN/l9 --delay 80 > $LAB_RUN/l9.log 2>&1 &
  wait
  for d in policy plan l9; do ~/venvs/gpu/bin/python scripts/grow_read.py --watch $LAB_RUN/$d --out $LAB_RUN/$d/grow_read.json > /dev/null 2>&1; done
---

Session 1 of 11-02. The first frozen play of the one network: O1-fit's M network (fitted on the agent's own L8/L9 replays,
copying L9's choices), before any live learning. Three reads on the PRO 5000 in parallel, staggered for the game ports.
