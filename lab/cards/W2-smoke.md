---
id: W2-smoke
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The whole loop of the new agent runs - two actors play SM64 with the policy the learner publishes and write what they played, the learner takes it into memory, learns the world model and, in imagination, the actor and both critics, and the actors take up its new weights
falsifier: a crash anywhere; no chunk taken in by minute 4; no update on played ticks; an actor still on weights step 0 at the end; a non-finite loss; deaths or coins never stamped; over 150 ms per tick
primary: actor rows (ms per tick, weights step, deaths, coins, late stamps), learner rows (played, ticks in memory, updates per second, losses, curiosity bonus, actor entropy), per-part gradients
base_rate: none - a plumbing pass
base_rate_source: R551
max_hours: 0.25
codex_budget_pct: 0
p_success: 0.5
stop: the planned end at 10 minutes; a crash
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=~/venvs/gpu/bin/python
  mkdir -p $LAB_RUN/pool
  $P scripts/learn.py --out $LAB_RUN/pool --online 1 --gb 4 --warm 6000 --minutes 9 --every 200 --device cuda:0 > $LAB_RUN/learn.log 2>&1 &
  for k in 0 1; do
    $P scripts/act.py --run $LAB_RUN/a$k --pool $LAB_RUN/pool --name a$k --envs 8 --minutes 9.5 --device cuda:1 --gpus 1 --seed $((11 + k)) > $LAB_RUN/a$k.log 2>&1 &
  done
  wait
---
11-10, D065. A ten-minute plumbing pass of the new agent's whole loop on the two 4090s, beside the world-model fit on the
third GPU: a fresh world model (no recorded play, no copying), two actors of eight bodies from power-on. Nothing is read
from it but whether every link runs and how fast.
