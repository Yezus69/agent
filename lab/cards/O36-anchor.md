---
id: O36-anchor
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The live learner destroys the agent's route within 10-20 minutes because its replay holds only recent self-generated play (R453, course share of body-ticks 15.7 -> 0 percent, castle reach about 20 -> 2-4 per body-h); training half of every batch on a memory of the lineage's past best lives (O27-coach's kept-lives store, 200k rows, 6,529 lives) keeps the route while the learner trains on its own new play
falsifier: in both arms the share of body-ticks inside the course in the last quarter is below 5 percent or below half of the first quarter's share (the route is still lost); an instrument failure (a crash, a non-finite loss, under 1 update per second)
primary: share of body-ticks in the course and in the castle by quarter, castle and course reach per body-h in the last 20 minutes, against R453's unanchored arms at the same seed; beside them policy P(still) and stick entropy on still_read's probe, executed still share, deaths and post-top episodes (diagnostics)
max_hours: 1.1
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only; the planned end at 40 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  M=/home/yezus/agent/runs/lab/O27-coach/20261106-162027/learn/reserve.npz
  ~/venvs/gpu/bin/python -m pytest -q couch/tests/test_one.py > $LAB_RUN/tests.log 2>&1 || { tail -30 $LAB_RUN/tests.log; exit 1; }
  C="--envs 32 --minutes 40 --ckpt $S --keep-min 20 --device cuda:2 --gpus 2 --seed 771 --judge-every 0 --mem 1 --archive 1 --cap 900000 --vault 50000 --reserve 200000 --reserve-from $M --reserve-share 0.5"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/anchor $C --learn-device cuda:0 > $LAB_RUN/anchor.log 2>&1 &
  sleep 30
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/anchor_fix $C --learn-device cuda:1 --awr-pos 1 --ent-floor 1.2 > $LAB_RUN/anchor_fix.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/still_read.py $LAB_RUN/anchor_fix --nets $S $LAB_RUN/anchor/net.pt $LAB_RUN/anchor_fix/net.pt --device cuda:0 > $LAB_RUN/still_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/anchor $LAB_RUN/anchor_fix > $LAB_RUN/reach.txt 2>&1
---

11-07 00:20, 0 Codex. Same seed, start network and settings as O35-stable (R453), whose arms had no memory of past play; the
only change is the memory (and, in the second arm, R453's success-only updates and entropy floor). The memory is a copy of stored
evidence loaded read-only into this run's kept-lives store; new kept lives are added to it as the run plays.
