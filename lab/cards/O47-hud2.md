---
id: O47-hud2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: O45-hud's gain (R463) is real and grows with experience. With the same writer (HUD outcomes and deaths, fixed baseline, fresh start network) on a new seed for 105 minutes, the writing arm collects more coins per body-h than the arm whose writes go to random decisions of its own, and its rate keeps rising from the first to the last third
falsifier: in minutes 45-105 the writing arm's coins per body-h no more than 15 percent above the shuffled arm's and its pound landings on the post not above (body-clustered p above 0.2); an instrument failure (a crash, no solve, under 1,000 credited decisions)
primary: coins per body-h in minutes 45-105, writing against shuffled arm (start network, seed 9301, lock-step, 32 bodies each, both on the PRO 5000); beside it the writing arm's coins per body-h in minutes 75-105 against 15-45, pound landings (body-clustered), stars, deaths, course share and where the fast layer moved the policy
max_hours: 1.95
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; stopped early if O46-read's real-time arms show mean late pads above 5 percent in their first window; the planned end at 105 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  F="--frozen 1 --envs 32 --minutes 105 --seed 9301 --archive 1 --ckpt $S --ev-pay 0 --write 4 --write-progress 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/write --device cuda:2 --gpus 2 $F > $LAB_RUN/write.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuffled --device cuda:2 --gpus 2 $F --write-shuffle 1 > $LAB_RUN/shuffled.log 2>&1 &
  wait
  for r in write shuffled; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-07 08:40, 0 Codex. A replication of O45 on a new seed, longer, to see whether the writer keeps improving play with more of
its own experience. Both arms on the PRO 5000 in lock-step so the 4090s stay free for O46-read's real-time arms.
