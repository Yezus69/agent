---
id: O44-write
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The learner never turned a rare success into a lasting change because it averages each success into shared weights that every other update also moves (R453-R456), and it learns from successes alone, which cannot teach when to act (offline 11-07 - writes from 16 real pounds lifted P(Z) airborne above the post top 0.27 to 0.79 on held-out replays with 0.01 elsewhere, but equally when standing; with failures as well, the agent's own state separates the two at AUC 0.83). If instead each outcome the agent senses itself (a coin or star on its HUD and a record of its progress sense +, a death -) is written in closed form into a fast linear layer of its policy for the decisions of the 3 s before it - a ridge regression whose prior is the agent's own typical states, so nothing else moves - then its play improves as it plays, with no gradient learning at all, more than when the same writes go to random decisions
falsifier: in minutes 30-60 the writing arm collects coins per body-h no more than 15 percent above the shuffled arm and dies per body-h no less than 10 percent below it; an instrument failure (a crash, no solve, a zero fast layer, writes under 1,000 rows)
primary: coins per body-h in minutes 30-60, writing arm against shuffled arm (same start network, same seed, lock-step, 32 bodies each; start network's real-time read at this seed 23.9 coins and 19.5 deaths per body-h over its second half, O38-trunk read_start); beside it deaths per body-h, castle and course lives per body-h, course share, post-top lives, pound landings, still share, the writer's rows, solves and fast-layer norm, by 15-minute window
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned end at 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  F="--frozen 1 --envs 32 --minutes 60 --seed 9191 --archive 1 --ckpt $S --ev-pay 0 --write 4"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/write --device cuda:0 --gpus 0 $F > $LAB_RUN/write.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuffled --device cuda:1 --gpus 1 $F --write-shuffle 1 > $LAB_RUN/shuffled.log 2>&1 &
  wait
  for r in write shuffled; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-07 06:30, 0 Codex. The first test of outcome writes in the game (O43-write stopped at 2 minutes for a short decision history, R461): no learner process, no gradient step, no LLM; the network
is the start network plus a fast layer that only the writer changes. Both arms run the same command; the control credits random
decisions with the same number and sign of writes. The written network (net.pt) gets a sealed real-time frozen read only if
this shows a gap.
