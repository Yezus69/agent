---
id: O52-coins
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: R469's closed-form actor-critic on own HUD pays with deaths costing only the lost life moved its policy by 0.057 nats, no more than its shuffled control (0.051), because coins at 0.1 are a pay ten times smaller than R466's deaths at the same write size; offline on O39's control replay the same HUD-only critic and actor predict held-out bodies' advantage at r 0.054 against 0.010 for a shuffled fit, so the coin signal exists. With the write size ten times larger (--write 1000) the agent, with no teacher, no judge and no LLM, collects more coins than the same learner credited with another body's pays and than the start network without writes
falsifier: in minutes 30-60 the solve arm collects coins per body-h no more than 15 percent above the shuffled arm, or no more than 10 percent above the frozen start network; or an instrument failure (a crash, no solve, the solve arm's logit change below 0.2, ms per tick above 120)
primary: coins per body-h in minutes 30-60, solve against shuffled and against frozen, same start network, seed 9191, lock-step, 32 bodies each. At the same seed the start network with near-zero writes 23.9 (R469 shuffled), 25.6 (R466 shuffled), 22.4 (R463 shuffled). Beside it deaths per body-h, stars, pound landings on the Chain Chomp's post (scripts/post_read.py, telemetry for evaluation only), course time, still share, the fast layer's logit change and the critic's value spread
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; the planned end at 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  F="--frozen 1 --envs 32 --minutes 60 --seed 9191 --archive 1 --ckpt $S --ev-pay 0 --write-progress 0 --death-cost 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/solve --device cuda:0 --gpus 0 $F --write 1000 > $LAB_RUN/solve.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuffled --device cuda:1 --gpus 1 $F --write 1000 --write-shuffle 1 > $LAB_RUN/shuffled.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/frozen --device cuda:2 --gpus 2 $F --write 0 > $LAB_RUN/frozen.log 2>&1 &
  wait
  for r in solve shuffled frozen; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-07 evening, 0 Codex. The owner: "figure out how to make our agent improve without the help of a judge or teacher". One change
against O51-hud0 (R469): --write 100 -> 1000, and a frozen arm of the start network beside it. No oracle, no learner process,
no gradient step, no LLM; the pays are the HUD coin (0.1) and star (50) counters the agent reads off its own screen. Offline basis:
scratchpad off/actor_hud.py on O39's control keys, held-out 0.054-0.057 vs shuffled 0.006-0.010 over three priors.
