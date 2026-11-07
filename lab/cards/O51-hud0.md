---
id: O51-hud0
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: R466's closed-form actor-critic learned within the hour what its own pays reward, and the fixed -1 per death bought caution - 33 percent fewer deaths, 29 percent fewer coins, away from the Chain Chomp. With deaths costing only the lost life the same learner on the same own senses (HUD coins and stars only, no telemetry, no LLM) learns to collect more coins than the same learner credited with another body's pays and TD errors
falsifier: in minutes 30-60 the solve arm collects coins per body-h no more than 15 percent above the shuffled arm; or an instrument failure (a crash, no solve, a zero fast layer, the critic's state values flat, ms per tick above 120)
primary: coins per body-h in minutes 30-60, solve arm against shuffled arm (same start network, seed 9191, lock-step, 32 bodies each, both arms on the PRO 5000). With the -1 per death at the same seed (R466) 18.18 against 25.60. Beside it deaths per body-h, pound landings on the Chain Chomp's post and seconds on its top (scripts/post_read.py, telemetry for evaluation only), course time within 1,000 u of the post, stars, still share, the fast layer's logit change and the critic's value spread
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; the planned end at 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  F="--frozen 1 --envs 32 --minutes 60 --seed 9191 --archive 1 --ckpt $S --ev-pay 0 --write 100 --write-progress 0 --death-cost 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/solve --device cuda:2 --gpus 2 $F > $LAB_RUN/solve.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuffled --device cuda:2 --gpus 2 $F --write-shuffle 1 > $LAB_RUN/shuffled.log 2>&1 &
  wait
  for r in solve shuffled; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-07, 0 Codex, D059 (the owner: "Bro just figure it out, I want results"). One change against O48-solve (R466): --death-cost 0.
No oracle, no learner process, no gradient step, no LLM: the start network plays and only its fast policy layer is solved in
closed form every 10 s from the agent's own HUD pays. Both arms share the PRO 5000, so both play slower than O48's arms and
equally; the comparison is within the pair. Runs beside O50-oracle on the 4090s.
