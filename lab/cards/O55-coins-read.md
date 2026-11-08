---
id: O55-coins-read
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Learning only from the HUD coin and star counts it reads off its own screen, no teacher, no judge and no LLM, deaths costing only the lost life, the closed-form actor-critic's coin rate against the start network rose with its own experience, -1, +13, +29 percent over three hours, and its copy frozen after two hours collected 31 percent more coins (R472, chosen after the data, the start network at its lowest of three seeds). If the gain is learned and not seed noise, the copy frozen after three hours collects more coins than the start network on a new seed, both alone on a 4090
falsifier: over the hour the three-hour frozen copy collects coins per body-h at most 10 percent above the start network at seed 9494; or an instrument failure (a crash, ms per tick above 120)
primary: coins per body-h over the hour (the agent's own HUD reads), the copy frozen after three hours (O54's solve net.pt, no writes) against the start network, seed 9494, lock-step, 32 bodies each, each alone on a 4090. Beside it the fourth continuing hour of the same statistics, the shuffled learner's copy frozen after three hours, deaths, stars, pound landings on the post (telemetry for evaluation only), still share
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only; the planned end at 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  P=/home/yezus/agent/runs/lab/O54-hour3/20261107-232414
  F="--frozen 1 --envs 32 --minutes 60 --seed 9494 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/hour3 --device cuda:0 --gpus 0 $F --ckpt $P/solve/net.pt --write 0 > $LAB_RUN/hour3.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/frozen --device cuda:1 --gpus 1 $F --ckpt $S --write 0 > $LAB_RUN/frozen.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/solve --device cuda:2 --gpus 2 $F --ckpt $P/solve/net.pt --write 1000 --write-from $P/solve/writer.pt > $LAB_RUN/solve.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuffled3 --device cuda:2 --gpus 2 $F --ckpt $P/shuffled/net.pt --write 0 > $LAB_RUN/shuffled3.log 2>&1 &
  wait
  for r in hour3 frozen solve shuffled3; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-08, 0 Codex, no teacher (the owner, 11-07). A pre-registered frozen read of R472's coin gain: the primary pair each have a
4090 to themselves; the continuing fourth hour and the shuffled copy share the PRO 5000. Rates are per body-h; the minute
bootstrap of earlier results is reported beside a body-level one where the counts allow.
