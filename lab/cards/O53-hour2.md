---
id: O53-hour2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The closed-form actor-critic keeps sufficient statistics of its whole lifetime, so its learning can accumulate across runs without forgetting. In O52 (R470) one hour of its own HUD coin and star pays, no teacher, no LLM, deaths costing only the lost life, left coins unchanged against the start network but doubled pound landings on the Chain Chomp's post (20 vs 10, P about 0.06). If that is learning and not luck, a second hour that continues the same statistics (--write-from) on a new seed pounds the post more than the start network, and the learner frozen after its first hour does too
falsifier: over the hour the continuing solve arm's pound landings on the post are at most 1.3 times the frozen start network's at seed 9292; or an instrument failure (a crash, the resumed writer not solving from its first window, ms per tick above 120)
primary: pound landings on the post over the hour (telemetry for evaluation only, scripts/post_read.py), continuing solve arm against the frozen start network, seed 9292, lock-step, 32 bodies each. Beside it the learner frozen after hour 1 against the frozen start (the frozen point of the learning curve), the continuing shuffled arm, coins and deaths per body-h, lives with 2 and 3 pounds, post-top seconds, stars, still share, logit change
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; the planned end at 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  P=/home/yezus/agent/runs/lab/O52-coins/20261107-211557
  F="--frozen 1 --envs 32 --minutes 60 --seed 9292 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/solve --device cuda:0 --gpus 0 $F --ckpt $P/solve/net.pt --write 1000 --write-from $P/solve/writer.pt > $LAB_RUN/solve.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuffled --device cuda:1 --gpus 1 $F --ckpt $P/shuffled/net.pt --write 1000 --write-shuffle 1 --write-from $P/shuffled/writer.pt > $LAB_RUN/shuffled.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/frozen --device cuda:2 --gpus 2 $F --ckpt $S --write 0 > $LAB_RUN/frozen.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/hour1 --device cuda:2 --gpus 2 $F --ckpt $P/solve/net.pt --write 0 > $LAB_RUN/hour1.log 2>&1 &
  wait
  for r in solve shuffled frozen hour1; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-07 night, 0 Codex. The owner: "figure out how to make our agent improve without the help of a judge or teacher". One change
against O52-coins (R470): the writers continue their first hour's statistics (scripts/one.py --write-from, test in
couch/tests/test_one.py that fails when a statistic is not carried), on a new seed. The frozen and hour-1 arms share the PRO 5000
(about 95 ms per tick in O51); rates are per body-h.
