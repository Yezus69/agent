---
id: O58-rt
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With no teacher, judge or LLM, the closed-form actor-critic learned from its own HUD coin and star pays a frozen policy that collects more coins than the start network in lock-step reads on three seeds (R473 +26 percent, R474 +39 percent for the merged three-learner copy). H5 counts a result only from frozen play paced in real time. If the gain is a property of the frozen weights, the merged copy played in real time collects more coins than the start network played in real time
falsifier: over the read the merged copy collects coins per body-h at most 10 percent above the start network, both in real time at seed 9701; or an instrument failure (a crash, more than 5 percent of decisions late on either arm at the first window or over the read)
primary: coins per body-h over 100 real-time minutes (the agent's own HUD reads), the merged frozen copy of R474 against the start network, seed 9701, 24 bodies each, each alone on a 4090, two arms only; frame-to-pad latency and late decisions reported. Beside it deaths, pound landings on the post (telemetry for evaluation only), stars
max_hours: 2
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only (late decisions above 5 percent at minute 10 stops it); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  M=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged/net.pt
  C="--frozen 1 --rt 1 --envs 24 --minutes 100 --seed 9701 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/merged --ckpt $M --device cuda:0 --gpus 0 $C > $LAB_RUN/merged.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/frozen --ckpt $S --device cuda:1 --gpus 1 $C > $LAB_RUN/frozen.log 2>&1 &
  wait
  for r in merged frozen; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-08 04:00, 0 Codex, no teacher. One change against O57-rt (R475, broken: 10-11 percent late decisions in every arm with 32
bodies and three arms): 24 bodies per arm and two arms, so the per-tick sense and planner batches shrink by a quarter and the
host runs two fleets, not three.
