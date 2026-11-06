---
id: O28-fine2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The agent almost never stands on the Chain Chomp post's top (0.75-1.13 s per body-h in today's runs) because its frontier merges places within about 5 s of travel, so the top is folded into 'beside the post' (90 percent of on-top frames are above the merge threshold against some beside frame, while the agent's own embedding tells them apart at nearest-neighbour 0.989); keeping the frontier's best places 1 s apart, with arrival at them needing a 1-s frame match (--front-fine), lets the same frozen start network target and reach the top - with no LLM, no learning, real time, from power-on on new saves - so it stands on the top at least twice as long per body-h as with today's frontier
falsifier: seconds grounded on the post top per body-h in the --front-fine 0.2 arm below twice the control arm's on a new seed; or its lives with a pound on the post per body-h not above the control's; an instrument failure (a crash, a hang, late pads above 5 percent in an arm on a 4090)
primary: seconds grounded on the post top per body-h (telemetry, evaluation only); beside them post-top lives per body-h, 300-u lives per life, pounds on the post, castle reach per life (retention), fine spots formed and goals that pointed at them, frame-to-pad latency
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.55
stop: instrument failures only; the planned read is at 45 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  C="--frozen 1 --rt 1 --envs 32 --minutes 45 --seed 9125 --archive 1 --ckpt $S"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control --device cuda:2 --gpus 2 $C > $LAB_RUN/control.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/fine20 --device cuda:0 --gpus 0 $C --front-fine 0.2 > $LAB_RUN/fine20.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/fine30 --device cuda:1 --gpus 1 $C --front-fine 0.3 > $LAB_RUN/fine30.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/control $LAB_RUN/fine20 $LAB_RUN/fine30 > $LAB_RUN/frozen_read.txt 2>&1
  for r in control fine20 fine30; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 10 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 evening, 0 Codex. Replicate of O28-fine (R445: on the top 4.5 / 10.0 / 22.6 s, pounds 1 / 4 / 11 for control, top 10 and top 20 percent fine) on a new seed, 45 live minutes, with the GPUs rotated so the 20-percent arm runs on a 4090 (its late pads in R445 came with the RTX PRO 5000), and a 30-percent arm for the dose.
