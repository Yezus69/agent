---
id: O28-fine
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The agent almost never stands on the Chain Chomp post's top (0.75-1.13 s per body-h in today's runs) because its frontier merges places within about 5 s of travel, so the top is folded into 'beside the post' (90 percent of on-top frames are above the merge threshold against some beside frame, while the agent's own embedding tells them apart at nearest-neighbour 0.989); keeping the frontier's best places 1 s apart, with arrival at them needing a 1-s frame match (--front-fine), lets the same frozen start network target and reach the top - with no LLM, no learning, real time, from power-on on new saves - so it stands on the top at least twice as long per body-h as with today's frontier
falsifier: seconds grounded on the post top per body-h in the --front-fine 0.1 arm below twice the control arm's; or its post-top lives per body-h not above the control's; an instrument failure (a crash, a hang, late pads above 5 percent)
primary: seconds grounded on the post top per body-h (telemetry, evaluation only); beside them post-top lives per body-h, 300-u lives per life, pounds on the post, castle reach per life (retention), fine spots formed and goals that pointed at them, frame-to-pad latency
max_hours: 1
codex_budget_pct: 0
p_success: 0.4
stop: instrument failures only; the planned read is at 30 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  C="--frozen 1 --rt 1 --envs 32 --minutes 30 --seed 9121 --archive 1 --ckpt $S"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control --device cuda:0 --gpus 0 $C > $LAB_RUN/control.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/fine10 --device cuda:1 --gpus 1 $C --front-fine 0.1 > $LAB_RUN/fine10.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/fine20 --device cuda:2 --gpus 2 $C --front-fine 0.2 > $LAB_RUN/fine20.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/control $LAB_RUN/fine10 $LAB_RUN/fine20 > $LAB_RUN/frozen_read.txt 2>&1
  for r in control fine10 fine20; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 10 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 evening, 0 Codex. O27-coach (R444) showed Terra cannot teach the post top while the agent stands there about 1 s per
body-h; scripts/probe on O18-dense showed the frontier itself folds the top into beside the post (runs/lab/deep-2026-11-06 and
the gemb probe in this card's notes: cosine top-top 0.773, top-beside 0.745, nearest-neighbour 0.989, 89.6 percent of on-top frames
above the 0.869 merge threshold against a beside frame; at 0.92, 91 percent stay apart). Same start network and code in all arms;
only the frontier's granularity at its top differs. Telemetry is read only by frozen_read.py and post_read.py.
