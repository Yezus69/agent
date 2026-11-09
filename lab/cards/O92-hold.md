---
id: O92-hold
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The start network's own policy, when each pad it draws is held longer instead of being re-drawn every 0.3 s, carries Mario further - net displacement per 30 s, course cells and height rise with the hold - with no learning and no other change
falsifier: an instrument failure (a crash, no course entries), or net displacement per 30 s in the course no higher at a mean hold of 1.4 s or 3.3 s than at 0.4 s
primary: median and mean net displacement per 30 s in the course, share of course ticks standing still, course cells per course body-h, highest point after landing (telemetry, evaluation only; scripts/climb_read.py and the motion read)
base_rate: O85 learn, planner on - net displacement per 30 s mean 2,410, per 60 s 2,308; still on 47 percent of course ticks; whole pad held 3 ticks
base_rate_source: R510
max_hours: 1
codex_budget_pct: 0
p_success: 0.7
stop: instrument failures only; the planned end at 20 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  C="--frozen 1 --envs 32 --minutes 20 --seed 9401 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --lost-s 1000000 --plan off --ckpt $B/net.pt"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/h04 --device cuda:0 --gpus 0 $C --stick 0.75 > $LAB_RUN/h04.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/h14 --device cuda:1 --gpus 1 $C --stick 0.93 > $LAB_RUN/h14.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/h33 --device cuda:2 --gpus 2 $C --stick 0.97 > $LAB_RUN/h33.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/climb_read.py $LAB_RUN/h04 $LAB_RUN/h14 $LAB_RUN/h33 > $LAB_RUN/climb.json 2>&1
---
11-09 evening, owner override D062. 0 Codex, no teacher, judge or LLM, no learning (--write 0), no planner (--plan off).
In O85's recorded play the whole pad changes every 0.3 s, a camera button is pressed 1.5 times a second, Mario stands still on
47 percent of course ticks and ends a minute 2,300 units from where it began after walking 8,900. This card changes one number
in existing code: how long the policy's own pad is held (mean 0.4, 1.4 and 3.3 s). It is the cheapest test of whether
persistence alone changes how far the same weights travel, before any new learner is built on held actions.
