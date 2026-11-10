---
id: O98-read
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: What the pooled held-decision learner wrote in O99 is in its weights - played frozen from power-on with no learner, no pay and no gate, the lead's final layer reaches further up the mountain and wastes fewer decisions than the start weights under the same holds, on a seed neither saw
falsifier: an instrument failure (a crash, a learned net without its tempo or bias); or no difference - over 100 live minutes the learned weights have no more lives peaking above 1,600 and 2,000 after landing per course body-h, no closer summit approach, no more course cells and no more course time than the start weights (telemetry, evaluation only)
primary: lives peaking above 1,600 / 2,000 / 3,000 after landing per course body-h, closest summit approach, course cells, share of time in the course and seconds from power-on to the course, HUD stars and coins (scripts/climb_read.py, scripts/move_read.py), learned vs start, two processes each
base_rate: the start weights under the same mixed holds - O99's hold arm and this card's start arms
base_rate_source: R526
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged/net.pt
  L=$(ls -d /home/yezus/agent/runs/lab/O99-pay/*/lead | tail -1)/net.pt
  test -f $S && test -f $L || { echo "missing weights"; exit 1; }
  C="--frozen 1 --envs 32 --minutes 100 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --lost-s 1000000 --write 0 --plan off --bout 0.09 --bout-spread 3.3 --bout-gate 0 --restart-every 30"
  P=~/venvs/gpu/bin/python
  $P scripts/one.py --run $LAB_RUN/learned0 --device cuda:2 --gpus 2 --seed 9451 $C --ckpt $L > $LAB_RUN/learned0.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/start0 --device cuda:2 --gpus 2 --seed 9451 $C --ckpt $S > $LAB_RUN/start0.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/learned1 --device cuda:0 --gpus 0 --seed 9452 $C --ckpt $L > $LAB_RUN/learned1.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/start1 --device cuda:1 --gpus 1 --seed 9452 $C --ckpt $S > $LAB_RUN/start1.log 2>&1 &
  wait
  $P scripts/climb_read.py $LAB_RUN/learned0 $LAB_RUN/learned1 $LAB_RUN/start0 $LAB_RUN/start1 > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $LAB_RUN/learned0 $LAB_RUN/learned1 $LAB_RUN/start0 $LAB_RUN/start1 > $LAB_RUN/move.json 2>&1
---
11-09 evening, owner override D062. The frozen read of O99's learned layer (H7: weights only, from power-on, no LLM, no
learner, no pay). Both arms play the same mixed holds with the surprise gate off, since the start weights carry no critic;
the learned net plays its own tempo and bias. Two seeds each, paired by seed, beside O100-pool2's five processes. Lock-step: a claim still needs the
same read on the real-time fleet (H5).
