---
id: O87-read
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: What O85's learner learned from rarity-of-place pay is in its weights - played frozen from its final net.pt on a new seed, with no pay, no learning and the usual engine, its bodies cover more new course ground, climb higher after landing and come closer to the summit than the shuffled twin's frozen weights or the start weights
falsifier: an instrument failure (a crash, ms per tick above 150, any arm without course time), or no effect - learn at most the larger of shuf and start on course cells visited per course body-h AND on lives peaking above 1,600 after landing AND on closest approach to the summit (telemetry, evaluation only)
primary: course cells visited (200 units) and their curve; lives peaking above 1,600 and 2,000 after landing; closest approach to the summit (scripts/climb_read.py); HUD stars as the exam; deaths, post pounds and stars as diagnostics
base_rate: O83 frozen arms - 1,596-1,688 cells in 28-29 course body-h, no life above 1,600, closest 4,621-5,564
base_rate_source: R509
max_hours: 2
codex_budget_pct: 0
p_success: 0.2
stop: instrument failures only (first window at 15 live minutes); the planned end at 90 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  O=/home/yezus/agent/runs/lab/O85-learn/20261109-095333
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  test -f $O/learn/net.pt && test -f $O/shuf/net.pt || { echo "missing O85 weights"; exit 1; }
  C="--frozen 1 --envs 32 --minutes 90 --seed 9341 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --lost-s 1000000"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --device cuda:0 --gpus 0 $C --ckpt $O/learn/net.pt > $LAB_RUN/learn.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuf --device cuda:1 --gpus 1 $C --ckpt $O/shuf/net.pt > $LAB_RUN/shuf.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --device cuda:2 --gpus 2 $C --ckpt $B/net.pt > $LAB_RUN/start.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/climb_read.py $LAB_RUN/learn $LAB_RUN/shuf $LAB_RUN/start > $LAB_RUN/climb.json 2>&1
  for r in learn shuf start; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-09 day, owner override D061, 0 Codex, no teacher, judge or LLM. The claim of O85 (if any) is read here, from frozen weights:
no rarity pay, no learning, the usual progress-ranked engine, a seed none of the three has played. O85 learned for 110 minutes
from rarity of place (R505) beside its shuffled twin; this read asks whether the learned weights alone go to new ground.
Runs beside O86-learn (two processes per GPU, ~92 ms per tick in O83's layout).
