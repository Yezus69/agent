---
id: O13-frozen
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: When credit from verified steps lands in the agent's own progress sense and imagination (v12), its frozen weights pound the Chain Chomp's post more often in real time from power-on with no LLM - more pounds per body-hour than the same continuation without v12 (the control), with the agent's own pay now reaching its practice in frozen play for both
falsifier: Read after 100 live minutes per arm by frozen_read.py and post_read.py (telemetry for evaluation only) - pound landings on the post per body-hour in the v12 arm not above the control's (one-sided Poisson rate test, p < 0.05); or an instrument failure - late pads at or above 5% of body-ticks over the read after its first two minutes, a crash, missing telemetry
primary: pound landings on the post per body-hour of real-time play, v12 arm against control arm (telemetry, evaluation only)
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned read is frozen_read.py and post_read.py after 100 live minutes per arm, then contact sheets of the lives that pound the post
arms:
  - name: v12
    what: runs/lab/O13-refit/20261105-100029/v12/net.pt - O11-6's final network after 40 minutes of the live learner on the night's stored play with the step rank and event-focused imagination; 32 bodies, cuda:0, games on GPU 0
  - name: control
    what: runs/lab/O13-refit/20261105-100029/control/net.pt - the same continuation without them; 32 bodies, cuda:1, GPU 1
  - name: final
    what: runs/lab/O11-6/20261105-060124/learn/net.pt unchanged (R407's final arm, now with own pay in frozen play); 32 bodies, cuda:2, GPU 2
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  F=/home/yezus/agent/runs/lab/O13-refit/20261105-100029
  C="--frozen 1 --rt 1 --envs 32 --minutes 100 --seed 9103 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/v12 --ckpt $F/v12/net.pt --device cuda:0 --gpus 0 $C > $LAB_RUN/v12.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control --ckpt $F/control/net.pt --device cuda:1 --gpus 1 $C > $LAB_RUN/control.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/final --ckpt /home/yezus/agent/runs/lab/O11-6/20261105-060124/learn/net.pt --device cuda:2 --gpus 2 $C > $LAB_RUN/final.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/v12 $LAB_RUN/final $LAB_RUN/control > $LAB_RUN/frozen_read.txt 2>&1
  for r in v12 control final; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 30 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-05 midday, after O13-refit. frozen_read.py tests the first arm against the last (v12 against control). As in R407: --frozen 1
(no learner, no dreamer, no Terra), no --resume-from (no remembered spots, places or notes from training), new save files, the
real-time fleet. New since R407 (e28479f1): frozen play writes the agent's own pay (progress, events, coins, stars, deaths, lost
restarts), so its practice search sees outcomes in all three arms; R407's arms could not. The final arm separates that change
from the weights: final vs R407's final (5 pounds in 51.7 body-h) is the own-pay effect, v12 vs control is the weights' effect.
