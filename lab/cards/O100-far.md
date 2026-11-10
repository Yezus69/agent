---
id: O100-far
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: In O97 and O99 only the per-decision credit replicated, and it carries what follows a decision within seconds - coins, a press cost, a nearby record - while how far a life gets is decided over minutes; the critic that feeds it looks 33 s ahead. With the critic looking 200 s ahead the same per-decision credit carries where a decision leads, so a pooled learner paid only for a life's records (lowest tenth of the last 20 s) and its HUD, with no press cost, reaches further up the mountain than its 33-s twin and than the frozen weights; and the 33-s twin shows whether the low-tenth pay sense alone keeps the camera out
falsifier: an instrument failure (a crash, ms per tick above 150, a pool under 3, followers off their lead's policy mark, record pay at zero after 20 lives); or no effect of the horizon - over live minutes 50-100 pool far has no more lives above 1,600 and 2,000 after landing per course body-h, no closer summit approach and no more course cells than pool near and than hold; and for the pay sense - C-up or camera-left/right in the course above the start weights' in pool near's weights at minute 60 or 100 means the low tenth alone does not keep the camera out (telemetry, evaluation only)
primary: lives peaking above 1,600 / 2,000 / 3,000 after landing per course body-h, closest summit approach, course cells, course time, HUD stars and coins, far vs near vs hold (scripts/climb_read.py); walking, still, first-person and press shares by window (scripts/move_read.py); the weights by place at minutes 60 and 100; each lead's agreements and steps
base_rate: O99-pay - 2 of 576 pooled course lives above 1,600 against 3 of 131 for the frozen twin; O97-pool - camera in under the 10-s mean pay sense with no press cost
base_rate_source: R527
max_hours: 2
codex_budget_pct: 0
p_success: 0.2
stop: instrument failures only (first window at 15 live minutes - each pool 3, equal policy marks inside a pool, lives selected, record pay); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  for f in net.pt writer.pt; do test -f $S/$f || { echo "missing $S/$f"; exit 1; }; done
  C="--frozen 1 --envs 32 --minutes 100 --archive 1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.8 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-quantile 0.1 --pay-window 200"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000"
  P=~/venvs/gpu/bin/python
  mkdir -p $LAB_RUN/pool_far $LAB_RUN/pool_near
  ONE_GAMMA=0.9995 $P scripts/one.py --run $LAB_RUN/far0 --device cuda:0 --gpus 0 --seed 9491 $C $M $D $W --pool $LAB_RUN/pool_far --pool-id 0 --pool-lead 1 > $LAB_RUN/far0.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/near0 --device cuda:1 --gpus 1 --seed 9494 $C $M $D $W --pool $LAB_RUN/pool_near --pool-id 0 --pool-lead 1 > $LAB_RUN/near0.log 2>&1 &
  sleep 20
  ONE_GAMMA=0.9995 $P scripts/one.py --run $LAB_RUN/far1 --device cuda:2 --gpus 2 --seed 9492 $C $M $D $W --pool $LAB_RUN/pool_far --pool-id 1 > $LAB_RUN/far1.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/near1 --device cuda:0 --gpus 0 --seed 9495 $C $M $D $W --pool $LAB_RUN/pool_near --pool-id 1 > $LAB_RUN/near1.log 2>&1 &
  sleep 20
  ONE_GAMMA=0.9995 $P scripts/one.py --run $LAB_RUN/far2 --device cuda:1 --gpus 1 --seed 9493 $C $M $D $W --pool $LAB_RUN/pool_far --pool-id 2 > $LAB_RUN/far2.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/near2 --device cuda:2 --gpus 2 --seed 9496 $C $M $D $W --pool $LAB_RUN/pool_near --pool-id 2 > $LAB_RUN/near2.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/hold --device cuda:2 --gpus 2 --seed 9497 $C $M $D --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  wait
  $P scripts/climb_read.py $LAB_RUN/far0 $LAB_RUN/far1 $LAB_RUN/far2 $LAB_RUN/near0 $LAB_RUN/near1 $LAB_RUN/near2 $LAB_RUN/hold > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $LAB_RUN/far0 $LAB_RUN/far1 $LAB_RUN/far2 $LAB_RUN/near0 $LAB_RUN/near1 $LAB_RUN/near2 $LAB_RUN/hold > $LAB_RUN/move.json 2>&1
---
11-09 evening, owner override D062. 0 Codex, no teacher, judge or LLM, no planner. One change per pool this time; O99
changed two things at once and could not say which kept the camera out.

Two results set this card. The pooled learner changes play within an hour on per-decision credit that replicates (R526,
R527) - and that credit is short-sighted: it learned coins, the camera's quick lift of the place sense, then a press cost,
each within seconds of the decision, while reach, which is decided over minutes, stayed flat or fell. The other two credit
paths, over minutes and by selection among whole lives, never rose above 0.01 agreement in 200 pooled body-hours.

- pool near (three processes, 96 bodies): O99's pay sense - the lowest tenth of the last 20 s - with no press cost and the
  33-s critic. It reads the pay sense alone: camera out, or back as in O97.
- pool far (three processes): the same, with the critic and the credit traces discounting at 0.9995 per tick, a 200-s
  horizon instead of 33 s (ONE_GAMMA). The value of a state then includes the records a life sets minutes later, and the
  per-decision credit carries it.
- hold: the frozen twin under the same holds and pay.

Honest odds: the horizon changing reach inside 100 minutes 0.2; the low tenth alone keeping the camera out 0.5.
