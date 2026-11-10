---
id: O101-far
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The pooled learner's per-decision credit is short-sighted because its critic looks 33 s ahead, while how far a life gets is decided over minutes. One pool of six processes whose critic and credit traces look 200 s ahead, paid only for a life's records on the low-tenth place sense and its HUD with no press cost, reaches further up the mountain than the same weights frozen under the same holds, and keeps the camera out
falsifier: an instrument failure (a crash, ms per tick above 150, pool under 6 on the lead after minute 3, followers off the lead's policy mark, record pay at zero after 20 lives, a lead whose averaged agreement stays under 0.02 to minute 30); or the camera - C-up or camera-left/right in the course above the start weights' in the lead's weights at minute 60 or 100; or no gain - over live minutes 50-100 the pooled bodies have no more lives above 1,600 and 2,000 after landing per course body-h, no closer summit approach, no more course cells and no more course time than hold (telemetry, evaluation only)
primary: lives peaking above 1,600 / 2,000 / 3,000 after landing per course body-h, closest summit approach, course cells, course time, HUD stars and coins, pooled bodies vs hold (scripts/climb_read.py); walking, still, first-person and press shares by window (scripts/move_read.py); the lead's weights by place at minutes 60 and 100; its agreements and steps by minute
base_rate: O97-pool and O99-pay with the 33-s critic - reach flat or worse than the frozen twin (2 of 534 and 2 of 576 pooled course lives above 1,600), camera in under the 10-s mean pay sense, a press cost learned instead of reach
base_rate_source: R528
max_hours: 2
codex_budget_pct: 0
p_success: 0.2
stop: instrument failures only (first window at 15 live minutes - pool 6, equal policy marks, lives selected, record pay, agreement rising); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  for f in net.pt writer.pt; do test -f $S/$f || { echo "missing $S/$f"; exit 1; }; done
  C="--frozen 1 --envs 32 --minutes 100 --archive 1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.8 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-quantile 0.1 --pay-window 200"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000"
  P=~/venvs/gpu/bin/python
  mkdir -p $LAB_RUN/pool
  k=0
  for a in lead p1 p2 p3 p4 p5; do
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9501 + k)) $C $M $D $W --pool $LAB_RUN/pool --pool-id $k --pool-lead $((k == 0)) > $LAB_RUN/$a.log 2>&1 &
    k=$((k + 1))
    sleep 20
  done
  $P scripts/one.py --run $LAB_RUN/hold --device cuda:2 --gpus 2 --seed 9507 $C $M $D --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  wait
  $P scripts/climb_read.py $LAB_RUN/lead $LAB_RUN/p1 $LAB_RUN/p2 $LAB_RUN/p3 $LAB_RUN/p4 $LAB_RUN/p5 $LAB_RUN/hold > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $LAB_RUN/lead $LAB_RUN/p1 $LAB_RUN/p2 $LAB_RUN/p3 $LAB_RUN/p4 $LAB_RUN/p5 $LAB_RUN/hold > $LAB_RUN/move.json 2>&1
---
11-09 evening, owner override D062. 0 Codex, no teacher, judge or LLM, no planner. O100-far split the bodies into two
pools of three and neither could act (R528, mine); this is its far arm with all six processes in one pool (192 bodies, 24
groups) and the frozen twin.

Why the horizon. The pooled learner changes play within an hour on per-decision credit that replicates, and twice it
learned what pays within seconds of a decision - the camera's lift of the place sense (R526), then a press cost (R527) -
while reach, decided over minutes, stayed flat or fell. The credit paths built for minutes and for whole lives never rose
above 0.01 agreement in 200 pooled body-hours. The per-decision path is fed by a critic with a 33-s horizon; here the
critic and the traces discount at 0.9995 per tick, 200 s (ONE_GAMMA), so a state's value includes the records its life sets
minutes later and the credit that does replicate carries it. R528's one reading: at equal bodies the 200-s critic's credit
agreed from the first minutes, the 33-s critic's did not.

The pay is O99's sense (the lowest tenth of the last 20 s) with no press cost: if the camera comes back in the weights, the
low tenth alone does not keep it out. Honest odds: reach above the frozen twin's inside 100 minutes 0.2.
