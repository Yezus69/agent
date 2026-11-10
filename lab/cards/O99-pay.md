---
id: O99-pay
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: O97's pooled learner followed its pay into the camera - by minute 60 its layer had doubled first-person view in the course and shortened holds. With the pay sense read as the lowest tenth of its last 20 s, so a place counts as new only while nearly every view of it is, and with every button press costing a little, the same learner turns toward what the pay is meant for - camera and idle presses fall, time walking rises, and its bodies reach further up the mountain than the frozen twin's
falsifier: an instrument failure (a crash, ms per tick above 150, pool under 5, followers off the lead's policy mark, record pay at zero after 20 lives, press cost at zero); or the camera again - in the weights read by place at minute 60 and 100, first-person view (C-up) or camera-left/right in the course above the start weights'; or no gain in play - over live minutes 50-100 the pooled bodies have no more lives above 1,600 and 2,000 after landing per course body-h, no closer summit approach, no more course cells and no more walking than hold (telemetry, evaluation only)
primary: the weights by place at minutes 30, 60 and 100 (still, presses, tempo); walking, still and first-person shares by 15-minute window, pooled bodies vs hold (scripts/move_read.py); lives peaking above 1,600 / 2,000 / 3,000 after landing per course body-h, closest summit approach, course cells and HUD stars (scripts/climb_read.py); the lead's agreements and steps by minute
base_rate: O97-pool - what its layer wrote by minute 60 and its pooled bodies' reach against its hold arm (R526)
base_rate_source: R525
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only (first window at 15 live minutes - pool 5, equal policy marks, lives selected, record pay, press cost); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  for f in net.pt writer.pt; do test -f $S/$f || { echo "missing $S/$f"; exit 1; }; done
  C="--frozen 1 --envs 32 --minutes 100 --archive 1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.8 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-quantile 0.1 --pay-window 200 --press-cost 0.0005"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000"
  P=~/venvs/gpu/bin/python
  mkdir -p $LAB_RUN/pool
  $P scripts/one.py --run $LAB_RUN/lead --device cuda:0 --gpus 0 --seed 9471 $C $M $D $W --pool $LAB_RUN/pool --pool-id 0 --pool-lead 1 > $LAB_RUN/lead.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/p1 --device cuda:1 --gpus 1 --seed 9472 $C $M $D $W --pool $LAB_RUN/pool --pool-id 1 > $LAB_RUN/p1.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/p2 --device cuda:2 --gpus 2 --seed 9473 $C $M $D $W --pool $LAB_RUN/pool --pool-id 2 > $LAB_RUN/p2.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/p3 --device cuda:0 --gpus 0 --seed 9474 $C $M $D $W --pool $LAB_RUN/pool --pool-id 3 > $LAB_RUN/p3.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/p4 --device cuda:1 --gpus 1 --seed 9475 $C $M $D $W --pool $LAB_RUN/pool --pool-id 4 > $LAB_RUN/p4.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/hold --device cuda:2 --gpus 2 --seed 9476 $C $M $D --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/shuf --device cuda:2 --gpus 2 --seed 9477 $C $M $D $W --write-shuffle 1 > $LAB_RUN/shuf.log 2>&1 &
  wait
  $P scripts/climb_read.py $LAB_RUN/lead $LAB_RUN/p1 $LAB_RUN/p2 $LAB_RUN/p3 $LAB_RUN/p4 $LAB_RUN/hold $LAB_RUN/shuf > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $LAB_RUN/lead $LAB_RUN/p1 $LAB_RUN/p2 $LAB_RUN/p3 $LAB_RUN/p4 $LAB_RUN/hold $LAB_RUN/shuf > $LAB_RUN/move.json 2>&1
---
11-09 evening, owner override D062. 0 Codex, no teacher, judge or LLM, no planner. O97's pooled learner, from the same
start, with two changes to what it is paid - nothing else.

O97 showed the learner is now strong enough to follow its pay: agreement across 20 groups rose to 0.25, the layer moved
from 0.43 to 0.77 RMS in an hour, and what it wrote in the course was first-person view 0.12 -> 0.23 of decisions,
camera-left/right up by half, C-down halved, and a switch chance 2.7 times higher. That is the bias R518 and R519 measured
in every rarity read (first-person view +0.5 SD beside place); paying records instead of ticks did not keep it out.

- The pay sense is now the lowest tenth of its last 20 s of lit ticks (--pay-quantile 0.1), not a 10-s mean: a turned
  camera or a first-person look in a known place leaves the familiar views of the last seconds in the window, so it sets no
  record; ground that is new stays new from every view. Offline on old play the low tenth keeps place R2 0.51 against 0.57
  for the mean and a life-peak rank correlation of 0.39 against 0.44 with the true reach; whether it keeps the camera out
  under a learner's pressure is what this card reads. Subtracting what own recent presses predict was tried offline and
  does not remove the first-person bonus.
- Every button press costs 0.0005 when it starts (--press-cost): about 2 units of pay per body-hour at the start weights'
  press rate, against about 3 of record pay. A press has to earn its keep; none did until now.

Arms as O97: five pooled processes (160 bodies, 20 groups), shuf (one process, credit to other bodies), hold (frozen twin
under the same holds and pay).
