---
id: O111-gated
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: With the new-ground pay read in the place sense that matches ground across lives at 0.98 and paid only on frames the agent's own travelling reading passes, a first-person look pays nothing - the pooled learner then leaves C-up where it started, stands less, and spends more of its course time on the mountain than the same weights frozen under the same holds
falsifier: the camera - C-up in the course above the start weights' in the lead's weights at minute 60 or 100, or first-person view above the twin's share of course ticks; or no gain - over live minutes 40-100 no larger share of course ticks on the mountain, no higher mean height stood at per course life and no more lives standing above 1,200 than the frozen twin and O103-dump's five frozen arms (telemetry, evaluation only); or an instrument failure (a crash, ms per tick above 150, pool under 6 on the lead after minute 3, followers off the lead's policy mark, no pay, the gate passing under 5 or over 80 percent of lit ticks, no critic published by minute 12, a lead whose averaged agreement stays under 0.02 to minute 30)
primary: C-up, stick-still and first-person shares against the twin (weights by place at 30, 60, 100; scripts/move_read.py); share of course ticks on the mountain, mean height stood at and lives standing above 1,200 / 1,600 per course life (scripts/climb_read.py stood_on_mountain); the share of lit ticks the gate passes; deaths per body-h
base_rate: O108-new - the same pay in the still sense without a gate, C-up 0.17 to 0.38 of course decisions by minute 45, 1 percent of course time on the mountain against the twin's 3 (its result id is recorded when it ends); R538 - told the true height, lives stand above 1,200 in 71 percent of course lives against 2 percent frozen
base_rate_source: R538
max_hours: 2
codex_budget_pct: 0
p_success: 0.25
stop: instrument failures only (first window at 15 live minutes - pool 6, equal policy marks, pay above zero, the gate's share, a critic published and re-read, agreement rising, ms per tick); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  SP=/home/yezus/agent/runs/lab/O105-spot/20261110-080154/fit/spot.pt
  NV=NOVPT
  G=GATEPT
  for f in $S/net.pt $S/writer.pt $SP $NV $G; do test -f $f || { echo "missing $f"; exit 1; }; done
  mkdir -p $LAB_RUN/pool
  C="--frozen 1 --envs 24 --minutes 100 --archive 1 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.5 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space place --spot $SP --novelty-from $NV --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-new 0.005 --pay-gate $G --coin-pay 0"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000 --far $LAB_RUN/pool/critic.pt"
  P=~/venvs/gpu/bin/python
  k=0
  R=""
  for a in lead p1 p2 p3 p4 p5; do
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9781 + k)) $C $M $D $W --pool $LAB_RUN/pool --pool-id $k --pool-lead $((k == 0)) > $LAB_RUN/$a.log 2>&1 &
    R="$R $LAB_RUN/$a"
    k=$((k + 1))
    sleep 20
  done
  $P scripts/far_train.py --runs $R --out $LAB_RUN/pool/critic.pt --minutes 97 --rate 2 --device cuda:0 > $LAB_RUN/far_train.log 2>&1 &
  $P scripts/one.py --run $LAB_RUN/hold --device cuda:2 --gpus 2 --seed 9789 $C $M $D --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  wait
  $P scripts/climb_read.py $R $LAB_RUN/hold > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $R $LAB_RUN/hold > $LAB_RUN/move.json 2>&1
---
11-10, owner override D063. No LLM, judge or teacher, no planner, no telemetry in the loop. 0 Codex. Runs beside
O112-plain (the same pay and place sense without the gate). Nothing of the quarantined oracle runs is read or loaded.

What changed from O108-new, and why two things at once: the place sense (Place, R542 - place across lives 0.98 against
0.93, standing a fifth of moving against a third) and the gate (O110-gate). O112-plain beside this run changes the sense
alone, so the gate's part can be read off the difference; O108-new is the sense's baseline.

The pay: each lit tick, 0.005 times how new the place is to this life times its rarity over all lives (1 to 5) times
whether the frame reads as travelling (scripts/travel_fit.py: a linear discriminant on the pooled token statistics and
their change over 0.3 s, fit from the agent's own pads). The rarity memory starts as the frozen play's own in this sense.

Honest odds: C-up no higher than the start weights' at minute 60, 0.5; more course time on the mountain than frozen
play, 0.25 - nothing in this pay knows up from down; it pays going somewhere new, and the mountain is one such place.
