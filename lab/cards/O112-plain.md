---
id: O112-plain
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The place sense alone is not enough - paid for ground new to this life in the place sense that matches ground across lives at 0.98, the pooled learner still finds the camera (C-up above the start weights' by minute 60), as it did in the still sense (R543)
falsifier: C-up in the course no higher than the start weights' in the lead's weights at minutes 60 and 100 and C-up presses no higher than the twin's share of course ticks - then the better place sense alone kept the camera out; or an instrument failure (a crash, ms per tick above 150, pool under 5 on the lead after minute 3, followers off the lead's policy mark, no pay, no critic published by minute 12, a lead whose averaged agreement stays under 0.02 to minute 30)
primary: C-up, stick-still and first-person shares against the twin (weights by place at 30, 60, 100; scripts/move_read.py); share of course ticks on the mountain, mean height stood at and lives standing above 1,200 per course life (scripts/climb_read.py stood_on_mountain)
base_rate: R543 - the same pay in the still sense, C-up 0.17 to 0.54 of course decisions, no life standing above 1,200
base_rate_source: R543
max_hours: 2
codex_budget_pct: 0
p_success: 0.7
stop: instrument failures only (first window at 15 live minutes); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  SP=/home/yezus/agent/runs/lab/O105-spot/20261110-080154/fit/spot.pt
  NV=/home/yezus/agent/runs/lab/O105-spot/20261110-080154/memory/novelty_place_b09a.pt
  for f in $S/net.pt $S/writer.pt $SP $NV; do test -f $f || { echo "missing $f"; exit 1; }; done
  mkdir -p $LAB_RUN/pool
  C="--frozen 1 --envs 24 --minutes 100 --archive 1 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.5 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space place --spot $SP --novelty-from $NV --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-new 0.005 --coin-pay 0"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000 --far $LAB_RUN/pool/critic.pt"
  P=~/venvs/gpu/bin/python
  k=0
  R=""
  for a in lead p1 p2 p3 p4; do
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9801 + k)) $C $M $D $W --pool $LAB_RUN/pool --pool-id $k --pool-lead $((k == 0)) > $LAB_RUN/$a.log 2>&1 &
    R="$R $LAB_RUN/$a"
    k=$((k + 1))
    sleep 20
  done
  $P scripts/far_train.py --runs $R --out $LAB_RUN/pool/critic.pt --minutes 97 --rate 2 --device cuda:0 > $LAB_RUN/far_train.log 2>&1 &
  $P scripts/one.py --run $LAB_RUN/hold --device cuda:2 --gpus 2 --seed 9809 $C $M $D --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  wait
  $P scripts/climb_read.py $R $LAB_RUN/hold > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $R $LAB_RUN/hold > $LAB_RUN/move.json 2>&1
---
11-10, owner override D063. No LLM, judge or teacher, no planner, no telemetry in the loop. 0 Codex. Unattended; runs
beside O113-told3 (the quarantined true-height pool, of which nothing is read or loaded here).

The control that is left after O110-gate failed (R545 - a linear travelling reading cannot tell travel from a look, so
O111-gated is not launched): the same new-ground pay as O108-new (R543) with one change, the place sense (Place, R542 -
place across lives 0.98 against 0.93, standing paid a fifth of moving against a third, a first-person look still paid
like travel). Five processes of 24 bodies and a frozen twin. Its hypothesis is a negative one on purpose: if the better
place sense alone keeps the camera out, this run says so, and how the learner farms it says what the sense must learn.

Honest odds: the camera kept out, 0.3; more course time on the mountain than the twin, 0.15.
