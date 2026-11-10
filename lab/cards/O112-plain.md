---
id: O112-plain
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The place sense alone is not enough - paid for ground new to this life in the place sense that matches ground across lives at 0.98, without the travelling gate, the pooled learner still finds the first-person look (C-up above the start weights' by minute 60), as it did in the still sense (O108-new); the gate in O111-gated beside it is what keeps the camera out
falsifier: C-up in the course no higher than the start weights' in the lead's weights at minutes 60 and 100 and first-person view no higher than the twin's share of course ticks - then the better place sense alone closed the look; or an instrument failure (a crash, ms per tick above 150, pool under 5 on the lead after minute 3, followers off the lead's policy mark, no pay, no critic published by minute 12, a lead whose averaged agreement stays under 0.02 to minute 30)
primary: C-up, stick-still and first-person shares against O111-gated's pool and its twin (weights by place at 30, 60, 100; scripts/move_read.py); share of course ticks on the mountain, mean height stood at and lives standing above 1,200 per course life (scripts/climb_read.py)
base_rate: O108-new - the same pay in the still sense, C-up 0.17 to 0.38 of course decisions by minute 45
base_rate_source: R542
max_hours: 2
codex_budget_pct: 0
p_success: 0.7
stop: instrument failures only (first window at 15 live minutes); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  SP=/home/yezus/agent/runs/lab/O105-spot/20261110-080154/fit/spot.pt
  NV=NOVPT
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
  $P scripts/far_train.py --runs $R --out $LAB_RUN/pool/critic.pt --minutes 97 --rate 2 --device cuda:1 > $LAB_RUN/far_train.log 2>&1 &
  wait
  $P scripts/climb_read.py $R > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $R > $LAB_RUN/move.json 2>&1
---
11-10, owner override D063. No LLM, judge or teacher, no planner, no telemetry in the loop. 0 Codex. The control beside
O111-gated: the same new-ground pay in the same place sense (Place, R542) with no travelling gate, five processes of 24
bodies; O111-gated's twin is the frozen reference for both. Its hypothesis is a negative one on purpose: if the better
place sense alone keeps the camera out, the gate is not needed and this run says so.
