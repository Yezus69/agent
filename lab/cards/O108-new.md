---
id: O108-new
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: Paid each lit tick for ground new to this life in the still sense, weighted by how rare that ground is over all lives - so that standing pays nothing, ground already walked pays nothing and travel on rare ground pays most - and credited through the critic that sees 200 s ahead, the pooled held-decision learner spends more of its course time on the mountain and reaches further up it than the same weights frozen under the same holds
falsifier: over live minutes 40-100 the pooled bodies have no larger share of course ticks on the mountain and above 1,200, no more lives above 1,600 and 2,000 after landing per course body-h, no closer summit approach and no more course cells than the frozen twin and O103-dump's five frozen arms (telemetry, evaluation only); or the camera - C-up in the course above the start weights' in the lead's weights at minute 60 or 100, or first-person view above the twin's share of course ticks; or standing - the stick still on a larger share of course ticks than the twin's; or an instrument failure (a crash, ms per tick above 150, pool under 6 on the lead after minute 3, followers off the lead's policy mark, no pay, no critic published by minute 12, a lead whose averaged agreement stays under 0.02 to minute 30)
primary: share of course ticks on the mountain and above 1,200 / 1,600 / 2,000, lives peaking above 1,600 / 2,000 / 3,000 after landing per course body-h, closest summit approach, course cells, pooled bodies vs the frozen twin (scripts/climb_read.py and the 10-minute curve); walking, still, first-person and press shares (scripts/move_read.py); the lead's weights by place at minutes 30, 60 and 100; deaths per body-h
base_rate: R530 - frozen held pads 26 of 879 course lives above 1,600 in 192.7 course body-h, 3-6 percent of course ticks on the mountain (O103-dump); O107-seen's sustained-rarity pay taught standing and C-up and left the mountain
base_rate_source: R530
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only (first window at 15 live minutes - pool 6, equal policy marks, pay above zero, a critic published and re-read, agreement rising, ms per tick); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  SP=/home/yezus/agent/runs/lab/O105-spot/20261110-054020/fit/spot.pt
  NV=/home/yezus/agent/runs/lab/O105-spot/20261110-054020/memory/novelty_still_b09a.pt
  for f in $S/net.pt $S/writer.pt $SP $NV; do test -f $f || { echo "missing $f"; exit 1; }; done
  mkdir -p $LAB_RUN/pool
  C="--frozen 1 --envs 24 --minutes 100 --archive 1 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.5 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space still --spot $SP --novelty-from $NV --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-new 0.005 --coin-pay 0"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000 --far $LAB_RUN/pool/critic.pt"
  P=~/venvs/gpu/bin/python
  k=0
  R=""
  for a in lead p1 p2 p3 p4 p5; do
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9741 + k)) $C $M $D $W --pool $LAB_RUN/pool --pool-id $k --pool-lead $((k == 0)) > $LAB_RUN/$a.log 2>&1 &
    R="$R $LAB_RUN/$a"
    k=$((k + 1))
    sleep 20
  done
  $P scripts/far_train.py --runs $R --out $LAB_RUN/pool/critic.pt --minutes 97 --rate 2 --device cuda:0 > $LAB_RUN/far_train.log 2>&1 &
  $P scripts/one.py --run $LAB_RUN/hold --device cuda:2 --gpus 2 --seed 9749 $C $M $D --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  wait
  $P scripts/climb_read.py $R $LAB_RUN/hold > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $R $LAB_RUN/hold > $LAB_RUN/move.json 2>&1
---
11-10, owner override D063. No LLM, judge or teacher, no planner, no telemetry in the loop. 0 Codex. Runs beside
O109-told2 (the quarantined true-height pool, continued); nothing of it is read, loaded or used here.

Why this pay. O106-told answered the fork for the lower mountain: told the true height as pay, the same learner moved onto
the mountain within the hour (course time on it 3 to 68 percent, the stick still on 5 percent of course decisions from 26,
lives standing above 1,200 in 64 percent of course lives against 2 percent frozen; not yet above 1,600, and part of its
pay was a jump's apex) - the learner can climb what it is truly paid for, the pay sense is what blocks. O107-seen beside it, paid for records of rarity sustained
over 20 s, learned to stand and press C-up (stick still 0.26 to 0.32 of course decisions, C-up 0.17 to 0.21) and left the
mountain: a sustained reading can only be raised by staying put.

The pay here (--pay-new, scripts/one.py Fresh): each lit tick, 0.005 times how new the place is to this life (one minus
the mean cosine to the four nearest places this life has been, a memory of 600 places sampled once a second, emptied at
each new life) times how rare it is over all lives (the rarity memory's reading over its running median, between 1 and 5),
both in the still sense (R533). Read offline on two frozen arms before this launch: it pays real travel (its 10-s sum
ranks with the true distance covered at 0.65-0.68), the mountain above 800 at 1.3-2.3 times the course field per tick,
standing at under half of moving - and a first-person look-around about as much as travel (0.47-0.55 against 0.50-0.67),
until the life has looked. It does not rank with height gained (-0.15); nothing here knows up from down.

The critic starts blank and is fit on this pool's own recorded states; it reads the trunk state, the life's pay so far
and the pay sense now. Trace 0.5. Everything else is O106-told's command. Frozen twin: one process, no steps.

Honest odds: a larger share of course time on the mountain than the frozen arms 0.3; more lives above 1,600 per course
hour 0.2. The first-person look is the exploit to watch, deaths the second (a new life has been nowhere).
