---
id: O97-pool
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The held-decision learner's signal is real but weak with 32 bodies (R522 and O96 - agreement 0.02-0.05 per decision, written at a few percent of the trust region). Five processes learning as one - 160 bodies in 20 groups, one policy - with a bias the learner moves directly and a ridge chosen by replication, agree several times more strongly, so the layer moves several times further in the same 100 minutes than O96's single learners, and lives reach further than the same weights frozen under the same holds
falsifier: an instrument failure (a crash, ms per tick above 150, followers not on the lead's policy - a write.policy_mark that differs from the lead's on rows a minute apart, pool under 5 on the lead after minute 3, a shuffled twin whose layer or tempo still drifts more than 0.05 RMS in 100 minutes); or no gain - the lead's averaged agreement on every path at or under O96 learn's and its layer moved no further by minute 100; or no learning effect on reach - over live minutes 50-100 the pooled bodies have no more lives above 1,600 and 2,000 after landing per course body-h, no closer summit approach and no more course cells than hold (telemetry, evaluation only)
primary: the lead's write.agree, agree_long, agree_life and logit_rms by minute against O96 learn's; lives peaking above 1,600 / 2,000 / 3,000 after landing per course body-h, closest summit approach, course cells and HUD stars, pooled bodies vs hold (scripts/climb_read.py); what the layer wrote by place (still, presses, tempo)
base_rate: O96 learn, 32 bodies, two halves - averaged agreement per decision 0.02-0.05, over minutes and per life within 0.03 of zero; its reach against hold's and shuf's is R523
base_rate_source: R524
max_hours: 2
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only (first window at 15 live minutes - pool 5 on the lead, the followers' policy_mark equal to the lead's, lives selected, record pay, ms per tick); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  for f in net.pt writer.pt; do test -f $S/$f || { echo "missing $S/$f"; exit 1; }; done
  C="--frozen 1 --envs 32 --minutes 100 --archive 1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.8 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-smooth 0.99"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000"
  P=~/venvs/gpu/bin/python
  mkdir -p $LAB_RUN/pool
  $P scripts/one.py --run $LAB_RUN/lead --device cuda:0 --gpus 0 --seed 9431 $C $M $D $W --pool $LAB_RUN/pool --pool-id 0 --pool-lead 1 > $LAB_RUN/lead.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/p1 --device cuda:1 --gpus 1 --seed 9432 $C $M $D $W --pool $LAB_RUN/pool --pool-id 1 > $LAB_RUN/p1.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/p2 --device cuda:2 --gpus 2 --seed 9433 $C $M $D $W --pool $LAB_RUN/pool --pool-id 2 > $LAB_RUN/p2.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/p3 --device cuda:0 --gpus 0 --seed 9434 $C $M $D $W --pool $LAB_RUN/pool --pool-id 3 > $LAB_RUN/p3.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/p4 --device cuda:1 --gpus 1 --seed 9435 $C $M $D $W --pool $LAB_RUN/pool --pool-id 4 > $LAB_RUN/p4.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/hold --device cuda:1 --gpus 1 --seed 9436 $C $M $D --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/shuf --device cuda:0 --gpus 0 --seed 9437 $C $M $D $W --write-shuffle 1 > $LAB_RUN/shuf.log 2>&1 &
  wait
  $P scripts/climb_read.py $LAB_RUN/lead $LAB_RUN/p1 $LAB_RUN/p2 $LAB_RUN/p3 $LAB_RUN/p4 $LAB_RUN/hold $LAB_RUN/shuf > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $LAB_RUN/lead $LAB_RUN/p1 $LAB_RUN/p2 $LAB_RUN/p3 $LAB_RUN/p4 $LAB_RUN/hold $LAB_RUN/shuf > $LAB_RUN/move.json 2>&1
---
11-09 evening, owner override D062. 0 Codex, no teacher, judge or LLM, no planner. O96's mechanism with three changes to
the learner, all from what O93-O96 showed.

- Pooled bodies. The agreement between independent groups of bodies is the share of a credit estimate that replicates;
  with 32 bodies it reads 0.02-0.05 per decision, so a step is written at a few percent of its trust region - after 30
  minutes O96's learners had changed no press or stick probability in the third decimal. Five
  processes now learn as one (--pool): each writes the credit its bodies earned on each path, per group; the lead adds
  the others' groups to its own, takes the step and writes the policy; the rest play that policy within one solve.
- A harder gate. In O96 the shuffled twin's tempo logit still drifted (0.35 RMS in 23 minutes): two halves can agree by
  luck on one logit, and only the lucky side passed. Now there are four groups per process (20 in the pool); the mean
  agreement between pairs counts less its own standard error, averaged over ten minutes as before. shuf (one process,
  four groups) checks that gate: its tempo and layer should now stay where they are.
- A bias and a chosen ridge. The first things to learn are the same in every state - press this less, hold longer - and
  the layer had no direct handle for that; it now has a per-action and a tempo bias (net.fast_b, fast_hb). And the
  actor's ridge, set for a lifetime of decisions, is now chosen each solve among 1, 10, 100, 1,000 and 10,000 as the one whose
  steps the groups agree on most, over a 60-minute window. R523: recomputed on one scale, O96's 60-minute-window learner
  agrees at +0.06 with ridge 1, +0.18 with 10 and +0.36 with 100, while the 10-minute-window learners sit in the noise at
  every ridge - the signal needs both the data and the regularisation.
- Imitating a life far above its peers. A rare decisive life - a star, or a reach nothing else got near - cannot
  replicate across groups when it happens, so the gate alone would discard it. A life paid at least 5 peer spreads above
  its peers is also written directly, 0.15 RMS per life, once (--write-elite); the first launch (R524) showed the rule
  firing on a few coins while peers had earned nothing, so it now needs 50 peer lives and a spread of at least one unit of pay. The shuffled twin writes another body's
  choices with that life's fitness.
- 30-game-minute games. With 10-minute lives from power-on (O95, O96) 68 percent of lives under mixed holds never reach
  the course (median 4.5 minutes to get there) and course time is 14 percent, against 50 percent for short holds in
  hour-long games, where a death puts Mario back beside the painting. Thirty minutes keeps power-on practice in every
  body's hour and gives the course most of the time; lives for the pay and for selection are then mostly death to death.
- hold is the frozen twin under the same holds and pay; O96's learn is the single 32-body learner from the same start.
