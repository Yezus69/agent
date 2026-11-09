---
id: O97-trace
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The pooled learner runs on real play - four processes write their groups' credit, the lead reads all four and writes the policy, the followers play it within a solve, the bias and the chosen ridge are reported, and nothing slows or crashes
falsifier: a crash; ms per tick above 150; pool under 4 on the lead after minute 3; a follower whose write.policy_mark differs from the lead's a minute later; no ridge reported; a single-process learner that does not run
primary: write.pool, write.policy_mark lead vs followers, write.agree and agree_ridge, write.bias_rms, ms per tick (run logs)
base_rate: none - new code paths
base_rate_source: R522
max_hours: 0.5
codex_budget_pct: 0
p_success: 0.7
stop: instrument failures only; the planned end at 9 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  for f in net.pt writer.pt; do test -f $S/$f || { echo "missing $S/$f"; exit 1; }; done
  C="--frozen 1 --envs 32 --minutes 9 --archive 1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.8 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-smooth 0.99"
  W="--write-life 1 --write-long 1800 --write-elite 5"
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
  $P scripts/one.py --run $LAB_RUN/single --device cuda:1 --gpus 1 --seed 9435 $C $M $D $W > $LAB_RUN/single.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/hold --device cuda:2 --gpus 2 --seed 9436 $C $M $D --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/shuf --device cuda:2 --gpus 2 --seed 9437 $C $M $D $W --write-shuffle 1 > $LAB_RUN/shuf.log 2>&1 &
  wait
  $P scripts/climb_read.py $LAB_RUN/lead $LAB_RUN/p1 $LAB_RUN/p2 $LAB_RUN/p3 $LAB_RUN/single $LAB_RUN/hold $LAB_RUN/shuf > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $LAB_RUN/lead $LAB_RUN/p1 $LAB_RUN/p2 $LAB_RUN/p3 $LAB_RUN/single $LAB_RUN/hold $LAB_RUN/shuf > $LAB_RUN/move.json 2>&1
---
11-09, owner override D062. The short trace of O97-pool's exact command: pooling, groups with an error bar, the bias and
the chosen ridge. Nine minutes: one wave of restarts, so lives are selected once.
