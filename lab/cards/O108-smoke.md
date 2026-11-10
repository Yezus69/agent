---
id: O108-smoke
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The new-ground pay path runs end to end - two pooled processes of 8 bodies are paid each lit tick for ground new to this life in the still sense, weighted by its rarity over all lives, record the pay sense and the life's pay so far for the critic, and take up the critic the trainer publishes
falsifier: a crash in either process or in the trainer; no pay (pay.up zero after minute 2); pay while every body stands; a non-finite loss
primary: pay.up per minute by process; the trainer's rows; dump columns phis (the pay sense) and peak (the life's pay so far)
base_rate: none - a plumbing pass
base_rate_source: R535
max_hours: 0.15
codex_budget_pct: 0
p_success: 0.7
stop: a crash; the planned end at 5 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  SP=/home/yezus/agent/runs/lab/O105-spot/20261110-054020/fit/spot.pt
  NV=/home/yezus/agent/runs/lab/O105-spot/20261110-054020/memory/novelty_still_b09a.pt
  for f in $S/net.pt $S/writer.pt $SP $NV; do test -f $f || { echo "missing $f"; exit 1; }; done
  mkdir -p $LAB_RUN/pool
  C="--frozen 1 --envs 8 --minutes 5 --archive 0 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.5 --write-cap 3.0 --plan off --log-every 30"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space still --spot $SP --novelty-from $NV --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-new 0.005 --coin-pay 0"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000 --far $LAB_RUN/pool/critic.pt"
  P=~/venvs/gpu/bin/python
  $P scripts/one.py --run $LAB_RUN/lead --device cuda:2 --gpus 2 --seed 9795 $C $M $D $W --pool $LAB_RUN/pool --pool-id 0 --pool-lead 1 > $LAB_RUN/lead.log 2>&1 &
  $P scripts/one.py --run $LAB_RUN/p1 --device cuda:2 --gpus 2 --seed 9796 $C $M $D $W --pool $LAB_RUN/pool --pool-id 1 --pool-lead 0 > $LAB_RUN/p1.log 2>&1 &
  $P scripts/far_train.py --runs $LAB_RUN/lead $LAB_RUN/p1 --out $LAB_RUN/pool/critic.pt --minutes 4.6 --pub 20 --rate 2 --device cuda:2 > $LAB_RUN/far_train.log 2>&1 &
  wait
---
11-10, owner override D063. A five-minute plumbing pass of the new-ground pay (--pay-new) beside the last half hour of
O106-told and O107-seen: two small processes on the PRO 5000, the still sense and its start memory, a blank critic. No
telemetry in the loop. Nothing is read from it but whether every link runs.
