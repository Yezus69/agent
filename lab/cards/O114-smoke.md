---
id: O114-smoke
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
diagnostic: oracle
hypothesis: Both new wirings run end to end before the long runs use them - the true-place sense (--oracle-place, its start memory built from the frozen recording) pays ground new to this life, and with --pad-off 3,4,5,6 no camera button is ever pressed while the pixel new-ground pay still flows; the trainer, now reading windows across chunks without a second copy, publishes a critic
falsifier: a crash in any process or trainer; no pay in either arm after minute 2; a camera button pressed in the camera-off processes; pay while every body stands; a non-finite loss; no critic published
primary: pay.up per minute by process; press shares of C_LEFT, C_RIGHT, C_UP, C_DOWN in the camera-off processes; the trainers' rows and GPU memory
base_rate: none - a plumbing pass
base_rate_source: R547
max_hours: 0.15
codex_budget_pct: 0
p_success: 0.8
stop: a crash; the planned end at 5 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  SP=/home/yezus/agent/runs/lab/O105-spot/20261110-080154/fit/spot.pt
  NV=/home/yezus/agent/runs/lab/O105-spot/20261110-080154/memory/novelty_place_b09a.pt
  DM=/home/yezus/agent/runs/lab/O103-dump/20261110-043217/b09a
  for f in $S/net.pt $S/writer.pt $SP $NV; do test -f $f || { echo "missing $f"; exit 1; }; done
  mkdir -p $LAB_RUN/cells/pool $LAB_RUN/nocam/pool
  P=~/venvs/gpu/bin/python
  $P scripts/true_mem.py $DM $LAB_RUN/true_mem.pt 400 > $LAB_RUN/true_mem.log 2>&1 || { echo "no start memory"; exit 1; }
  C="--frozen 1 --envs 8 --minutes 5 --archive 0 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.5 --write-cap 3.0 --plan off --log-every 30"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  DC="--novelty-progress 1 --oracle-place 400 --novelty-from $LAB_RUN/true_mem.pt --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-new 0.001 --coin-pay 0"
  DN="--novelty-progress 1 --novelty-space place --spot $SP --novelty-from $NV --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-new 0.005 --coin-pay 0 --pad-off 3,4,5,6"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000"
  A=$LAB_RUN/cells
  $P scripts/one.py --run $A/lead --device cuda:2 --gpus 2 --seed 9831 $C $M $DC $W --far $A/pool/critic.pt --pool $A/pool --pool-id 0 --pool-lead 1 > $A/lead.log 2>&1 &
  $P scripts/one.py --run $A/p1 --device cuda:2 --gpus 2 --seed 9832 $C $M $DC $W --far $A/pool/critic.pt --pool $A/pool --pool-id 1 --pool-lead 0 > $A/p1.log 2>&1 &
  $P scripts/far_train.py --runs $A/lead $A/p1 --out $A/pool/critic.pt --minutes 4.6 --pub 20 --rate 2 --device cuda:0 > $A/far_train.log 2>&1 &
  B=$LAB_RUN/nocam
  $P scripts/one.py --run $B/lead --device cuda:2 --gpus 2 --seed 9841 $C $M $DN $W --far $B/pool/critic.pt --pool $B/pool --pool-id 0 --pool-lead 1 > $B/lead.log 2>&1 &
  $P scripts/one.py --run $B/hold --device cuda:2 --gpus 2 --seed 9849 $C $M $DN --write-step 0 > $B/hold.log 2>&1 &
  $P scripts/far_train.py --runs $B/lead --out $B/pool/critic.pt --minutes 4.6 --pub 20 --rate 2 --device cuda:1 > $B/far_train.log 2>&1 &
  wait
---
11-10, owner override D063. A five-minute plumbing pass of the two diagnostic wirings of O114-cells and O115-nocam,
nothing else running. Oracle, quarantined (H1, D004): the cells arm reads true positions as its place sense; nothing of
it is a parent, input, baseline or pay of anything else. Nothing is read from this pass but whether every link runs.
