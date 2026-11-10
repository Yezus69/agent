---
id: O106-smoke
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
diagnostic: oracle
hypothesis: The new path of O106-told runs end to end on its exact flags - two pooled processes of 8 bodies take per-decision credit from the far critic, are paid each rise of the life's own record of true height (quarantined diagnostic), record their states without tokens, and the online critic trainer follows both and republishes the critic they re-read
falsifier: a crash in either process or in the trainer; no dump chunk; the critic never re-read (far_loads stays 1); the trainer never sees two streams; a non-finite loss
primary: far_loads, far_v_sd and far_td in the lead's write stats; the trainer's rows (streams, held-out explained variance, loss); record pay above zero; dump chunks with a peak column and no tokens
base_rate: none - a plumbing pass
base_rate_source: R530
max_hours: 0.2
codex_budget_pct: 0
p_success: 0.7
stop: a crash; the planned end at 6 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  F=/home/yezus/agent/runs/lab/O104-far/20261110-043647/fit/far.pt
  for f in $S/net.pt $S/writer.pt $F; do test -f $f || { echo "missing $f"; exit 1; }; done
  mkdir -p $LAB_RUN/pool
  cp $F $LAB_RUN/pool/critic.pt
  C="--frozen 1 --envs 8 --minutes 6 --archive 0 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.8 --write-cap 3.0 --plan off --log-every 30"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-quantile 0.1 --pay-window 200 --pay-own 1 --oracle-up 1 --coin-pay 0"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000 --far $LAB_RUN/pool/critic.pt"
  P=~/venvs/gpu/bin/python
  $P scripts/one.py --run $LAB_RUN/lead --device cuda:2 --gpus 2 --seed 9791 $C $M $D $W --pool $LAB_RUN/pool --pool-id 0 --pool-lead 1 > $LAB_RUN/lead.log 2>&1 &
  $P scripts/one.py --run $LAB_RUN/p1 --device cuda:2 --gpus 2 --seed 9792 $C $M $D $W --pool $LAB_RUN/pool --pool-id 1 --pool-lead 0 > $LAB_RUN/p1.log 2>&1 &
  $P scripts/far_train.py --runs $LAB_RUN/lead $LAB_RUN/p1 --init $LAB_RUN/pool/critic.pt --out $LAB_RUN/pool/critic.pt --minutes 5.5 --pub 20 --rate 5 --device cuda:2 > $LAB_RUN/far_train.log 2>&1 &
  wait
---
11-10, owner override D063. A six-minute plumbing pass of O106-told's new path beside the running recording (O103-dump):
two small processes on the PRO 5000, the plumbing-pass critic of O104-far as the start. Oracle pay, quarantined (H1, D004).
Nothing is read from it but whether every link runs.
