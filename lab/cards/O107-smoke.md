---
id: O107-smoke
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The pixel-paid path of O107-seen runs end to end on its exact flags - two pooled processes of 8 bodies read rarity in the still sense, are paid each rise of the life's own record on it, start with no critic and take up the one the online trainer publishes from their own recorded states
falsifier: a crash in either process or in the trainer; no record pay; the critic never published or never read (far_loads absent); a non-finite loss
primary: record pay (pay.up) above zero; far_loads and far_td in the lead's write stats after the trainer's first row; the trainer's rows (streams, loss); the still rarity's mean and range in the log
base_rate: none - a plumbing pass
base_rate_source: R531
max_hours: 0.2
codex_budget_pct: 0
p_success: 0.7
stop: a crash; the planned end at 7 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  SP=/home/yezus/agent/runs/lab/O105-spot/20261110-050321/fit/spot.pt
  for f in $S/net.pt $S/writer.pt $SP; do test -f $f || { echo "missing $f"; exit 1; }; done
  mkdir -p $LAB_RUN/pool
  C="--frozen 1 --envs 8 --minutes 7 --archive 0 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.8 --write-cap 3.0 --plan off --log-every 30"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space still --spot $SP --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-quantile 0.1 --pay-window 200 --pay-own 1 --coin-pay 0"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000 --far $LAB_RUN/pool/critic.pt"
  P=~/venvs/gpu/bin/python
  $P scripts/one.py --run $LAB_RUN/lead --device cuda:1 --gpus 1 --seed 9793 $C $M $D $W --pool $LAB_RUN/pool --pool-id 0 --pool-lead 1 > $LAB_RUN/lead.log 2>&1 &
  $P scripts/one.py --run $LAB_RUN/p1 --device cuda:1 --gpus 1 --seed 9794 $C $M $D $W --pool $LAB_RUN/pool --pool-id 1 --pool-lead 0 > $LAB_RUN/p1.log 2>&1 &
  $P scripts/far_train.py --runs $LAB_RUN/lead $LAB_RUN/p1 --out $LAB_RUN/pool/critic.pt --minutes 6.5 --pub 20 --rate 5 --device cuda:1 > $LAB_RUN/far_train.log 2>&1 &
  wait
---
11-10, owner override D063. A seven-minute plumbing pass of O107-seen's path beside the running recording (O103-dump):
two small processes, the interim still sense of O105-spot, no start memory, a blank critic. No telemetry in the loop.
Nothing is read from it but whether every link runs.
