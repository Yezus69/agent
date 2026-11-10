---
id: O107-seen
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: Paid each rise of the life's own record on a place sense fit from its own stillness (rarity of where it is, the lowest tenth of the last 20 s, against a memory of the frozen play), and credited per held decision through the critic that sees 200 s ahead, the pooled held-decision learner reaches further up the mountain than the same weights frozen under the same holds, and the camera stays out of its weights
falsifier: over live minutes 40-100 the pooled bodies have no more lives above 1,600 and 2,000 after landing per course body-h than the frozen twin and O103-dump's five frozen arms of the same play, no closer summit approach and no more course cells (telemetry, evaluation only); or the camera - C-up, camera-left or camera-right in the course above the start weights' in the lead's weights at minute 60 or 100, or first-person view above the twin's share of course ticks; or an instrument failure (a crash, ms per tick above 150, pool under 5 on the lead after minute 3, followers off the lead's policy mark, no record pay after 20 lives, no critic published by minute 12, a lead whose averaged agreement stays under 0.02 to minute 30)
primary: lives peaking above 1,600 / 2,000 / 3,000 after landing per course body-h, closest summit approach, course cells, pooled bodies vs the frozen twin (scripts/climb_read.py); walking, still, first-person and press shares by window (scripts/move_read.py); the lead's weights by place at minutes 60 and 100; the critic's held-out explained variance and the learner's agreement by minute
base_rate: R530 - the frozen start weights under held pads put 26 of 879 course lives above 1,600 and 8 above 2,000 in 192.7 course body-h; R529 - the pooled learner on the pooled-token record pay against its peers 4 of 904 against the twin's 4 of 107, camera-left 0.35 from 0.16
base_rate_source: R530
max_hours: 2
codex_budget_pct: 0
p_success: 0.2
stop: instrument failures only (first window at 15 live minutes - pool 5, equal policy marks, record pay above zero, a critic published and re-read, agreement rising, ms per tick); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  SP=SPOTPT
  NV=NOVPT
  for f in $S/net.pt $S/writer.pt $SP $NV; do test -f $f || { echo "missing $f"; exit 1; }; done
  mkdir -p $LAB_RUN/pool
  C="--frozen 1 --envs 24 --minutes 100 --archive 1 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.5 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space still --spot $SP --novelty-from $NV --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-quantile 0.1 --pay-window 200 --pay-own 1 --coin-pay 0"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000 --far $LAB_RUN/pool/critic.pt"
  P=~/venvs/gpu/bin/python
  k=0
  R=""
  for a in lead p1 p2 p3 p4; do
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9721 + k)) $C $M $D $W --pool $LAB_RUN/pool --pool-id $k --pool-lead $((k == 0)) > $LAB_RUN/$a.log 2>&1 &
    R="$R $LAB_RUN/$a"
    k=$((k + 1))
    sleep 20
  done
  $P scripts/far_train.py --runs $R --out $LAB_RUN/pool/critic.pt --minutes 98 --rate 5 --device cuda:2 > $LAB_RUN/far_train.log 2>&1 &
  $P scripts/one.py --run $LAB_RUN/hold --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9721 + k)) $C $M $D --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  wait
  $P scripts/climb_read.py $R $LAB_RUN/hold > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $R $LAB_RUN/hold > $LAB_RUN/move.json 2>&1
---
11-10, owner override D063 ("Build the critic that sees minutes ahead as the next step."). No LLM, judge or teacher, no
planner, no telemetry in the loop. 0 Codex. Runs beside O106-told (the same mechanism told the true climb, a quarantined
diagnostic), twelve processes of 24 bodies on the three GPUs. Nothing of O106-told is read, loaded or used here.

The pay sense (couch/agent/far.py Still, fit by scripts/spot_fit.py on O103-dump's frozen play, card O105-spot): eight
pooled statistics of the frame's tokens, whitened by what changes on the screen while the agent's own stick stays still and
kept where far moments of one life differ - closed form, nothing iterated. On held-out arms it tells near from far ground
across lives and a camera press on the spot from 300 units of travel better than the pooled tokens ('where') do. Rarity is
read against a memory that starts as the frozen play's own (kept by scripts/pay_read.py) and keeps filling from this run.

The pay: each rise of the life's own record of that rarity's lowest tenth over 20 s (--pay-own 1), from the life's first
lit tick, not against its peers; coins pay nothing, a star 50.

The critic starts blank: until the trainer publishes one (about minute 5) the credit is the pay alone; then the far critic
fit on this pool's own recorded states, every eighth body held out.

Everything else is O101-far's command with 24 bodies per process. Frozen twin: one process, the same holds and pay
bookkeeping, no steps; O103-dump's five b09 arms are the same play.

Honest odds: reach above the frozen arms inside 100 minutes 0.2 - a rarity pay is sparse on the climb where the true
height pays every step, and a first-person view still reads rarer than it should in this sense (offline, interim).
