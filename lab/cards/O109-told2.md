---
id: O109-told2
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
diagnostic: oracle
hypothesis: How far the truth carries this learner. Continued for another 100 minutes from O106-told's final layer, statistics and critic, told the true height of the ground it stands on as pay, the pooled learner goes on from the lower mountain it learned in the first hour up the ball path - more lives standing above 1,600 and 2,000 than in O106-told's last 30 minutes
falsifier: over live minutes 20-100 the pooled bodies have no more lives standing above 1,600 and 2,000 after landing per course body-h than O106-told's last 30 minutes, and no closer grounded approach to the summit plateau - then one hour was the learner's reach on this pay; or an instrument failure (a crash, ms per tick above 150, pool under 5 on the lead after minute 3, followers off the lead's policy mark, the critic never re-read)
primary: lives whose grounded peak passes 1,200 / 1,600 / 2,000 / 3,000 after landing per course body-h, closest grounded summit approach, share of course ticks on the mountain by 10-minute window; ticks within 500 of the summit plateau and a looked-at sheet of them; HUD stars
base_rate: O106-told (its result id is recorded when it ends) - minutes 40-75, lives standing above 1,200 in 82 of 128 course lives, above 1,600 in 1, mean grounded life peak 1,155 against 331 frozen
base_rate_source: R534
max_hours: 2
codex_budget_pct: 0
p_success: 0.4
stop: instrument failures only (first window at 10 live minutes - pool 5, equal policy marks, record pay above zero, the critic re-read, ms per tick); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  T=/home/yezus/agent/runs/lab/O106-told/20261110-054448
  for a in lead p1 p2 p3 p4; do for f in net.pt writer.pt; do test -f $T/$a/$f || { echo "missing $T/$a/$f"; exit 1; }; done; done
  test -f $T/pool/critic.pt || { echo "missing critic"; exit 1; }
  mkdir -p $LAB_RUN/pool
  cp $T/pool/critic.pt $LAB_RUN/pool/critic.pt
  C="--frozen 1 --envs 24 --minutes 100 --archive 1 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --write 1000 --write-lam 0.5 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-quantile 0.1 --pay-window 200 --pay-own 1 --oracle-up 2 --coin-pay 0"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000 --far $LAB_RUN/pool/critic.pt"
  P=~/venvs/gpu/bin/python
  k=0
  R=""
  for a in lead p1 p2 p3 p4; do
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9761 + k)) $C $M $D $W --ckpt $T/$a/net.pt --write-from $T/$a/writer.pt --pool $LAB_RUN/pool --pool-id $k --pool-lead $((k == 0)) > $LAB_RUN/$a.log 2>&1 &
    R="$R $LAB_RUN/$a"
    k=$((k + 1))
    sleep 20
  done
  $P scripts/far_train.py --runs $R --init $LAB_RUN/pool/critic.pt --out $LAB_RUN/pool/critic.pt --minutes 97 --rate 2 --device cuda:1 > $LAB_RUN/far_train.log 2>&1 &
  wait
  $P scripts/climb_read.py $R > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $R > $LAB_RUN/move.json 2>&1
---
11-10, owner override D063. No LLM, judge or teacher, no planner. 0 Codex. Runs beside O108-new (the pixel-paid pool
and the frozen twin).

Oracle, quarantined (H1, D004): the pay is true height on the mountain from telemetry, and this card continues O106-told's
own quarantined layer, statistics and critic - each of five processes from its own final net.pt and writer.pt, so no
process's old statistics are counted twice. Nothing here is a parent, input, baseline or pay of anything else, counts as the
agent's learning or passes a rung.

One change to the pay, a repaired instrument: --oracle-up 2 reads the height of the ground stood on (in the air the
reading cannot rise). O106-told's reading paid a jump's apex and a cannon shot, and its layer learned to jump (A on 0.52
of course decisions from 0.31); the 4,198 I first read as the summit was a body in the air, 2,340 from the plateau.

Why continue it. By minute 75 O106-told's lives stood above 1,200 in 64 percent of course lives against 2 percent frozen
(mean grounded life peak 1,155 against 331) - the lower mountain learned inside the hour - and no more often above 1,600
than frozen play: the ball path is not learned yet. This run asks whether the truth carries the same learner up that
path in another 100 minutes, or whether an hour was its reach. If bodies get to the top, a looked-at sheet of what they do
in front of King Bob-omb, with a pay that has nothing more to give there (a star still pays 50), is the list of what a
pixel pay and the learner still owe after the climb.

Honest odds: more lives standing above 1,600 per course hour than O106-told's last 30 minutes 0.4; a body within 500 of
the summit plateau 0.15; a star from this pool about one percent.
