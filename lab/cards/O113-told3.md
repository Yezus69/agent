---
id: O113-told3
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
diagnostic: oracle
hypothesis: The linear layer's cap, not the pay, is what holds the truth-told learner under the ball path. Continued from O109-told2's own nets, statistics and critic on the same ground-height pay with the layer's cap raised from 3.0 to 6.0 RMS, its lives stand above 1,600 and 2,000 more often than in O109-told2
falsifier: over game minutes 30-100 no more lives standing above 1,600 and 2,000 per course life than O109-told2's last 32 game-minutes (8 and 0 of 67), and no closer grounded approach to the summit plateau than 3,850 - then the cap was not the limit, and the limit is the layer's form (linear on a frozen trunk) or the pay's reach; or an instrument failure (a crash, ms per tick above 150, pool under 5 on the lead after minute 3, followers off the lead's policy mark, the critic never re-read, the layer's RMS not rising above 3.0 by minute 30)
primary: lives standing above 1,200 / 1,400 / 1,600 / 2,000 / 3,000 per course life and mean height stood at (scripts/climb_read.py stood_on_mountain), closest grounded summit approach, the layer's RMS by minute; a looked-at sheet of the highest lives
base_rate: R544 - O109-told2, lives standing above 1,400 in 43 of 67 course lives, above 1,600 in 8, none above 2,000, the layer at 3.0 RMS from minute 23
base_rate_source: R544
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only (first window at 10 live minutes - pool 5, equal policy marks, record pay above zero, the critic re-read, ms per tick); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  T=/home/yezus/agent/runs/lab/O109-told2/20261110-072747
  for a in lead p1 p2 p3 p4; do for f in net.pt writer.pt; do test -f $T/$a/$f || { echo "missing $T/$a/$f"; exit 1; }; done; done
  test -f $T/pool/critic.pt || { echo "missing critic"; exit 1; }
  mkdir -p $LAB_RUN/pool
  cp $T/pool/critic.pt $LAB_RUN/pool/critic.pt
  C="--frozen 1 --envs 24 --minutes 100 --archive 1 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --write 1000 --write-lam 0.5 --write-cap 6.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-quantile 0.1 --pay-window 200 --pay-own 1 --oracle-up 2 --coin-pay 0"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000 --far $LAB_RUN/pool/critic.pt"
  P=~/venvs/gpu/bin/python
  k=0
  R=""
  for a in lead p1 p2 p3 p4; do
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9821 + k)) $C $M $D $W --ckpt $T/$a/net.pt --write-from $T/$a/writer.pt --pool $LAB_RUN/pool --pool-id $k --pool-lead $((k == 0)) > $LAB_RUN/$a.log 2>&1 &
    R="$R $LAB_RUN/$a"
    k=$((k + 1))
    sleep 20
  done
  $P scripts/far_train.py --runs $R --init $LAB_RUN/pool/critic.pt --out $LAB_RUN/pool/critic.pt --minutes 97 --rate 2 --device cuda:1 > $LAB_RUN/far_train.log 2>&1 &
  wait
  $P scripts/climb_read.py $R > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $R > $LAB_RUN/move.json 2>&1
---
11-10, owner override D063. No LLM, judge or teacher, no planner. 0 Codex. Unattended; runs beside O112-plain and its
frozen twin.

Oracle, quarantined (H1, D004): the pay is the true height of the ground stood on, from telemetry, and this card continues
O109-told2's own quarantined nets, statistics and critic. Nothing here is a parent, input, baseline or pay of anything
else, counts as the agent's learning or passes a rung.

One change: --write-cap 6.0. In O109-told2 the layer and its tempo sat at 3.0 RMS in the course from minute 23, and the
lives it brought to 1,400-1,780 did not go on up the ball path. If the cap was the limit, room to move shows as more
lives above 1,600 and 2,000; if not, the next thing to open after a pay sense exists is the layer itself (a deep actor
fit on the recorded states with the far critic's advantages, lab/ideas.md).

Honest odds: more lives standing above 1,600 per course life than O109-told2, 0.3; any life standing above 2,000 on the
path, 0.2; a star about one percent.
