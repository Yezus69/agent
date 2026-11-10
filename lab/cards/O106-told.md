---
id: O106-told
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
diagnostic: oracle
hypothesis: Learner or sense (the ladder's B0, asked of the climb). Told the true climb - a life's own record of height on the mountain, from telemetry, a quarantined diagnostic - and credited per held decision through a critic that sees 200 s ahead and is not linear in the trunk state, the pooled held-decision learner puts more lives on the mountain route than the same weights frozen under the same holds, inside 100 minutes
falsifier: over live minutes 40-100 the pooled bodies have no more lives above 1,600 and above 2,000 after landing per course body-h than the two frozen twins and O103-dump's five frozen arms of the same play, and no higher mean life record on the mountain - then the learner, not the sense, blocks the climb; or an instrument failure (a crash, ms per tick above 150, pool under 7 on the lead after minute 3, followers off the lead's policy mark, no record pay after 20 lives, the critic never re-read or its held-out explained variance at or below zero at minute 15, a lead whose averaged agreement stays under 0.02 to minute 30)
primary: lives peaking above 1,600 / 2,000 / 3,000 after landing per course body-h and closest summit approach, pooled bodies vs frozen twins (scripts/climb_read.py); the pooled bodies' mean life record on the mountain by 10-minute window (a training-time rate, a diagnostic); the critic's held-out explained variance and the learner's agreement by minute; walking, still and press shares (scripts/move_read.py)
base_rate: R530 - the frozen start weights under held pads put 26 of 879 course lives above 1,600 and 8 above 2,000 in 192.7 course body-h, none above 3,000; R529 - the pooled learner on its place-record pay 4 of 904 against the twin's 4 of 107
base_rate_source: R530
max_hours: 2
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only (first window at 15 live minutes - pool 7, equal policy marks, record pay above zero, the critic re-read with positive held-out explained variance, agreement rising, ms per tick); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  F=FARPT
  for f in $S/net.pt $S/writer.pt $F; do test -f $f || { echo "missing $f"; exit 1; }; done
  mkdir -p $LAB_RUN/pool
  cp $F $LAB_RUN/pool/critic.pt
  C="--frozen 1 --envs 32 --minutes 100 --archive 1 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.8 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-quantile 0.1 --pay-window 200 --pay-own 1 --oracle-up 1 --coin-pay 0"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000 --far $LAB_RUN/pool/critic.pt"
  P=~/venvs/gpu/bin/python
  k=0
  R=""
  for a in lead p1 p2 p3 p4 p5 p6; do
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9701 + k)) $C $M $D $W --pool $LAB_RUN/pool --pool-id $k --pool-lead $((k == 0)) > $LAB_RUN/$a.log 2>&1 &
    R="$R $LAB_RUN/$a"
    k=$((k + 1))
    sleep 20
  done
  $P scripts/far_train.py --runs $R --init $LAB_RUN/pool/critic.pt --out $LAB_RUN/pool/critic.pt --minutes 97 --rate 5 --device cuda:2 > $LAB_RUN/far_train.log 2>&1 &
  for a in hold1 hold2; do
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9701 + k)) $C $M $D --write-step 0 > $LAB_RUN/$a.log 2>&1 &
    R="$R $LAB_RUN/$a"
    k=$((k + 1))
    sleep 20
  done
  wait
  $P scripts/climb_read.py $R > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $R > $LAB_RUN/move.json 2>&1
---
11-10, owner override D063 ("Build the critic that sees minutes ahead as the next step."). No LLM, judge or teacher, no
planner. 0 Codex.

Oracle, quarantined (H1, D004). The pay of the seven pooled processes is true height on the mountain from telemetry
(--oracle-up: thousands of units, after landing, within 5,000 of the summit), paid as each rise of the life's own record
(--pay-own 1); coins pay nothing here, a star still pays 50. Its weights, critic and recorded states are never a parent,
input, baseline or pay of anything else, and nothing here counts as the agent's learning or passes a rung. It answers one
question: when the outcome is told truly, do the critic and the learner turn it into a climb.

Why this question first. Three pooled runs learned what pays within seconds and reach never rose (R526, R527, R529). R530
found that the pay they had does not see the climb at all - the lives above 1,600 were paid at or below a median life - so
those runs cannot say whether the learner could have climbed. If it cannot climb when told the truth, no sense will help and
the next build is the learner itself (the frozen trunk, the linear layer on it). If it can, the next build is a pixel sense
that sees what this pay sees, and this run is the bar it is read against.

What is new in the mechanism (scripts/one.py, couch/agent/far.py, scripts/far_train.py):
- The critic (Far): three layers of 1,024 on the standardized trunk state and the life's record so far, two-hot values at
  10-, 33- and 200-s horizons; pretrained on O103-dump's frozen play (O104-far) and fit on through the run by lambda-returns
  on every pooled body's recorded states (one trainer process, a target copy, every eighth body held out as its check).
- Credit: each held decision's trace is paid the critic's one-step error at the 200-s head, r + g V(next) - V(now), in place
  of the linear critic's; steps are still written only as far as groups of bodies agree.
- Pay: each rise of the life's own record on the pay sense, from the life's first lit tick, not against its peers - so a
  life's return is how high it got.
Everything else is O101-far's command: the same start weights, holds, trace, trust region, windows and pool rule.

Frozen twins: two processes, the same holds and pay bookkeeping, no steps. O103-dump's five b09 arms are the same play.

Honest odds: more lives above 1,600 per course hour than the twins inside 100 minutes 0.35 - the learner follows what pays
within seconds, and here every step up pays at once; getting to the mountain's foot is the part that needs the critic, and
the linear layer on a frozen trunk may not hold a path-following habit.
