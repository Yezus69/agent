---
id: O115-nocam
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
diagnostic: camera buttons switched off (per-game knowledge, H6) - a measurement of the pay, never the mechanism
hypothesis: The camera is the only thing between the pixel new-ground pay and the path - with the four camera buttons never pressed and never credited, the same pay in the same place sense as O112-plain makes the pooled learner travel the mountain path more than the same weights frozen with the same buttons off
falsifier: over game minutes 40-100 no larger share of course ticks on the path above 1,400 held for 5 s and no more lives holding a height above 1,600 on the path per course life than the camera-off twin - then the pixel pay is farmed by something else or leads nowhere, and what it farms says what the sense must learn next; or an instrument failure (a crash, ms per tick above 150, pool under 5 on the lead after minute 3, followers off the lead's policy mark, no pay, a camera button pressed, no critic published by minute 12, a critic not re-read after minute 60, a lead whose averaged agreement stays under 0.02 to minute 30)
primary: lives holding a height for 5 s on the path above 1,400 / 1,600 / 2,000 / 2,600 / 3,000 per course life, share of course ticks on the path above 1,400, warps taken (scripts/climb_read.py path_held_5s) against the camera-off twin; what the weights moved toward by place at 30, 60, 100 (stick-still, A, B, Z, jumps, time in the air; scripts/move_read.py); a looked-at sheet of the best-paid lives
base_rate: R549 - the same pay with the camera, C-up 0.17 to 0.60 of course decisions, 1.2 percent of course ticks on the mountain against the twin's 4.4
base_rate_source: R549
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only (first window at 15 live minutes); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  SP=/home/yezus/agent/runs/lab/O105-spot/20261110-080154/fit/spot.pt
  NV=/home/yezus/agent/runs/lab/O105-spot/20261110-080154/memory/novelty_place_b09a.pt
  for f in $S/net.pt $S/writer.pt $SP $NV; do test -f $f || { echo "missing $f"; exit 1; }; done
  mkdir -p $LAB_RUN/pool
  C="--frozen 1 --envs 24 --minutes 100 --archive 1 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.5 --write-cap 3.0 --plan off --pad-off 3,4,5,6"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space place --spot $SP --novelty-from $NV --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-new 0.005 --coin-pay 0"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000 --far $LAB_RUN/pool/critic.pt"
  P=~/venvs/gpu/bin/python
  k=0
  R=""
  for a in lead p1 p2 p3 p4; do
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9861 + k)) $C $M $D $W --pool $LAB_RUN/pool --pool-id $k --pool-lead $((k == 0)) > $LAB_RUN/$a.log 2>&1 &
    R="$R $LAB_RUN/$a"
    k=$((k + 1))
    sleep 20
  done
  $P scripts/far_train.py --runs $R --out $LAB_RUN/pool/critic.pt --minutes 97 --rate 2 --device cuda:0 > $LAB_RUN/far_train.log 2>&1 &
  $P scripts/one.py --run $LAB_RUN/hold --device cuda:2 --gpus 2 --seed 9869 $C $M $D --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  wait
  $P scripts/climb_read.py $R $LAB_RUN/hold > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $R $LAB_RUN/hold > $LAB_RUN/move.json 2>&1
---
11-10, owner override D063. No LLM, judge or teacher, no planner, no telemetry in the loop. 0 Codex. Runs beside
O114-cells (the quarantined true-place pool, of which nothing is read or loaded here).

A diagnostic, and marked as one: switching off the camera buttons is knowledge of this game's pad (H6), so nothing here
is the agent's mechanism, counts as its learning or passes a rung. It is a control on the pay. Both pixel new-ground
runs learned the camera first (R543, R549), which hides what the pay would teach otherwise. If the path fills when the
camera is gone, the one thing to build is a sense or a credit rule that learns by itself which buttons move the view
and not the body; if it does not, that build would have been wasted and the pay is what is wrong.

The frozen twin has the same buttons off, since the start weights without a camera are another player.

Honest odds: more path time above 1,400 than the twin, 0.3; farmed by another view change (jumping, crouching, turning
on the spot), 0.5.
