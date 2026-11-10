---
id: O114-cells
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
diagnostic: oracle
hypothesis: With a perfect place sense - the true position of the ground last stood on, which no camera can move - the new-ground pay (ground new to this life times its rarity over all lives) makes the pooled learner travel the mountain path more than frozen play does, so a place pay is worth building a pixel sense for
falsifier: over game minutes 40-100 no larger share of course ticks on the path above 1,400 held for 5 s, and no more lives holding a height above 1,600 on the path per course life, than frozen play under the same holds (O112-plain's twin 1 of 65 over those minutes; O103-dump's five b09 arms) - then even a perfect place sense with this pay does not send this learner up the path within 100 minutes, and the pay or the learner is the limit, not the sense; or an instrument failure (a crash, ms per tick above 150, pool under 5 on the lead after minute 3, followers off the lead's policy mark, no pay, no critic published by minute 12, a critic not re-read after minute 60, a lead whose averaged agreement stays under 0.02 to minute 30)
primary: lives holding a height for 5 s on the path above 1,400 / 1,600 / 2,000 / 2,600 / 3,000 per course life, share of course ticks on the path above 1,400, warps taken and the highest path height held (scripts/climb_read.py path_held_5s) against frozen play; a map of where bodies stood and a looked-at sheet of the highest life; C-up, stick-still and jump shares against frozen play (scripts/move_read.py)
base_rate: R549 - frozen twin under the same holds, one life of 65 standing above 1,200 over game minutes 40-100 and 4.4 percent of course ticks on the mountain; R548 - a record of true ground height sends the learner up a dead-end face, not the path
base_rate_source: R549
max_hours: 2
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only (first window at 15 live minutes - pool 5, equal policy marks, pay above zero, a critic published and re-read, agreement rising, ms per tick); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  DM=/home/yezus/agent/runs/lab/O103-dump/20261110-043217/b09a
  for f in $S/net.pt $S/writer.pt; do test -f $f || { echo "missing $f"; exit 1; }; done
  mkdir -p $LAB_RUN/pool
  P=~/venvs/gpu/bin/python
  $P scripts/true_mem.py $DM $LAB_RUN/true_mem.pt 400 > $LAB_RUN/true_mem.log 2>&1 || { echo "no start memory"; exit 1; }
  C="--frozen 1 --envs 24 --minutes 100 --archive 1 --dump -1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.5 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --oracle-place 400 --novelty-from $LAB_RUN/true_mem.pt --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-new 0.001 --coin-pay 0"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000 --far $LAB_RUN/pool/critic.pt"
  k=0
  R=""
  for a in lead p1 p2 p3 p4; do
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9851 + k)) $C $M $D $W --pool $LAB_RUN/pool --pool-id $k --pool-lead $((k == 0)) > $LAB_RUN/$a.log 2>&1 &
    R="$R $LAB_RUN/$a"
    k=$((k + 1))
    sleep 20
  done
  $P scripts/far_train.py --runs $R --out $LAB_RUN/pool/critic.pt --minutes 97 --rate 2 --device cuda:1 > $LAB_RUN/far_train.log 2>&1 &
  wait
  $P scripts/climb_read.py $R > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $R > $LAB_RUN/move.json 2>&1
---
11-10, owner override D063. No LLM, judge or teacher, no planner. 0 Codex. Runs beside O115-nocam.

Oracle, quarantined (H1, D004): the place sense of the rarity memory and of the pay is the true position from telemetry
(couch/agent/far.py true_place, width 400 units; the ground last stood on, so a jump is not a new place). Nothing here is
a parent, input, baseline or pay of anything else, counts as the agent's learning or passes a rung.

Why: R548 showed that the true-height runs I read as climbing (R538, R544) ran up a dead-end face - a record of height is
the wrong pay even when it is true. And both pixel new-ground runs were farmed through the camera (R543, R549). What is
not known is whether the new-ground pay, the one pay here that could follow a winding path, sends this learner up the
path at all when the sense under it is perfect. This run is that ceiling. The start memory is the frozen recording's own
positions (scripts/true_mem.py on O103-dump b09a), so common ground is common from the first tick, as in the pixel arms.

Read with the path measure added today (height held for 5 s at x under 7,000, where the path is and the east face is
not), never the any-tick peak or the 5,000-unit radius that misled R538 and R544.

Honest odds: more path time above 1,400 than frozen play, 0.35; a life past the frozen best of 2,741, 0.1; a star under
one percent.
