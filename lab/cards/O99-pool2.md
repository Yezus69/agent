---
id: O99-pool2
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The pooled held-decision learner keeps learning when it continues from all of its own state - the lead's layer, each process's own statistics, place memory and peer lives - so over a second 100 minutes its agreement stays above zero, its layer keeps moving in the direction it took, and its bodies reach further up the mountain than in its first 100 minutes
falsifier: an instrument failure (a crash, ms per tick above 150, pool under 5, followers off the lead's policy mark, a state file that does not load); or no further learning - the lead's averaged agreement per decision falls to zero or below for the second half, or lives above 1,600 and 2,000 after landing per course body-h, the closest summit approach and course cells are no better than O97's pooled bodies (telemetry, evaluation only)
primary: lives peaking above 1,600 / 2,000 / 3,000 after landing per course body-h, closest summit approach, course cells and HUD stars against O97's pooled bodies and against O98-read's frozen start arms (scripts/climb_read.py); the lead's agreements, step sizes and layer by minute; what the layer wrote by place
base_rate: O97-pool's pooled bodies over its 100 minutes
base_rate_source: R524
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only (first window at 15 live minutes - pool 5, equal policy marks, lives selected, record pay); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  O=$(ls -d /home/yezus/agent/runs/lab/O97-pool/*/ | tail -1)
  for a in lead p1 p2 p3 p4; do for f in writer.pt novelty.pt lives.jsonl; do test -f $O$a/$f || { echo "missing $O$a/$f"; exit 1; }; done; done
  test -f ${O}lead/net.pt || { echo "missing the lead's net.pt"; exit 1; }
  C="--frozen 1 --envs 32 --minutes 100 --archive 1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt ${O}lead/net.pt --write 1000 --write-lam 0.8 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 30"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-smooth 0.99"
  W="--write-life 1 --write-long 1800 --write-elite 5 --write-window 36000 --write-step 1.5 --write-ridges 1,10,100,1000,10000"
  P=~/venvs/gpu/bin/python
  mkdir -p $LAB_RUN/pool
  k=0
  for a in lead p1 p2 p3 p4; do
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9461 + k)) $C $M $D $W --write-from $O$a/writer.pt --novelty-from $O$a/novelty.pt --pay-from $O$a/lives.jsonl --pool $LAB_RUN/pool --pool-id $k --pool-lead $((k == 0)) > $LAB_RUN/$a.log 2>&1 &
    k=$((k + 1))
    sleep 20
  done
  wait
  $P scripts/climb_read.py $LAB_RUN/lead $LAB_RUN/p1 $LAB_RUN/p2 $LAB_RUN/p3 $LAB_RUN/p4 > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $LAB_RUN/lead $LAB_RUN/p1 $LAB_RUN/p2 $LAB_RUN/p3 $LAB_RUN/p4 > $LAB_RUN/move.json 2>&1
---
11-09 evening, owner override D062. The second 100 minutes of the pooled learner, continued from all of its own state: the
lead's net.pt for every process, and each process's own writer.pt (critic, key statistics, its groups' credit window and
the lead's averaged agreements), place memory and peer lives. Each process keeps its own statistics because five copies of
one process's window would agree with each other by construction. New seeds. Runs beside O98-read, which plays the same
learned layer frozen against the start weights.
