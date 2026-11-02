---
id: O3-run
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The one system - every part of one network learning together in the run from the agent's own lives, Terra reviewing them inside the run and paying their progress, half the bodies playing by search with the agent's own world model - gets better at the game from its own experience. After 4 live hours its frozen play from power-on reaches the frontier toward the nearest star (within 300 u of the Chain Chomp's post, or above y 1,600 in Bob-omb Battlefield) in more lives than its own frozen start and than the same system with Terra off, and keeps the castle.
falsifier: On the final checkpoint's frozen reads with search on every body (seeds 9001-9004, 192 lives) the bodies reaching the frontier do not exceed the frozen start's at one-sided Fisher p < 0.05, or do not exceed the Terra-off control's; or castle before a first death falls below 0.85 of the start's.
primary: frozen bodies reaching the frontier in 6 game-minutes from power-on, search on every body, final checkpoint, seeds 9001-9004 pooled (192 lives per arm); beside it the learning curve on s9001 every 30 minutes, the policy alone on the final checkpoint, L9's habit, deaths, pounds on the post and stars
effect: about 0.30 -> 0.43 of 192 in 6-minute reads (the start reached the frontier in 7 of 32 bodies in a 4-minute read with search, R350; L9 31 of 96 in 6-minute reads, R342); power about 0.84 at one-sided alpha 0.05
base_rate: 3.3
base_rate_source: R350
exposure_body_hours_per_arm: 300
max_hours: 6
codex_budget_pct: 15
arms:
  - name: learn
    what: the one system from one_o1_s, Terra on, search on bodies 0,1,4,5,..., 4 live hours, a checkpoint every 30 minutes
  - name: frozen
    baseline: one_o1_s
    what: the start, frozen, read with search on every body; L9's habit (baseline l9_habit) read beside it through its own driver
  - name: control
    what: the same system from one_o1_s with Terra off (no reviews, no relabel, no progress pairs, no buttons)
p_success: 0.25
stop: 4 live hours, then surgery and the frozen reads (reads beside training stalled the fleet in R264); earlier only for a crash, NaN, a constraint breach, or a broken walk (training course entries per life below half of the first 30 minutes for two consecutive 30-minute windows). The owner resets the Codex meter (11-02), so the meter does not stop the run
trace: lab/cards/O3-run.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  O=/home/yezus/agent/runs/core/o1/S_net.pt
  L9=/home/yezus/agent/runs/core/baselines/l9_habit.pt
  R=/home/yezus/agent/runs/core/senses/reader.pt
  S=/home/yezus/agent/runs/core/saves
  C="--envs 32 --minutes 240 --ckpt $O --restart-every 20 --keep-min 30 --death-cost 0.1 --plan half"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn $C --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 311 --saves $S/learn > $LAB_RUN/learn.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control $C --device cuda:2 --gpus 2 --learn-device cuda:0 --seed 312 --judge-every 0 --saves $S/control > $LAB_RUN/control.log 2>&1 &
  p2=$!
  wait $p1 $p2
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/control --device cuda:0 --out $LAB_RUN/surgery_control.json > $LAB_RUN/surgery_control.log 2>&1 &
  wait
  W="--envs 48 --minutes 6 --device cuda:2 --gpus 2 --stick 0.75 --reader $R"
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --driver one.py --extra "--plan all" --out $LAB_RUN/watch_s9001 --ref "start=$O" --arms learn=$LAB_RUN/learn,control=$LAB_RUN/control --last 9 --until $LAB_RUN/learn/net.pt --seed 9001 > $LAB_RUN/watch_s9001.log 2>&1
  for s in 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --driver one.py --extra "--plan all" --out $LAB_RUN/watch_s$s --ref "start=$O" --arms learn=$LAB_RUN/learn,control=$LAB_RUN/control --last 1 --until $LAB_RUN/learn/net.pt --seed $s > $LAB_RUN/watch_s$s.log 2>&1; done
  for s in 9001 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --driver squirrel.py --ref "habit=$L9" --out $LAB_RUN/watch_s$s --seed $s > $LAB_RUN/watch_l9_s$s.log 2>&1; done
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --driver one.py --extra "--plan off" --out $LAB_RUN/watch_policy --arms learnpolicy=$LAB_RUN/learn --last 1 --until $LAB_RUN/learn/net.pt --seed 9001 > $LAB_RUN/watch_policy.log 2>&1
  for s in 9001 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/grow_read.py --watch $LAB_RUN/watch_s$s --out $LAB_RUN/watch_s$s/grow_read.json > /dev/null 2>&1; done
  ~/venvs/gpu/bin/python scripts/grow_read.py --watch $LAB_RUN/watch_policy --out $LAB_RUN/watch_policy/grow_read.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/learn --windows 30 --out $LAB_RUN/train_learn.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/control --windows 30 --out $LAB_RUN/train_control.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/grow_verdict.py $LAB_RUN --learn learn --against start,control --base start > $LAB_RUN/verdict.json 2>&1
---

Session 1 of 11-02, the owner's unified system (lab/proposals/2026-11-02-one.md). Traced by O2-trace (R354; re-traced as R356 on the reviewed code 20ef4011, lab/cards/O3-run.trace.md);
base rate from O2-read (R350). The planner uses the 0.05 floor and Terra's buttons as half-candidate proposals (R352-R354).
