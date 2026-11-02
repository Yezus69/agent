---
id: G2-run
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The complete grow system - the frozen habit with its own inputs, a correction that learns only from its own judged lives (centred advantage weights, value heads cross-fitted by body, KL 0.5 to the habit), the thinker's reviews, zooms and named events as pay, exploration of the thinker's buttons where its own value is high, a reserve of important lives, saves kept, death cost 0.1 - makes the agent's frozen play from power-on reach the frontier toward its thinker's nearest stars (the Chain Chomp's post, or the mountain above y 1,600) in more lives than the habit alone and than the same system with the thinker off, without losing the walk, as its own play grows over 4 live hours.
falsifier: On the final checkpoint's frozen reads (seeds 9001-9004, 192 lives) the bodies that reach the frontier (within 300 u of the post or above y 1,600 in the course) in their 6 minutes do not exceed the habit alone's at one-sided Fisher p < 0.05, or do not exceed the control's; or the castle before a first death falls below 0.85 of the habit's.
primary: frozen bodies reaching the frontier (within 300 u of the Chain Chomp's post or above y 1,600 in Bob-omb Battlefield) in 6 game-minutes from power-on, final checkpoint, seeds 9001-9004 pooled (192 lives per arm); beside it within 150 u, stake-top episodes, pounds on the post, stars, and in training pounds on the post per course body-hour and lives with 2 or more
effect: the habit's 31 of 96 (0.32, R342) -> at least 0.45 of 192
base_rate: 3.2
base_rate_source: R342
exposure_body_hours_per_arm: 300
max_hours: 6
codex_budget_pct: 12
arms:
  - name: learn
    what: G0-trace7's learn arm continued for 4 live hours from its own final correction, reserve, thinker notebook and saves (never re-initialised since A8-run's hands), death cost 0.1, a checkpoint every 30 minutes
  - name: frozen
    baseline: l9_habit
    what: the habit alone through the same driver with its progress inputs (--ckpt zero)
  - name: control
    what: G0-trace7's thinker-off control continued for 4 live hours from its own final correction and saves, death cost 0.1
p_success: 0.3
stop: 4 live hours, then the surgery and the frozen reads after training (reads beside training stalled the fleet in R264); earlier only for a crash, NaN, the Codex meter at 98 percent, a constraint breach, or a broken walk (training course share below 0.6 of its first 30 minutes for two consecutive 30-minute windows)
trace: lab/cards/G2-run.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  T7=/home/yezus/agent/runs/lab/G0-trace7/20261102-100056
  S=/home/yezus/agent/runs/lab/saves/grow
  C="--envs 32 --minutes 240 --habit $R9/ckpt_u234059.pt --restart-every 20 --keep-min 30 --death-cost 0.1"
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/learn $C --init $T7/learn/resid.pt --reserve-from $T7/learn/reserve.npz --judge-rubric-dir $T7/learn/rubrics --bar-from $T7/learn/judge.jsonl --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 111 --judge-every 120 --judge-review 24 --judge-zoom 6 --judge-cap 98 --explore 1.5 --reserve-ratio 6 --saves $S/learn > $LAB_RUN/learn.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/control $C --init $T7/control/resid.pt --device cuda:0 --gpus 2 --learn-device cuda:0 --seed 112 --judge-every 0 --saves $S/control > $LAB_RUN/control.log 2>&1 &
  p2=$!
  wait $p1 $p2
  ~/venvs/gpu/bin/python scripts/grow_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/grow_surgery.py $LAB_RUN/control --device cuda:1 --out $LAB_RUN/surgery_control.json > $LAB_RUN/surgery_control.log 2>&1
  W="--driver grow.py --envs 48 --minutes 6 --device cuda:2 --gpus 2 --stick 0.75"
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --extra "--habit $R9/ckpt_u234059.pt" --out $LAB_RUN/watch_s9001 --ref "habit=zero" --arms learn=$LAB_RUN/learn,control=$LAB_RUN/control --last 5 --until $LAB_RUN/learn/resid.pt --seed 9001 > $LAB_RUN/watch_s9001.log 2>&1
  for s in 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --extra "--habit $R9/ckpt_u234059.pt" --out $LAB_RUN/watch_s$s --ref "habit=zero" --arms learn=$LAB_RUN/learn,control=$LAB_RUN/control --last 1 --until $LAB_RUN/learn/resid.pt --seed $s > $LAB_RUN/watch_s$s.log 2>&1; done
  for s in 9001 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/grow_read.py --watch $LAB_RUN/watch_s$s --out $LAB_RUN/watch_s$s/grow_read.json > /dev/null 2>&1; done
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/learn --windows 30 --out $LAB_RUN/train_learn.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/control --windows 30 --out $LAB_RUN/train_control.json > /dev/null 2>&1
---

Session 1 of 11-02. The long run allowed by D050 once the complete system is built and its known bugs fixed (R336-R343, the
code review fixed in 51d88d46 and 6bb30e27, the reserve budget set to 6 per kept row and the thinker's warm-up bar fixed after
G0-trace7 - the bar now starts from G0-trace7's last 64 reviewed lives). Power: 192 lives per arm detect 0.32 -> 0.45 at
one-sided alpha 0.05 with power about 0.85 (normal approximation to Fisher). Base rate 3.2 = 31 frontier bodies per 9.6 frozen
body-hours (R342, the habit with its progress inputs on seeds 9001-9002). The verdict: scripts/grow_verdict.py (primary key
bodies_frontier, set before launch).
