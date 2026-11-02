---
id: G1-run
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Paid by its thinker's reviews and named events of its own judged lives, the correction on the habit's choices makes the agent's frozen play from power-on reach the Chain Chomp's post in more lives than the habit alone and than the same learner with the thinker off, without losing the walk, because the policy that plays now learns from the frontier pay while its habit holds everything the pay does not reach.
falsifier: On the final checkpoint's frozen reads (seeds 9001-9004, 192 lives) the bodies that come within 150 u of the post in their 6 minutes do not exceed the habit alone's at one-sided Fisher p < 0.05, or do not exceed the control's; or the castle before a first death falls below 0.85 of the habit's.
primary: frozen bodies within 150 u of the Chain Chomp's post in 6 game-minutes from power-on, final checkpoint, seeds 9001-9004 pooled (192 lives per arm); beside it within 300 u (the habit 16/48 through this driver, R337), stake-top episodes and pounds on the post
effect: the habit's 9 of 48 (0.19, R337) -> at least 0.30 of 192
base_rate: 1.87
base_rate_source: R337
exposure_body_hours_per_arm: 300
max_hours: 6
codex_budget_pct: 12
arms:
  - name: learn
    what: G0-trace5's system (L9's 120-minute checkpoint as the habit with its scalar senses, the correction on frozen DINOv3 frames trained with centred advantage weights on exact returns, advantages from value heads cross-fitted by body parity, the analytic KL 0.5 to the habit, advantage floor 0.5 pay units, replay 8 per judged row, Terra reviews 24 lives a round and names the buttons its next step needs (where the correction's own value is in its top 10 percent those buttons get a 1.5 logit boost in training only, inside the stored played probability), zooms of the 6 highest above-bar lives with events paid 1.0, death 0.5, coin 0.1, star 50, 20-minute restarts), 32 bodies, started from G0-trace's starting correction (A8-run's hands trunk and value head, correction head at zero), 4 live hours, a checkpoint every 30 minutes
  - name: frozen
    baseline: l9_habit
    what: the habit alone through the same driver (the learn arm's ckpt_u0, a zero correction)
  - name: control
    what: the identical learner with the thinker off - no reviews, relabels, zooms or events; every life trains as soon as it ends on coins, stars and deaths - 32 bodies, its own fleet, the same start and the same 4 live hours
p_success: 0.3
stop: 4 live hours, then the surgery and the frozen reads after training (reads beside training stalled the fleet in R264); earlier only for a crash, NaN, the Codex meter at 98 percent, a constraint breach, or a broken walk (training course entries per life below 0.6 of the arm's first 30 minutes for two consecutive 30-minute windows)
trace: lab/cards/G1-run.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  A8=/home/yezus/agent/runs/lab/A8-run/20261101-201802/aim
  C="--envs 32 --minutes 240 --habit $R9/ckpt_u234059.pt --init $A8/hands.pt --restart-every 20 --keep-min 30"
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/learn $C --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 81 --judge-every 120 --judge-review 24 --judge-zoom 6 --judge-cap 98 --explore 1.5 > $LAB_RUN/learn.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/control $C --device cuda:0 --gpus 2 --learn-device cuda:0 --seed 82 --judge-every 0 > $LAB_RUN/control.log 2>&1 &
  p2=$!
  wait $p1 $p2
  ~/venvs/gpu/bin/python scripts/grow_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/grow_surgery.py $LAB_RUN/control --device cuda:1 --out $LAB_RUN/surgery_control.json > /dev/null 2>&1
  W="--driver grow.py --envs 48 --minutes 6 --device cuda:2 --gpus 2 --stick 0.75"
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --extra "--habit $R9/ckpt_u234059.pt" --out $LAB_RUN/watch_s9001 --ref "habit=$LAB_RUN/learn/ckpt_u0.pt" --arms learn=$LAB_RUN/learn,control=$LAB_RUN/control --last 9 --until $LAB_RUN/learn/resid.pt --seed 9001 > $LAB_RUN/watch_s9001.log 2>&1
  for s in 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --extra "--habit $R9/ckpt_u234059.pt" --out $LAB_RUN/watch_s$s --ref "habit=$LAB_RUN/learn/ckpt_u0.pt" --arms learn=$LAB_RUN/learn,control=$LAB_RUN/control --last 1 --until $LAB_RUN/learn/resid.pt --seed $s > $LAB_RUN/watch_s$s.log 2>&1; done
  for s in 9001 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/grow_read.py --watch $LAB_RUN/watch_s$s --out $LAB_RUN/watch_s$s/grow_read.json > /dev/null 2>&1; done
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/learn --out $LAB_RUN/train_learn.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/control --out $LAB_RUN/train_control.json > /dev/null 2>&1
---

Session 1 of 11-02. Design: lab/proposals/2026-11-02-grow.md. Power: 192 lives per arm detect 0.19 -> 0.30 at one-sided alpha 0.05 with power about 0.8 (normal approximation to Fisher). Base rate 1.87 = 9 bodies within 150 u per 4.8 frozen body-hours (R337, the habit through grow.py on seed 9001). The primary moved from 300 u to 150 u before launch, because through this driver
the habit already comes within 300 u in 16 of 48 lives (R337), not R332's 7.
