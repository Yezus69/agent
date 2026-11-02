---
id: G0-trace6
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The complete grow system runs end to end on its exact long-run command, every part doing what it was built for. The habit gets its two progress inputs from its own progress sense as in its training (the Aim driver and G0-trace5 fed zeros), each body's game folder and save are kept in a persistent directory, a body whose lives counter stays unreadable for 600 ticks is restarted, and important judged lives (events, stars, top-fifth pay) are copied to a reserve that feeds a quarter of each batch and never the value heads - while R340's learning loop holds (the thinker-off control stays at the habit, learn's correction moves on paid rows). Frozen from power-on, the habit with its progress inputs plays at least as well as without them (R337 on seed 9001 - castle 29, within 300 u of the post 16, within 150 u 9 of 48). Also fixed after a three-reviewer code review - false game overs (a body at 0 lives jumping into the painting; all 23 in G1-run) are ignored instead of restarting the game and booking a death, death events from before the current life are ignored, a life that wins a star is reviewed with the notebook of the stars it held and is never dropped while that notebook is being written, lives shorter than 20 s train at once with their deaths, reserve rows never shift the centring or the scale of ordinary rows and have their own replay budget, kept windows never reach below the ring, and a frozen read refuses a checkpoint that is not a correction.
falsifier: Any of these - a game restart caused by a sensed game over (they are now ignored and logged); the habit's logged progress inputs (sc67) still exactly 0 after minute 3; reserve draws above 16 per kept row; no save file in the persistent directory; a stuck restart in a body whose counter was readable, or more than 2 stuck restarts per body-hour; no kept life by minute 15 or no reserve rows in the learner's batches by minute 18; the control's KL from the habit above 0.15 on its last two learner rows or its random-row dlogp above 0.15; learn's |dlogp| before paid records below 0.01; a frozen read that fails; the habit with progress inputs below R337's castle 29 by more than 8 on seed 9001; a learner below 3 updates/s; a crash.
primary: none - an instrument; the complete system's command runs once
base_rate_source: R340
base_rate: 0
effect: none - an instrument
exposure_body_hours_per_arm: 30
max_hours: 2
codex_budget_pct: 2
p_success: 0.5
stop: 20 live minutes, then the surgery, frozen reads (the habit with its inputs on seeds 9001 and 9002, both final corrections on 9001) and the training reads; earlier only for a crash or a constraint breach
arms:
  - name: learn
    what: the complete system with the thinker - L9's 120-minute checkpoint as the habit with its scalar and progress inputs, the correction from A8-run's hands, centred advantage weights, cross-fitted values, KL 0.5, Terra 24 reviews a round with zooms, events and named buttons, exploration 1.5, the reserve, saves kept in runs/lab/saves/grow/learn
  - name: control
    what: the identical system with the thinker off (no reviews, zooms, events, exploration or reserve), saves kept in runs/lab/saves/grow/control
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  A8=/home/yezus/agent/runs/lab/A8-run/20261101-201802/aim
  S=/home/yezus/agent/runs/lab/saves/grow
  C="--envs 32 --minutes 20 --habit $R9/ckpt_u234059.pt --init $A8/hands.pt --restart-every 20 --keep-min 30"
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/learn $C --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 91 --judge-every 120 --judge-review 24 --judge-zoom 6 --judge-cap 98 --explore 1.5 --saves $S/learn > $LAB_RUN/learn.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/control $C --device cuda:0 --gpus 2 --learn-device cuda:0 --seed 92 --judge-every 0 --saves $S/control > $LAB_RUN/control.log 2>&1 &
  p2=$!
  wait $p1 $p2
  ~/venvs/gpu/bin/python scripts/grow_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/grow_surgery.py $LAB_RUN/control --device cuda:1 --out $LAB_RUN/surgery_control.json > $LAB_RUN/surgery_control.log 2>&1
  W="--driver grow.py --envs 48 --minutes 6 --device cuda:2 --gpus 2 --stick 0.75"
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --extra "--habit $R9/ckpt_u234059.pt" --out $LAB_RUN/watch_s9001 --ref "habit=$LAB_RUN/learn/ckpt_u0.pt" --arms learn=$LAB_RUN/learn,control=$LAB_RUN/control --last 1 --until $LAB_RUN/learn/resid.pt --seed 9001 > $LAB_RUN/watch_s9001.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --extra "--habit $R9/ckpt_u234059.pt" --out $LAB_RUN/watch_s9002 --ref "habit=$LAB_RUN/learn/ckpt_u0.pt" --seed 9002 > $LAB_RUN/watch_s9002.log 2>&1
  for s in 9001 9002; do ~/venvs/gpu/bin/python scripts/grow_read.py --watch $LAB_RUN/watch_s$s --out $LAB_RUN/watch_s$s/grow_read.json > /dev/null 2>&1; done
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/learn --windows 5 --out $LAB_RUN/train_learn.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/control --windows 5 --out $LAB_RUN/train_control.json > /dev/null 2>&1
---

Session 1 of 11-02. Built after the owner's instruction (D050) - no long run until the complete system is built and every known bug
fixed. The parts and why: lab/proposals/2026-11-02-session2-handoff.md and docs/STATE.md.
