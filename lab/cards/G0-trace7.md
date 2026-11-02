---
id: G0-trace7
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With R342's reserve fix, the long run's exact command - both arms continued from G0-trace6's own final corrections, the learn arm also from its saved reserve, its thinker notebook and its saves, the death cost lowered to 0.1 - runs end to end for 12 live minutes, the learner draws a quarter of its batches from the reserve within the reserve's own replay budget, the reserve rows move the correction on their own rows without shifting the ordinary rows (random-row KL and dlogp of learn stay small), and the thinker-off control stays at the habit.
falsifier: Any of these - reserve rows in the learner's batches still 0 by minute 5; reserve draws above 16 per kept row; learn's random-row |dlogp| above 0.05 or KL above 0.05 at the surgery; the control's KL from the habit above 0.15; a learner below 3 updates/s; a resume that re-runs the value warm-up; a crash.
primary: none - an instrument; the long run's command runs once
base_rate_source: R342
base_rate: 0
effect: none - an instrument
exposure_body_hours_per_arm: 18
max_hours: 1
codex_budget_pct: 1
p_success: 0.75
stop: 12 live minutes, then the surgery and the training reads; earlier only for a crash or a constraint breach
arms:
  - name: learn
    what: G0-trace6's learn arm continued from its resid.pt, reserve.npz, rubrics and saves, death cost 0.1
  - name: control
    what: G0-trace6's thinker-off control continued from its resid.pt and saves, death cost 0.1
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  T6=/home/yezus/agent/runs/lab/G0-trace6/20261102-092252
  S=/home/yezus/agent/runs/lab/saves/grow
  C="--envs 32 --minutes 12 --habit $R9/ckpt_u234059.pt --restart-every 20 --keep-min 30 --death-cost 0.1"
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/learn $C --init $T6/learn/resid.pt --reserve-from $T6/learn/reserve.npz --judge-rubric-dir $T6/learn/rubrics --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 101 --judge-every 120 --judge-review 24 --judge-zoom 6 --judge-cap 98 --explore 1.5 --saves $S/learn > $LAB_RUN/learn.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/control $C --init $T6/control/resid.pt --device cuda:0 --gpus 2 --learn-device cuda:0 --seed 102 --judge-every 0 --saves $S/control > $LAB_RUN/control.log 2>&1 &
  p2=$!
  wait $p1 $p2
  ~/venvs/gpu/bin/python scripts/grow_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/grow_surgery.py $LAB_RUN/control --device cuda:1 --out $LAB_RUN/surgery_control.json > $LAB_RUN/surgery_control.log 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/learn --windows 4 --out $LAB_RUN/train_learn.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/control --windows 4 --out $LAB_RUN/train_control.json > /dev/null 2>&1
---

Session 1 of 11-02. The last instrument before the long run (D050: no long run until the complete system is built and bug-free).
