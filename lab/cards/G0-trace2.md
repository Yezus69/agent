---
id: G0-trace2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With the learner drawing only from judged, fresh, lit rows (R336's defect fixed), G1-run's exact two-arm command runs end to end - the learn arm with Terra and the control with the thinker off, each on its own fleet - and in 15 live minutes the correction leaves its value warm-up and moves away from zero in both arms while the walk holds, and the frozen reads of the habit alone and of both final corrections run after training.
falsifier: Any of these - a learner below 10 updates/s once 200,000 judged rows exist; pi still off at minute 12; the correction's mean absolute logit change 0 at the end, or its KL from the habit above 1.0 on the learner's batches; either arm below 500 env steps/s; no relabel write or answered zoom; a frozen read that fails; a crash.
primary: none - an instrument; G1-run's command and its reads run once
base_rate_source: R336
base_rate: 0
effect: none - an instrument
exposure_body_hours_per_arm: 25
max_hours: 1
codex_budget_pct: 1
p_success: 0.7
stop: 15 live minutes, then the surgery and three frozen reads on seed 9001; earlier only for a crash or a constraint breach
arms:
  - name: learn
    what: G1-run's learn arm for 15 live minutes
  - name: control
    what: G1-run's control arm (thinker off) for 15 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  A8=/home/yezus/agent/runs/lab/A8-run/20261101-201802/aim
  C="--envs 32 --minutes 15 --habit $R9/ckpt_u234059.pt --init $A8/hands.pt --restart-every 20 --keep-min 30"
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/learn $C --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 81 --judge-every 120 --judge-review 16 --judge-zoom 6 --judge-cap 98 > $LAB_RUN/learn.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/control $C --device cuda:0 --gpus 2 --learn-device cuda:0 --seed 82 --judge-every 0 > $LAB_RUN/control.log 2>&1 &
  p2=$!
  wait $p1 $p2
  ~/venvs/gpu/bin/python scripts/grow_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/grow_surgery.py $LAB_RUN/control --device cuda:1 --out $LAB_RUN/surgery_control.json > $LAB_RUN/surgery_control.log 2>&1
  W="--driver grow.py --envs 48 --minutes 6 --device cuda:2 --gpus 2 --stick 0.75"
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --extra "--habit $R9/ckpt_u234059.pt" --out $LAB_RUN/watch_s9001 --ref "habit=$LAB_RUN/learn/ckpt_u0.pt" --arms learn=$LAB_RUN/learn,control=$LAB_RUN/control --last 1 --until $LAB_RUN/learn/resid.pt --seed 9001 > $LAB_RUN/watch_s9001.log 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --watch $LAB_RUN/watch_s9001 --out $LAB_RUN/watch_s9001/grow_read.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/learn --out $LAB_RUN/train_learn.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/control --out $LAB_RUN/train_control.json > /dev/null 2>&1
---

Session 1 of 11-02. The trace for G1-run (lab/cards/G1-run.md).
