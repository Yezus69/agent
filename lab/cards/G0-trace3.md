---
id: G0-trace3
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: G0-trace2's corrections drifted from the habit (KL 0.5-0.7 nats per decision within minutes, in the control too, where the advantages carried no signal - spread 0.01-0.02) because advantage-weighted regression copies the played policy's own samples, so any drift is copied again. With each sample weighted by the habit's probability of its pad over the played policy's (stored per row), the regression's target is the habit tilted by the advantage, so without a signal the correction stays at the habit and with one it moves. Also the segment filter no longer drops a decision for what its pad did to the next frame (it dropped camera presses), and the learn arm explores - each review names the buttons Mario's next step needs, and where the correction's own value is in its top 10 percent those buttons get a 1.5 logit boost inside the stored played probability. G1-run's exact two-arm command then runs 12 live minutes with the control's KL from the habit below 0.15 while the learners run above 10 updates/s and the boost fires.
falsifier: Any of these - the control's KL from the habit above 0.15 on its last two learner rows; a learner below 10 updates/s once 200,000 judged rows exist; pi still off at minute 10; the learn arm's correction exactly 0 at the end; the exploration share 0 once Terra has named buttons; either arm below 500 env steps/s; a crash.
primary: none - an instrument; G1-run's command with the importance weights runs once
base_rate_source: R336
base_rate: 0
effect: none - an instrument
exposure_body_hours_per_arm: 20
max_hours: 1
codex_budget_pct: 1
p_success: 0.7
stop: 12 live minutes, then the surgery and the training reads; earlier only for a crash or a constraint breach
arms:
  - name: learn
    what: G1-run's learn arm for 12 live minutes
  - name: control
    what: G1-run's control arm (thinker off) for 12 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  A8=/home/yezus/agent/runs/lab/A8-run/20261101-201802/aim
  C="--envs 32 --minutes 12 --habit $R9/ckpt_u234059.pt --init $A8/hands.pt --restart-every 20 --keep-min 30"
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/learn $C --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 81 --judge-every 120 --judge-review 24 --judge-zoom 6 --judge-cap 98 --explore 1.5 > $LAB_RUN/learn.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/control $C --device cuda:0 --gpus 2 --learn-device cuda:0 --seed 82 --judge-every 0 > $LAB_RUN/control.log 2>&1 &
  p2=$!
  wait $p1 $p2
  ~/venvs/gpu/bin/python scripts/grow_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/grow_surgery.py $LAB_RUN/control --device cuda:1 --out $LAB_RUN/surgery_control.json > $LAB_RUN/surgery_control.log 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/learn --out $LAB_RUN/train_learn.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/control --out $LAB_RUN/train_control.json > /dev/null 2>&1
---

Session 1 of 11-02. The trace for G1-run (lab/cards/G1-run.md) after the fix found in G0-trace2.
