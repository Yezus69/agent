---
id: A5-senses
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: L9's 120-minute checkpoint walks worse through the Aim driver (course before a first death 27/48, 38 deaths, A4-run2's practice-off read) than through its own driver (38/48, 27 deaths, R314's read) because the Aim driver never gave it the scalar senses it was trained with (health read from the screen, lives, coin and star counters, time since restart and in the life); fed them, its frozen walk and its approach to the post recover toward its own driver's read.
falsifier: On seed 9001 the habit alone through the fixed Aim driver enters the course before a first death in fewer than 33 of 48 lives, or dies more than 33 times.
primary: none - an instrument; frozen course entries before a first death, deaths, lives within 300 u of the post (evaluation-only telemetry)
base_rate_source: R330
base_rate: 0
effect: none - an instrument; through the Aim driver without the senses 27/48 and 38 deaths; through its own driver 38/48 and 27 deaths
exposure_body_hours_per_arm: 5
max_hours: 1
codex_budget_pct: 0
p_success: 0.6
stop: the two reads; earlier only for a crash
arms:
  - name: habit
    what: L9's 120-minute checkpoint alone through the Aim driver with its scalar senses, practice off, seed 9001
  - name: system
    what: A5-run's final state with the senses, seed 9001
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  A5=$(ls -d /home/yezus/agent/runs/lab/A5-run/2026*/ | tail -1)aim
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_habit --ref "habit_s9001=$A5" --extra "--go 0 --practice 0 --habit $R9/ckpt_u234059.pt" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_habit.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_system --ref "system_s9001=$A5" --extra "--go 0 --gate 1 --q-engage 1.0 --practice-repeat 3 --habit $R9/ckpt_u234059.pt" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_system.log 2>&1
  for w in watch_habit watch_system; do ~/venvs/gpu/bin/python scripts/aim_read.py --watch $LAB_RUN/$w --out $LAB_RUN/$w/aim_read.json > /dev/null 2>&1; done
---

The Aim driver called the habit's observe without the scalar vector the squirrel driver builds (scripts/squirrel.py Scalars); the
parent habit (q4_pay_learn) has no scalar input, which is why A2's habit read matched the parent; L9's checkpoint has use_sc. The two
progress slots stay zero (they come from the squirrel driver's progress sense and pay machinery).
