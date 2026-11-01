---
id: A5-run
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The Chain Chomp is released (its post pounded three times in one life) once each practice move is drilled three times in a row. In A3-run (R328) and A4-run2 (R330) a practice chunk of Terra's buttons landed a pound on the post top and the post sank, but the next draw was a new random chunk and the habit's stick walked Mario off within 2 ticks, so the next pound hit the grass 108-135 u away. Played three times in a row, a standing jump-plus-Z that just pounded the post is tried again at once from the sunk post, so second and third pounds follow in the same life.
falsifier: In 75 live minutes of training - no life with two or more ground-pound landings on the post top (Mario within 70 u of the post above y 850, evaluation-only telemetry); or fewer pounds on the post top per course body-hour than A4-run2's.
primary: none - an instrument; lives with 2 and with 3 pounds on the post top, pounds on the post top per course body-hour (evaluation-only telemetry)
base_rate_source: R330
base_rate: 0
effect: none - an instrument; A3-run and A4-run2 together 2 pounds on the post top in about 85 course body-h, no life with two
exposure_body_hours_per_arm: 110
max_hours: 2
codex_budget_pct: 3
p_success: 0.3
stop: 75 live minutes, then frozen reads; earlier only for a crash, a learner below 1 update/s for 5 minutes, the Codex meter at 78 percent or a constraint breach
arms:
  - name: aim
    what: A4-run2's system (L9's 120-minute checkpoint as the habit, no search, Terra's buttons practised where the readout of Terra's own ratings is in its top 12%) with --practice-repeat 3, continuing A4-run2's world model, hands, ring, Terra's ratings and targets
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  A4=/home/yezus/agent/runs/lab/A4-run2/20261101-143019/aim
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  ~/venvs/gpu/bin/python scripts/aim.py --run $LAB_RUN/aim --envs 32 --minutes 75 --device cuda:2 --gpus 2 --world-device cuda:0 --hands-device cuda:1 --habit $R9/ckpt_u234059.pt --world $A4/world.pt --hands $A4/hands.pt --targets-from $A4/targets.pt --replay $A4 --rated-from $A4/judge.jsonl --seed 47 --nce off --go 0 --gate 1 --gate-share 0.12 --q-engage 1.0 --practice-repeat 3 > $LAB_RUN/aim.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_s9001 --ref "final_s9001=$LAB_RUN/aim" --extra "--go 0 --gate 1 --q-engage 1.0 --practice-repeat 3 --habit $R9/ckpt_u234059.pt" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_s9001.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_nopractice --ref "nopractice_s9001=$LAB_RUN/aim" --extra "--go 0 --practice 0 --habit $R9/ckpt_u234059.pt" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_nopractice.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_hands --ref "hands_s9001=$LAB_RUN/aim" --extra "--hands-act 1" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_hands.log 2>&1
  for w in watch_s9001 watch_nopractice watch_hands; do ~/venvs/gpu/bin/python scripts/aim_read.py --watch $LAB_RUN/$w --out $LAB_RUN/$w/aim_read.json > /dev/null 2>&1; done
  ~/venvs/gpu/bin/python scripts/aim_read.py --train $LAB_RUN/aim --out $LAB_RUN/train_read.json > /dev/null 2>&1
---

Session 4 of 11-01. The release is the next gap after the first pounds (R328, R330). Drilling a move is the general human practice
of repetition; it needs no new sense. The hands continue from A4-run2 (learned state accumulates); the thinker's buttons and the
practice are tools (D005), so the frozen reads give the system with practice on and off and the hands alone.
