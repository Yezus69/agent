---
id: A7-run
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The Chain Chomp is released when a practice period that starts standing keeps standing. In every pound on the post today (R328, R330, A6-run) the next practice chunk took the habit's running stick and walked Mario off the top; in A6-run the same body pounded twice more within 2.3 s, on the grass 164 u and 227 u away. If a practice period keeps the stick mode of its first chunk (--practice-commit 1), a period that starts with a standing chunk on the top keeps jumping and pounding in place, so second and third pounds land on the post in the same life.
falsifier: In 75 live minutes of training - no life with two or more ground-pound landings on the post top (Mario within 70 u of the post above y 850, evaluation-only telemetry).
primary: none - an instrument; lives with 2 and 3 pounds on the post top (3 = the release), pounds on the post top per course body-hour
base_rate_source: R333
base_rate: 0
effect: none - an instrument; R328, R330 and A6-run together 4 pounds on the post top in about 240 course body-h, no life with two
exposure_body_hours_per_arm: 110
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: 75 live minutes, then frozen reads; earlier only for a crash, a learner below 1 update/s for 5 minutes or a constraint breach
arms:
  - name: aim
    what: A6-run's system (L9's 120-minute checkpoint with its scalar senses, no search, Terra's buttons practised where the readout of Terra's ratings is in the top 12% of its predictions, Terra's reviews off) with --practice-commit 1 and the player's world model frozen at the start (--world-reload 0, so the gate fitted on A5-run's ratings stays valid - in A6-run it went stale once those rows left the ring and practice stopped near the post), continuing A6-run's world model, hands, ring and A5-run's ratings and targets
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  A6=/home/yezus/agent/runs/lab/A6-run/20261101-173458/aim
  A5=/home/yezus/agent/runs/lab/A5-run/20261101-160029/aim
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  ~/venvs/gpu/bin/python scripts/aim.py --run $LAB_RUN/aim --envs 32 --minutes 75 --device cuda:2 --gpus 2 --world-device cuda:0 --hands-device cuda:1 --habit $R9/ckpt_u234059.pt --world $A6/world.pt --hands $A6/hands.pt --targets-from $A5/targets.pt --replay $A5 --rated-from $A5/judge.jsonl --seed 59 --nce off --go 0 --gate 1 --gate-share 0.12 --q-engage 1.0 --judge-every 0 --practice-commit 1 --world-reload 0 > $LAB_RUN/aim.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_s9001 --ref "final_s9001=$LAB_RUN/aim" --extra "--go 0 --gate 1 --q-engage 1.0 --practice-commit 1 --habit $R9/ckpt_u234059.pt" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_s9001.log 2>&1
  ~/venvs/gpu/bin/python scripts/aim_read.py --watch $LAB_RUN/watch_s9001 --out $LAB_RUN/watch_s9001/aim_read.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/stake_read.py $LAB_RUN/aim > $LAB_RUN/stake_read.json 2> /dev/null
---

Session 4 of 11-01. The ring and the gate's ratings come from A5-run (its reviews are the newest Terra made; A6-run had Terra off), so
the gate is the same one A6-run used; the world model and hands continue from A6-run. Terra's reviews stay off (Codex 77 of 80).
