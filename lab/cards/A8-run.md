---
id: A8-run
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Practice spread over the whole rated frontier halts the habit's approach to the Chain Chomp's post (time within 150 u per course body-hour 2.5 with practice effectively off, 0.75-1.8 with it on; R330-R334), while the gate concentrated on the top 4% of the readout's predictions still opens 70% of the time within 150 u of the post and on 8 of 11 stake-top frames but on only 5.6% of course frames (A5-run's lived frames). With that narrower gate (and practice periods mixing standing and moving chunks again - committed periods kept bodies away from the post in R334), bodies reach the post as often as the habit alone and practise there, so pounds on the post top come several times an hour and a life lands two or three.
falsifier: In 75 live minutes of training - time within 150 u of the post below 2.0 s per course body-hour; or fewer than 2 ground-pound landings on the post top (Mario within 70 u of the post above y 850, evaluation-only telemetry); or no life with two.
primary: none - an instrument; pounds on the post top per course body-hour, lives with 2 and 3 pounds on it, time within 150 u of the post, practice share on the stake top
base_rate_source: R334
base_rate: 0
effect: none - an instrument; today 4 pounds on the post top in about 300 course body-h, never two in one life
exposure_body_hours_per_arm: 110
max_hours: 2
codex_budget_pct: 0
p_success: 0.25
stop: 75 live minutes, then frozen reads; earlier only for a crash, a learner below 1 update/s for 5 minutes or a constraint breach
arms:
  - name: aim
    what: A7-run's system without committed periods (L9's 120-minute checkpoint with its scalar senses, no search, Terra's buttons, the player's world model fixed, Terra's reviews off) with the gate at the top 4% of the readout's predictions, continuing A7-run's world model and hands, A5-run's ring, ratings and targets
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  A7=/home/yezus/agent/runs/lab/A7-run/20261101-185759/aim
  A5=/home/yezus/agent/runs/lab/A5-run/20261101-160029/aim
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  ~/venvs/gpu/bin/python scripts/aim.py --run $LAB_RUN/aim --envs 32 --minutes 75 --device cuda:2 --gpus 2 --world-device cuda:0 --hands-device cuda:1 --habit $R9/ckpt_u234059.pt --world $A7/world.pt --hands $A7/hands.pt --targets-from $A5/targets.pt --replay $A5 --rated-from $A5/judge.jsonl --seed 61 --nce off --go 0 --gate 1 --gate-share 0.04 --q-engage 1.0 --judge-every 0 --world-reload 0 > $LAB_RUN/aim.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_s9001 --ref "final_s9001=$LAB_RUN/aim" --extra "--go 0 --gate 1 --q-engage 1.0 --habit $R9/ckpt_u234059.pt" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_s9001.log 2>&1
  ~/venvs/gpu/bin/python scripts/aim_read.py --watch $LAB_RUN/watch_s9001 --out $LAB_RUN/watch_s9001/aim_read.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/stake_read.py $LAB_RUN/aim > $LAB_RUN/stake_read.json 2> /dev/null
---

Session 4 of 11-01. The gate-share trade-off is in lab/proposals/2026-11-01-session5-handoff.md ("Practice versus approach").
