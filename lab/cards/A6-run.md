---
id: A6-run
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Pounds on the Chain Chomp's post were rare (3 in about 160 course body-hours) because practice was off on the stake top - on during 13% of stake-top ticks (R331) - since the gate's bar was a quantile of Terra's true ratings compared with the readout's shrunk predictions (it opened on 3.6% of ticks, not 12%), and because the habit played without its scalar senses (R332). With both fixed (a1fdbbb8, 89440fed), practice is on for a much larger share of stake-top ticks and the habit keeps its walk, so pounds on the post top come several times an hour and some life lands two.
falsifier: In 75 live minutes of training - practice on during less than 30% of stake-top ticks; or fewer than 3 ground-pound landings on the post top (Mario within 70 u of the post above y 850, evaluation-only telemetry).
primary: none - an instrument; practice share on the stake top, pounds on the post top per course body-hour, lives with 2 and 3 pounds on it
base_rate_source: R331
base_rate: 0
effect: none - an instrument; A4-run2 2 pounds on the top in 57 course body-h, A5-run 0 in 58, practice on during 13% of stake-top ticks
exposure_body_hours_per_arm: 110
max_hours: 2
codex_budget_pct: 0
p_success: 0.4
stop: 75 live minutes, then frozen reads; earlier only for a crash, a learner below 1 update/s for 5 minutes or a constraint breach
arms:
  - name: aim
    what: L9's 120-minute checkpoint as the habit, now with its scalar senses; no search; Terra's buttons practised where the readout of Terra's ratings is in the top 12% of its own predictions; no drilling; Terra's reviews off (Codex meter 77 of 80), the gate fitted on A5-run's rated frames and A5-run's targets carried; continuing A5-run's world model, hands and ring
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  A5=/home/yezus/agent/runs/lab/A5-run/20261101-160029/aim
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  ~/venvs/gpu/bin/python scripts/aim.py --run $LAB_RUN/aim --envs 32 --minutes 75 --device cuda:2 --gpus 2 --world-device cuda:0 --hands-device cuda:1 --habit $R9/ckpt_u234059.pt --world $A5/world.pt --hands $A5/hands.pt --targets-from $A5/targets.pt --replay $A5 --rated-from $A5/judge.jsonl --seed 53 --nce off --go 0 --gate 1 --gate-share 0.12 --q-engage 1.0 --judge-every 0 > $LAB_RUN/aim.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_s9001 --ref "final_s9001=$LAB_RUN/aim" --extra "--go 0 --gate 1 --q-engage 1.0 --habit $R9/ckpt_u234059.pt" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_s9001.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_hands --ref "hands_s9001=$LAB_RUN/aim" --extra "--hands-act 1" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_hands.log 2>&1
  for w in watch_s9001 watch_hands; do ~/venvs/gpu/bin/python scripts/aim_read.py --watch $LAB_RUN/$w --out $LAB_RUN/$w/aim_read.json > /dev/null 2>&1; done
  ~/venvs/gpu/bin/python scripts/stake_read.py $LAB_RUN/aim > $LAB_RUN/stake_read.json 2> /dev/null
---

Session 4 of 11-01, after R331 and R332. Terra's reviews are off to stay under the Codex cap (D031); the gate and the targets come from
A5-run's reviews. Without relabel pay the hands learn only from deaths, coins and stars in this run, so the hands' read is a diagnostic.
