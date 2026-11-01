---
id: A4-run2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Practice of the thinker's buttons lands pounds on the Chain Chomp's post when it is gated by the thinker's own ratings instead of the world model's place sense. A3-trace2 (R327) and A3-run (R328) gated practice by the world model's distance to Terra's targets, which was on only 24-26% of the time a body stood within 150-300 u of the post; a ridge readout of the world model's state on Terra's per-frame ratings, fitted on A3-run's own first 60% of reviews, ranks the rest at 0.91 and at Terra's median life peak opens on 11.5% of frames, all in the course, 96% at the frontier, and 75-82% of the time within 150-300 u of the post (11 test frames there; evaluation-only telemetry). With L9's 120-minute checkpoint as the habit bringing bodies to the post, practice gated this way is on when bodies are beside the post, and its still A+Z chunks on the stake top and running A-then-Z chunks over it land pounds on the post.
falsifier: In 75 live minutes of training - no ground-pound landing on the post top (Mario within 70 u of the post above y 850, evaluation-only telemetry); or practice on less than half the time a body is within 150 u of the post; or more than a quarter of practice ticks outside the course.
primary: none - an instrument; ground-pound landings on the post top per course body-hour, practice share beside the post, practice share outside the course (evaluation-only telemetry)
base_rate_source: R327
base_rate: 0
effect: none - an instrument; A3-trace2 0 pounds on the post top in 27.4 course body-h, practice on 17% of the time within 150 u, 33% of practice outside the course
exposure_body_hours_per_arm: 110
max_hours: 2
codex_budget_pct: 3
p_success: 0.45
stop: 75 live minutes, then frozen reads; earlier only for a crash, a learner below 1 update/s for 5 minutes, the Codex meter at 78 percent or a constraint breach
arms:
  - name: aim
    what: A3-run's system with --gate 1 (practise where the rating readout is at or above Terra's median life peak) and the region test opened (--q-engage 1.0, so the nearest of Terra's targets only picks the buttons), from A3-run's final world model and Terra's targets
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  A3=/home/yezus/agent/runs/lab/A3-run/20261101-131318/aim
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  ~/venvs/gpu/bin/python scripts/aim.py --run $LAB_RUN/aim --envs 32 --minutes 75 --device cuda:2 --gpus 2 --world-device cuda:0 --hands-device cuda:1 --habit $R9/ckpt_u234059.pt --world $A3/world.pt --targets-from $A3/targets.pt --replay $A3 --rated-from $A3/judge.jsonl --seed 43 --nce off --go 0 --gate 1 --gate-share 0.12 --q-engage 1.0 > $LAB_RUN/aim.log 2>&1
  for s in 9001 9002; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_s$s --ref "final_s$s=$LAB_RUN/aim" --extra "--go 0 --gate 1 --q-engage 1.0 --habit $R9/ckpt_u234059.pt" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed $s --stick 0.75 > $LAB_RUN/watch_s$s.log 2>&1; done
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_nopractice --ref "nopractice_s9001=$LAB_RUN/aim" --extra "--go 0 --practice 0 --habit $R9/ckpt_u234059.pt" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_nopractice.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_hands --ref "hands_s9001=$LAB_RUN/aim" --extra "--hands-act 1" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_hands.log 2>&1
  for w in watch_s9001 watch_s9002 watch_nopractice watch_hands; do ~/venvs/gpu/bin/python scripts/aim_read.py --watch $LAB_RUN/$w --out $LAB_RUN/$w/aim_read.json > /dev/null 2>&1; done
  ~/venvs/gpu/bin/python scripts/aim_read.py --train $LAB_RUN/aim --out $LAB_RUN/train_read.json > /dev/null 2>&1
---

Session 4 of 11-01. The thinker-buttons practice (R327) with the rating gate (a194d408). The frozen reads compare the system with
practice on and off (D005: the thinker's buttons are its tool) and read the hands alone (what was learned into weights).

Second attempt (R329 broken: the gate's bar was Terra's median life peak over its first reviews, 4.75, so practice ran on 78% of
ticks). The bar is now the top 12% of the rated frames the readout is fitted on, and the run starts from A3-run's ring with Terra's
32,806 rated frames from A3-run's reviews (bar 35.0, the gate checked offline in R328).
