---
id: A3-run
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Thinker-directed practice lands ground pounds on the Chain Chomp's post once the habit brings bodies to it. A3-trace2 (R327) showed the thinker names the stake with the right buttons and practice is on about half the time a body is within 300 u of the post, but the parent habit spent only 0.14 s per course body-hour within 150 u. L9's 120-minute checkpoint came within 300 u of the post in 16 of 48 frozen lives against the parent's 3 (R314's reads), and about a third of jumps started within 150 u reach the stake top (8 of 25 in L8, L9, A2). With that checkpoint as the habit, the practice of Terra's buttons (A, Z, A+Z) at Terra's own stake targets puts jumps and jump-plus-Z presses on the stake top often enough to land pounds on it in 60 live minutes.
falsifier: In 60 live minutes of training - no ground-pound landing on the post top (Mario within 70 u of the post above y 850, evaluation-only telemetry); or fewer than 3 stake-top episodes.
primary: none - an instrument; ground-pound landings on the post top and stake-top episodes in training, per course body-hour
base_rate_source: R327
base_rate: 0
effect: none - an instrument; A3-trace2 27.4 course body-h - 0 pounds on the post top, 2 stake-top episodes; L9 129 course body-h - 0 and 4
exposure_body_hours_per_arm: 88
max_hours: 2
codex_budget_pct: 2
p_success: 0.55
stop: 60 live minutes, then one frozen read of the system and one of the hands; earlier only for a crash, a learner below 1 update/s for 5 minutes, the Codex meter at 78 percent or a constraint breach
arms:
  - name: aim
    what: the Aim system with --go 0 and practice regions at the 0.3% of own moments nearest each target, L9's 120-minute checkpoint as the frozen habit, A3-trace2's final world model and Terra's targets from A3-trace2 (its own notebook), L9's ring, fresh hands
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  T2=/home/yezus/agent/runs/lab/A3-trace2/20261101-124207/aim
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  ~/venvs/gpu/bin/python scripts/aim.py --run $LAB_RUN/aim --envs 32 --minutes 60 --device cuda:2 --gpus 2 --world-device cuda:0 --hands-device cuda:1 --habit $R9/ckpt_u234059.pt --world $T2/world.pt --targets-from $T2/targets.pt --replay $R9 --seed 37 --nce off --go 0 --q-engage 0.003 > $LAB_RUN/aim.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_s9001 --ref "final_s9001=$LAB_RUN/aim" --extra "--go 0 --q-engage 0.003 --habit $R9/ckpt_u234059.pt" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_s9001.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_hands --ref "hands_s9001=$LAB_RUN/aim" --extra "--hands-act 1" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_hands.log 2>&1
  for w in watch_s9001 watch_hands; do ~/venvs/gpu/bin/python scripts/aim_read.py --watch $LAB_RUN/$w --out $LAB_RUN/$w/aim_read.json > /dev/null 2>&1; done
  ~/venvs/gpu/bin/python scripts/aim_read.py --train $LAB_RUN/aim --out $LAB_RUN/train_read.json > /dev/null 2>&1
---

Session 4 of 11-01, after R325-R327. A3-trace2 showed the two halves separately: the thinker directs the buttons correctly, and the
practice region is imprecise; exposure at the post was the binding limit with the parent habit. This run asks only whether the act
happens when bodies are at the post. It is a training-time success test, not a learning claim: the habit is frozen and practice is
random within the thinker's buttons. The frozen read of the system will not keep the parent's walk (L9's checkpoint enters the course
before a first death in 38 of 48 against 45, and practice fires off target); the hands' read is a diagnostic of what they learned.
