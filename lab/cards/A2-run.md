---
id: A2-run
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The Aim system (lab/proposals/2026-11-01-aim-design.md) - the frozen parent habit, a world model on fixed tokens that learns all run, Terra naming targets as remembered moments, search over the agent's own remembered chunks toward those targets in the loop, practice of in-place own chunks at a reached target, pay at once on arrival, and hands that learn on GPU1 - reaches the frontier from power-on in more frozen lives than R314's final state while keeping the parent's walk, and produces the first ground-pound landings on the Chain Chomp's post.
falsifier: On the final state's frozen reads (seeds 9001-9004, 192 lives) - lives reaching the frontier before a first death (within 1,000 u of the post or onto the mountain's foot, slope or climb) not above R314's 104/192 at one-sided Fisher p < 0.05; or course entries before a first death below 0.9 of the parent's 182/192 (164); or no ground-pound landing within 300 u of the post in training and frozen play together (R314 0 in 290 body-hours).
primary: frozen lives reaching the frontier before a first death, final state, seeds 9001-9004 pooled
effect: R314 104/192 -> at least 125/192
base_rate: R314 final 104/192 frontier lives (0.54 per life); parent q4_pay_learn 55/192; course entries R314 128/192, parent 182/192; ground-pound landings within 300 u of the post 0 in 290 body-hours (L8+L9)
base_rate_source: R314
exposure_body_hours_per_arm: 84
max_hours: 2.5
codex_budget_pct: 4
arms:
  - name: aim
    what: the Aim system for 60 live minutes from the A0-world5 world model, fresh hands and L9-run's last ring, Terra with targets
  - name: frozen
    baseline: q4_pay_learn
p_success: 0.35
stop: 60 live minutes, then the surgery and the frozen reads; earlier only for a crash, NaN, a learner below 1 update/s for 5 minutes, the Codex meter at 78 percent or a constraint breach
trace: lab/cards/A2-run.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  W=/home/yezus/agent/runs/lab/A0-world5/20261101-094431/off/world.pt
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  ~/venvs/gpu/bin/python scripts/aim.py --run $LAB_RUN/aim --envs 32 --minutes 60 --device cuda:2 --gpus 2 --world-device cuda:0 --hands-device cuda:1 --world $W --replay $R9 --seed 24 --nce off --go-max 900 > $LAB_RUN/aim.log 2>&1
  mkdir -p $LAB_RUN/surgery
  ~/venvs/gpu/bin/python scripts/aim_surgery.py --run $LAB_RUN/aim --world0 $W --device cuda:0 --out $LAB_RUN/surgery/end.json > $LAB_RUN/surgery.log 2>&1 &
  s1=$!
  for s in 9001 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_s$s --ref "final_s$s=$LAB_RUN/aim" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed $s --stick 0.75 > $LAB_RUN/watch_s$s.log 2>&1; done
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_nopractice --ref "nopractice_s9001=$LAB_RUN/aim" --extra "--practice 0" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_nopractice.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_habit --ref "habit_s9001=$LAB_RUN/aim" --extra "--search 0" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_habit.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_hands --ref "hands_s9001=$LAB_RUN/aim" --extra "--hands-act 1" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_hands.log 2>&1
  for w in watch_s9001 watch_s9002 watch_s9003 watch_s9004 watch_nopractice watch_habit watch_hands; do ~/venvs/gpu/bin/python scripts/aim_read.py --watch $LAB_RUN/$w --out $LAB_RUN/$w/aim_read.json > /dev/null 2>&1; done
  ~/venvs/gpu/bin/python scripts/aim_read.py --train $LAB_RUN/aim --out $LAB_RUN/train_read.json > /dev/null 2>&1
  wait $s1
---

The first gated run of the Aim system (D047). It is read against R314's numbers: frozen frontier 104/192, course entries before a
first death 128/192, 0 ground pounds on the post. Beside it: the same final state with practice off, the habit alone through the new
driver (a driver check against the parent's 46/48), and the hands alone (the learned policy, which never played in training).
