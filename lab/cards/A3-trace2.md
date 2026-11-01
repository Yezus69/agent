---
id: A3-trace2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The agent never pounds the post because its policy never chooses the act there, not because the act is precise - in L8, L9 and A2 a jump started within 150 u of the post reached its top 8 times in 25 (by evaluation-only telemetry), but the policy jumped there once per 18 s and spent 0.3-1.6 s per body-hour there, and on the stake top it never pressed jump then Z. With the search off (it pulled bodies away, R323), the thinker's own targets marking where to practise (the world model's coarse place sense, AUC 0.98 for within 150 u vs beyond 600 u of a post target), and the thinker naming the buttons to practise there, the agent's own library chunks with those buttons played on the habit's stick put many jumps and jump-plus-Z presses where the thinker points, so the stake top is reached and pounded in training.
falsifier: In 25 live minutes - Terra's new targets carry no usable buttons; or practice never runs within 300 u of the post; or jump starts within 150 u of the post per course body-hour not above A2's 0.13 (7 in 53.3); or no stake-top episode (Mario within 60 u of the post above y 950); or course entries per course-visit start below 0.8 of A2's training rate.
primary: none - an instrument; stake-top episodes and ground-pound landings on the post top in training, jump starts within 150 u of the post per course body-hour (evaluation-only telemetry)
base_rate_source: R323
base_rate: 0
effect: none - an instrument; A2 training 53.3 course body-h - 7 jump starts within 150 u, 2 stake-top episodes, 0 pounds on the post; L9 129 course body-h - 11, 4, 0
exposure_body_hours_per_arm: 37
max_hours: 1.5
codex_budget_pct: 1
p_success: 0.35
stop: 25 live minutes, then one frozen read; earlier only for a crash, a learner below 1 update/s for 5 minutes, the Codex meter at 78 percent or a constraint breach
arms:
  - name: aim
    what: the Aim system with --go 0 (no search; practice of Terra's buttons wherever a body is near one of Terra's targets, the habit's stick kept on moving chunks), from A2's final world model, no carried targets (every target named in this run by Terra, with its buttons), L9's ring, fresh hands
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  A2=/home/yezus/agent/runs/lab/A2-run/20261101-101231/aim
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  ~/venvs/gpu/bin/python scripts/aim.py --run $LAB_RUN/aim --envs 32 --minutes 25 --device cuda:2 --gpus 2 --world-device cuda:0 --hands-device cuda:1 --world $A2/world.pt --replay $R9 --seed 31 --nce off --go 0 --q-engage 0.01 > $LAB_RUN/aim.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch_s9001 --ref "final_s9001=$LAB_RUN/aim" --extra "--go 0 --q-engage 0.01" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_s9001.log 2>&1
  ~/venvs/gpu/bin/python scripts/aim_read.py --watch $LAB_RUN/watch_s9001 --out $LAB_RUN/watch_s9001/aim_read.json > /dev/null 2>&1
  ~/venvs/gpu/bin/python scripts/aim_read.py --train $LAB_RUN/aim --out $LAB_RUN/train_read.json > /dev/null 2>&1
---

Session 4 of 11-01. The world model's cross-life place sense cannot place a body precisely at the stake (R325; the post area's views
are dominated by the moving Chomp and are sparse in memory), but the act there is not precise: about a third of jumps started
within 150 u reach the top by a ledge grab. So this trace drops the search and tests whether the thinker can direct the hands
through the buttons it names for its own targets. Terra's targets now carry "buttons" (combinations of A, B, Z, C_LEFT, C_RIGHT,
C_UP, C_DOWN); practice draws own library chunks whose pressed buttons equal one of them (all chunks if none), evenly over button
patterns; a moving chunk keeps the habit's stick and replaces its buttons, a chunk that starts still plays its own stick.

Second attempt (R326 broken: in this mode the engage radius kept the search's floor of twice the arrival radius, so practice ran on
40% of ticks). Now a target's region is the 1% of recent own moments nearest it, with no floor, and every target is Terra's own.
