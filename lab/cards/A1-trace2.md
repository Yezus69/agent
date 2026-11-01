---
id: A1-trace2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The Aim system's exact training command (lab/proposals/2026-11-01-aim-design.md) runs end to end for 15 live minutes - the frozen parent habit plays, the world model learns on GPU0 and the hands on GPU1 from the shared ring, Terra reviews lives and names targets, bodies engage targets, the search plays remembered chunks toward waypoints, a reached target pays once per life on its own row and practice draws in-place chunks there - and one target walks end to end from Terra's review to a paid row and the hands' update.
falsifier: Any of - a crash or a learner process exits; the world learner or the hands learner logs fewer than 2 updates per second; no target is named by Terra in 15 minutes; no body engages a target, or none reaches one; a reach payment lands on a row other than the reaching tick's, or twice for one target in one life; search decisions take more than 30 ms per tick on average; frozen course entries before a first death on seed 9001 below 40 of 48 (the parent habit plays outside targets; R314's parent read 46).
primary: none - an instrument; the plumbing lines above
base_rate_source: R317
base_rate: 0
effect: none - an instrument
exposure_body_hours_per_arm: 0
max_hours: 1.5
codex_budget_pct: 2
p_success: 0.45
stop: a crash, NaN, a constraint breach or the Codex meter at 78 percent; otherwise 15 live minutes, the end surgery and one frozen read
arms:
  - name: aim
    what: the Aim system from q4_pay_learn as the frozen habit, the A0-world5 no-contrast world model, fresh hands, L9-run's last ring as the starting replay, Terra with targets
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  W=/home/yezus/agent/runs/lab/A0-world5/20261101-094431/off/world.pt
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  ~/venvs/gpu/bin/python scripts/aim.py --run $LAB_RUN/aim --envs 32 --minutes 15 --device cuda:2 --gpus 2 --world-device cuda:0 --hands-device cuda:1 --world $W --replay $R9 --seed 23 --nce off > $LAB_RUN/aim.log 2>&1
  mkdir -p $LAB_RUN/surgery
  ~/venvs/gpu/bin/python scripts/aim_surgery.py --run $LAB_RUN/aim --world0 $W --device cuda:0 --out $LAB_RUN/surgery/end.json > $LAB_RUN/surgery.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver aim.py --out $LAB_RUN/watch --ref "end_s9001=$LAB_RUN/aim" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch.log 2>&1
  wait $s1
---

The trace of the Aim build (D047). Its log is the trace the learning card cites. Telemetry is used only by the frozen read's scorer.
