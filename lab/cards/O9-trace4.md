---
id: O9-trace4
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With Terra's reviews of lives that practised at Terra's frontier spot spending half their frames on that practice, and Terra's picks between frontier rounds only for the steps on the way (milestones rated below the frontier), v8 continued from O9-trace3's state has Terra name pounds on the post, so the agent's own event sense and pay can credit them, while its practice at the post holds
falsifier: In 30 live minutes, read by window_read.py and post_read.py (telemetry for evaluation only) and judge.jsonl, any of these - a pound on the post in a reviewed life that Terra's events for that life do not name (R379 1 of 1 unnamed); fewer than 2 pounds on the post (R379 2); practice within 300 u of the post below 4% of in-course practice (R379 4.91%). Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, no answered pick, a part without gradient
primary: the three checks; beside them lives with two and three pounds, event-head firings near the pounds, picks per milestone (castle door, painting), castle-grounds lives reaching the course and drowning (R379 47.8% and 38.2%), stake-top episodes, Z in the air above the top, the live progress sense, the surgery
max_hours: 2
codex_budget_pct: 2
p_success: 0.3
stop: instrument failures only; the planned read is window_read.py, post_read.py, the sense read and the surgery after 30 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O9-trace3/20261104-074516/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 30 --ckpt $TR/net.pt --resume-from $TR --restart-every 20 --keep-min 10 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 607 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/sense_gate.py --replay $LAB_RUN/learn/learner_replay.npz --ckpt $LAB_RUN/learn/net.pt --telem-run $LAB_RUN/learn --minutes 0 --held 0 --device cuda:1 --out $LAB_RUN/sense_read.json > $LAB_RUN/sense_read.log 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04, after R379 (all three first-window checks passed): Terra named neither of R379's pounds - its one review of a pound life
listed only the red coin above the stake - so nothing credits the act, and the pick rotation spent picks on other stars' steps.
It resumes O9-trace3's replay, frontier, Terra's picks, places, milestones, lives and final network.
