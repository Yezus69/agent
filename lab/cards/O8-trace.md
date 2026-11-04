---
id: O8-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: v7 (2cdc4664, the complete build of the 11-03 audit's fixes) runs end to end for 30 live minutes from O8-fit's warm start (baseline o8_start), and its first window shows the act at the post being made - castle-grounds lives reach the course at least as often as O3-run's free play, practice gathers at the place Terra names for its next milestone, bodies on the stake top hold the stick still, and a pound lands on the post
falsifier: In the first 30 live minutes, read by scripts/window_read.py (telemetry for evaluation only), any of these - castle-grounds lives reaching the course below 60% (O7 33.9%); practice decisions within 300 u of the post below 4% of in-course practice (O7 0.4%); no still-stick decision on the stake top (O7 0); no pound on the post (O7 0). Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels or place labels, a part without gradient
primary: window_read.py's four first-window checks (grounds lives reaching the course, practice within 300 u of the post, still-stick decisions on the stake top, pounds on the post) and lives with two and three pounds; beside them the instrument checks - frontier pay and event-head pays per minute, Terra's milestones and at-frames, place labels, practice tries by stick mode, learner and dreamer throughput, the surgery
max_hours: 2
codex_budget_pct: 2
p_success: 0.5
stop: instrument failures only; the planned read is window_read.py, post_read.py and the surgery after 30 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  T7=/home/yezus/agent/runs/lab/O7-trace/20261103-071659/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 30 --ckpt $B/baselines/o8_start.pt --restart-every 20 --keep-min 10 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 601 --archive 1 --saves $B/saves/o8 --places-from $B/places/places.json --bar-from $T7/judge.jsonl --judge-rubric-dir $T7/rubrics > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-03, the owner's "Build it all". The first window of the complete system: if it passes, the long run continues from this run's
end state (--resume-from), so no minute of it is wasted; if it fails, the failing link is fixed before anything longer runs. A fresh
frontier memory and success store, Terra's place book from runs/core/places, fresh saves (0 stars).
