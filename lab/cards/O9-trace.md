---
id: O9-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With Terra's labels spread over every row of its reviewed lives, Terra picking the practice spots from the agent's own recent moments, milestone places from the current milestone only, no arrival by a coarse place name, practice that steers toward Terra's spot and ratings that put the spot where a move is made clearly above its area, v8 continued from O8-trace3's state and O9-sense's spread-label network brings bodies to the Chain Chomp's post and makes the act there in its first 30 minutes
falsifier: In 30 live minutes, read by window_read.py, post_read.py and sense_gate.py --minutes 0 (telemetry for evaluation only), any of these - no pound on the post (R375 0); practice within 300 u of the post below 4% of in-course practice (R375 0.89%); the median distance to the post of the moments Terra picked above 600 u; the live progress sense's median within-visit correlation with distance to the post above -0.35 (R375 network -0.15). Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, no answered pick, a part without gradient
primary: the four checks; beside them lives with two and three pounds, stake-top episodes and still-stick decisions there, castle-grounds lives reaching the course, goals to Terra's picked spots, rows labelled per review, own pay per minute, the surgery
max_hours: 2
codex_budget_pct: 2
p_success: 0.3
stop: instrument failures only; the planned read is window_read.py, post_read.py, the sense read and the surgery after 30 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O8-trace3/20261103-235549/learn
  NET=/home/yezus/agent/runs/lab/O9-sense/20261104-062332/dense_net.pt
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 30 --ckpt $NET --resume-from $TR --restart-every 20 --keep-min 10 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 604 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/sense_gate.py --replay $LAB_RUN/learn/learner_replay.npz --ckpt $LAB_RUN/learn/net.pt --telem-run $LAB_RUN/learn --minutes 0 --held 0 --device cuda:1 --out $LAB_RUN/sense_read.json > $LAB_RUN/sense_read.log 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04, the owner's "complete the work it started and solve the core learning problem". R375 left three links broken
(presence at the post, the moat, the act on the top). The dig under them (O9-sense card) found the core one: the progress
sense memorised Terra's sampled frames and gave pay and search noise at the frontier, so the critic learned survival and
steered away from the post. v8 fixes the sense's labels, grounds "where" in Terra's own look at the agent's memories, and
removes the scattered milestone places and the coarse arrival. If it fails, the run stops here with the evidence.
