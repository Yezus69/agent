---
id: O9-trace3
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With Terra picking a spot for every milestone on the way (the frontier milestone every other round), each body heading for the next Terra-picked step beyond its own progress, Terra's picks keeping the level Terra gave them, and practice at Terra's spot for the frontier milestone starting once the body is near it and at least as far along as a typical life gets, v8 continued from O9-trace2's state practises at the Chain Chomp's post and pounds it more often than R378
falsifier: In 30 live minutes, read by window_read.py and post_read.py (telemetry for evaluation only), any of these - fewer than 2 pounds on the post (R378 1); practice within 300 u of the post below 4% of in-course practice (R378 2.84%); the median distance to the post of Terra's frontier picks above 600 u (R378 231 u). Or a crash, a NaN, no learner updates, no dreamer output, no Terra labels, no answered pick, a part without gradient
primary: the three checks; beside them lives with two and three pounds, stake-top episodes, Z in the air above the top, castle-grounds lives reaching the course and drowning (R378 47.5% and 39.2%), the share of in-course decisions that practise (R378 8.5%), arrivals by the frontier level, picks per milestone, the live progress sense, the surgery
max_hours: 2
codex_budget_pct: 2
p_success: 0.35
stop: instrument failures only; the planned read is window_read.py, post_read.py, the sense read and the surgery after 30 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O9-trace2/20261104-065923/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 30 --ckpt $TR/net.pt --resume-from $TR --restart-every 20 --keep-min 10 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 606 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/sense_gate.py --replay $LAB_RUN/learn/learner_replay.npz --ckpt $LAB_RUN/learn/net.pt --telem-run $LAB_RUN/learn --minutes 0 --held 0 --device cuda:1 --out $LAB_RUN/sense_read.json > $LAB_RUN/sense_read.log 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04, the owner's "Yes, keep building" after R378 (the first pound on the post). R378 measured the next blockers: within 150 u of
the post 73.5% of decisions were travel, because neither the goal head nor the frame embedding tells "beside the stake" from 500 u
away, while the progress sense does rise locally; and Terra's correct picks for the castle door and the painting (R377) went unused.
It resumes O9-trace2's replay, frontier (with Terra's picks), places, milestones, lives and final network.
