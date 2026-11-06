---
id: O15-on
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The complete system keeps learning from its own play with Terra teaching at fewer calls - the memory beyond the 25.6-s window, the goal build and Terra's checks cut to tries its own sense flags, 100 live minutes from O13-train's end network, state and saves - while Terra's calls per body-hour fall below 20 (O13-train 23.9)
falsifier: Read by post_read.py, check_read.py, window_read.py, one_surgery.py and top_read.py after 100 live minutes - a crash, NaN, no learner updates or no Terra labels; pounds on the post fewer than 4 per 30 minutes; LLM calls per body-hour at or above 20; the agent's own star estimate agreeing with the teacher's on fewer than 90 percent of body-ticks in the last hour; a verified step in more than 1 of every 10 audited screened tries; the Codex weekly meter rising more than 5 points; own pay above 200 per minute in any minute after minute 3; the progress sense's median on the run's own rows at the end (surgery) outside -2 to 25. The learning verdict is O15-curve's
primary: LLM calls per body-hour and pounds per 30 minutes; beside them releases, stars, task agreement, the screened share and the steps among audited screened tries, the surgery's steps read, the policy's Z read on its own replay
max_hours: 2
codex_budget_pct: 5
p_success: 0.5
stop: instrument failures only; the planned read is the reads above after 100 live minutes, then O15-curve
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  NET=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn/net.pt
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 100 --ckpt $NET --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 661 --check-rate 20 --screen 0.8 --audit 0.05 --mem 1 --task 1 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 30 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/top_read.py $LAB_RUN/learn --nets $NET $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/top_read.json 2>&1
---

11-05 evening. The complete system as built today: v12 (credit in the agent's own progress sense), the memory (D055), star progression (D056: stars by canonical name, held stars per body left out of what Terra sees and never checked), the goal build (each body's star enters the network; the agent learns to name it), Terra's audits cut
from 20 to 5 percent and checks only for tries whose own progress rose by 0.8 or more or whose event sense fired (O13-train's log:
about 25 percent fewer checks for 15 of 18 steps). The saves are the lineage in runs/core/saves/o8; a copy taken at launch is
O15-off's starting saves, so both arms start from the same game state.

Amended before launch (R416): the imagination term that trained the progress sense toward its own real-state value is deleted
(in O15-off, without Terra, it drifted from about 1 to -13,000); the falsifier also reads own pay and the progress spread. The
Terra-off arm is O15-off2.
