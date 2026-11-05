---
id: O15-on
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The complete system keeps learning from its own play with Terra teaching at fewer calls - v13's trunk shaping, the memory beyond the 25.6-s window, the goal build and Terra's checks cut to tries its own sense flags, 105 live minutes from the v13 refit on O13-train's state and saves - while Terra's calls per body-hour fall below 20 (O13-train 23.9)
falsifier: Read by post_read.py, check_read.py, window_read.py, one_surgery.py and top_read.py after 105 live minutes - a crash, NaN, no learner updates or no Terra labels; pounds on the post fewer than 4 per 30 minutes; LLM calls per body-hour at or above 20; the agent's own star estimate agreeing with the teacher's on fewer than 90 percent of body-ticks in the last hour; a verified step in more than 1 of every 10 audited screened tries; the Codex weekly meter rising more than 5 points. The learning verdict is O15-curve's
primary: LLM calls per body-hour and pounds per 30 minutes; beside them releases, stars, task agreement, the screened share and the steps among audited screened tries, the surgery's steps read, the policy's Z read on its own replay
max_hours: 2.5
codex_budget_pct: 5
p_success: 0.5
stop: instrument failures only; the planned read is the reads above after 105 live minutes, then O15-off, then O15-curve
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  NET=$(ls -d /home/yezus/agent/runs/lab/O14-refit/*/ | tail -1)v13/net.pt
  cp -r $B/saves/o8 $LAB_RUN/saves_for_off
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 105 --ckpt $NET --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 661 --check-rate 20 --screen 0.8 --audit 0.05 --sil-trunk 0.5 --inv-trunk 0.25 --mem 1 --task 1 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 30 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/top_read.py $LAB_RUN/learn --nets $NET $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/top_read.json 2>&1
---

11-05 evening. The complete system as built today: v12 (credit in the agent's own progress sense), v13 (self-imitation and inverse
dynamics shape the trunk), the goal build (each body's star enters the network; the agent learns to name it), Terra's audits cut
from 20 to 5 percent and checks only for tries whose own progress rose by 0.8 or more or whose event sense fired (O13-train's log:
about 25 percent fewer checks for 15 of 18 steps). The saves are the lineage in runs/core/saves/o8; a copy taken at launch is
O15-off's starting saves, so both arms start from the same game state.
