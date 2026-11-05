---
id: O15-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The complete system's exact training command runs end to end for 15 live minutes - v13's trunk shaping, the memory beyond the 25.6-s window (D055), the goal build (each body's star enters the network and the agent learns to name it) and Terra's checks cut to tries the agent's own sense flags - continued from the v13 refit on O13-train's state
falsifier: Read from learn.log, learn.jsonl and log.jsonl after 15 live minutes, and off.log after the 10-minute Terra-off arm - a crash or NaN in either arm; any Codex call in the off arm; no learner updates; no task rows in the learner or a task loss not below 0.5 nats by the end; the agent's own star estimate agreeing with the teacher's on fewer than half of the body-ticks in the last log row; no Terra labels; LLM calls per body-hour above 22 in the last 10 minutes; fewer than 400 env steps per second; fewer than 150 learner updates per minute with the memory on (O13-train 290); the memory's read-out still all zero at the end
primary: task_rows and the task loss in learn.jsonl, task.agree_with_teacher in log.jsonl, LLM calls per body-hour and the screened share; beside them every loss term, sil and inv, pounds
max_hours: 1
codex_budget_pct: 1
p_success: 0.7
stop: instrument failures only
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  NET=$(ls -d /home/yezus/agent/runs/lab/O14-refit/*/ | tail -1)v13/net.pt
  cp -r $B/saves/o8 $LAB_RUN/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 15 --ckpt $NET --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 651 --check-rate 20 --screen 0.8 --audit 0.05 --sil-trunk 0.5 --inv-trunk 0.25 --mem 1 --task 1 --archive 1 --saves $LAB_RUN/saves --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  cp -r $B/saves/o8 $LAB_RUN/saves_off
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/off --envs 32 --minutes 10 --ckpt $NET --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 651 --judge-every 0 --sil-trunk 0.5 --inv-trunk 0.25 --mem 1 --archive 1 --saves $LAB_RUN/saves_off > $LAB_RUN/off.log 2>&1
---

11-05 evening, after O14-refit. The trace of O15-on's exact command, on a copy of the saves so the lineage in runs/core/saves/o8
is untouched. The goal build (e3378eec) has never run in the play loop; this is its first run. Its star labels come from the
thinker's per-body milestones (Terra's rubric of five Bob-omb Battlefield stars); old replay rows carry no star.
