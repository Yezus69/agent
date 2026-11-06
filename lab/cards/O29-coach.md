---
id: O29-coach
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With the frontier's best places kept 1 s apart (--front-fine 0.2, R445 and O28-fine2 - the frozen start network stands on the post top about 5 times as long and pounds it about 10 times as often), Terra asked only for what the agent cannot yet sense (--ask-gate, checks at most 10 per minute) now has pounds on the top to verify, so 110 live minutes of training teach the agent's own senses and act values the pound - on the fixed held-out probe the progress sense, the critic or the act values start to tell the top from beside it - and Terra's calls per body-h fall as the agent's own event sense starts to catch the verified pounds
falsifier: fewer than 5 Terra-verified pounds by the 60-minute read, then the run is stopped; or at 110 minutes none of - progress AUC on top vs beside at least 0.60 (start 0.52), critic value on top minus beside at least 0.25 (start 0.07), act-value trigger on the top at least twice the rate beside on at least 30 probe moments; LLM calls per body-h not lower in the last 30 live minutes than in the first 30; a crash, NaN, no learner updates
primary: Terra-verified pounds, the gate's recall and calls per body-h per 30 minutes, probe_top.py at 30, 60 and 110 minutes; beside them seconds on the post top, pound landings and post-top lives per course body-h (telemetry, evaluation only), still_read, the surgery; then O29-frozen decides whether gameplay improved without any LLM
max_hours: 2
codex_budget_pct: 5
p_success: 0.35
stop: fewer than 5 verified pounds at 60 minutes, instrument failures; the meter cap (--judge-cap 82) ends Terra's calls, not the run
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=$(ls -d /home/yezus/agent/runs/lab/O26-dream2/*/ | tail -1)dream.pt
  D=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  cp -r /home/yezus/agent/runs/core/saves/o8 $LAB_RUN/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 110 --ckpt $S --resume-from $D --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 771 --front-fine 0.2 --check-rate 10 --ask-gate 1 --ask-min 0.05 --judge-review 8 --judge-every 600 --judge-zoom 1 --judge-cap 82 --q-go 0.19 --mem 1 --archive 1 --saves $LAB_RUN/saves --bar-from $D/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/probe_top.py --nets $S $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/probe_top.json 2>&1
  ~/venvs/gpu/bin/python scripts/still_read.py $LAB_RUN/learn --nets $S $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/still_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 30 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-06 evening, launched only if O28-fine2 confirms the frontier fix (its own falsifier passes). O27-coach (R444) had nothing to
teach: 21.5 s on the top in 28 body-h and no verified pound. Same command as O27-coach plus --front-fine 0.2 and a new seed.
