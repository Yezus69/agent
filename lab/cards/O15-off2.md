---
id: O15-off2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With the progress sense anchored only by Terra's old ratings and verified steps (R416's fix), without Terra - no checks, ratings, advice, picks or star labels, zero Codex - the same system from the same weights, state and saves keeps a sane progress sense and own pay for all 100 minutes and still learns from its own senses alone (its progress sense, event sense, deaths and counters), so O15-curve can say what Terra's calls buy
falsifier: Read by post_read.py, window_read.py, one_surgery.py and top_read.py after 100 live minutes - a crash, NaN or no learner updates; any Codex call; pounds on the post fewer than 2 per 30 minutes; own pay above 200 per minute in any minute after minute 3 (O15-off - 6 to 65 before its drift, up to 24,487 after); the progress sense's median on the run's own rows at the end (surgery) outside -2 to 25 (O15-off - -13,200); the stick held still on more than 60 percent of ticks in any minute (O15-off - 93 percent). The learning verdict is O15-curve's
primary: own pay per minute and the progress spread across the run, pounds per 30 minutes, releases and stars with no LLM in training; beside them the surgery and the policy's Z read on its own replay
max_hours: 2
codex_budget_pct: 0
p_success: 0.7
stop: instrument failures only; the planned read is the reads above after 100 live minutes, then O15-curve
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  TR=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  NET=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn/net.pt
  cp -r /home/yezus/agent/runs/core/saves/o8 $LAB_RUN/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 100 --ckpt $NET --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 661 --judge-every 0 --mem 1 --archive 1 --saves $LAB_RUN/saves > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 30 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/top_read.py $LAB_RUN/learn --nets $NET $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/top_read.json 2>&1
---

11-05 night. O15-off re-run after R416 (BR): there the progress sense drifted once the 47-minute replay held no Terra-rated
moment of current play (from about minute 45), because one imagination term trained it toward its own real-state value; that
term is deleted (a4c6af6c). Same command, seed, weights, state and saves source as O15-off (a copy of runs/core/saves/o8 taken at
launch, before O15-on touches o8); the drift checks are in the falsifier. It runs after O15-trace2 and before O15-on, because it
spends no Codex and says whether the fix holds where the old code broke before Terra's calls are spent on O15-on.
