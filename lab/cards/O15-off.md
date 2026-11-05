---
id: O15-off
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Without Terra - no checks, ratings, advice, picks or star labels, zero Codex - the same system from the same weights, state and saves still learns from its own senses alone (its progress sense, event sense, deaths and counters), so O15-curve can say what Terra's calls buy
falsifier: Read by post_read.py, window_read.py, one_surgery.py and top_read.py after 105 live minutes - a crash, NaN or no learner updates; any Codex call; pounds on the post fewer than 2 per 30 minutes. The learning verdict is O15-curve's
primary: pounds per 30 minutes, releases and stars with no LLM in training; beside them the surgery and the policy's Z read on its own replay
max_hours: 2.5
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only; the planned read is the reads above after 105 live minutes, then O15-curve
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  TR=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  NET=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn/net.pt
  cp -r /home/yezus/agent/runs/core/saves/o8 $LAB_RUN/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 105 --ckpt $NET --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 661 --judge-every 0 --mem 1 --archive 1 --saves $LAB_RUN/saves > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 30 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/top_read.py $LAB_RUN/learn --nets $NET $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/top_read.json 2>&1
---

11-05 evening, run before O15-on while the owner decides the next build (it spends no Codex). The thinker-off arm H7 asks for: the same command as O15-on without Terra (--judge-every 0 starts no
thinker and no Codex client) and without the goal build's teacher (no star labels, so --task stays 0). Same seed, starting
weights and state; its saves are a copy of runs/core/saves/o8 taken at launch, and no run touches o8 before O15-on starts from it.
