---
id: O13-train
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With v12 the night's kind of training now leaves its successes in the weights and needs Terra less - 105 live minutes of the full system (Terra on, learning on) continued from the v12 refit (R410 - 24 frozen pounds and a star), with every step Terra verifies ranking the agent's own progress sense and tries the agent itself sees as nothing screened from Terra, end in a network whose own progress sense rises across the new steps, while play keeps the night's pound rate and Terra's calls per body-hour fall below last night's 24-25
falsifier: Read by post_read.py, check_read.py and one_surgery.py (steps read) after 105 live minutes - a crash, a NaN, no learner updates, no dreamer output, no Terra labels; pounds on the post fewer than 4 per 30 minutes; the end network's progress rise across this run's verified steps below 1.0; LLM calls per body-hour at or above 20 (O11-5 25.0, O11-6 24.3); a verified step in more than 1 of every 10 audited screened tries (screening missing steps); the Codex weekly meter rising more than 5 points
primary: LLM calls per body-hour and the steps read of the end network on this run's verified steps (progress rise across them, share preferring the executed press); beside them pounds per 30 minutes, releases, stars, the screened share of tries and the steps found among audited screened tries
max_hours: 2
codex_budget_pct: 5
p_success: 0.5
stop: instrument failures only; the planned read is post_read.py, check_read.py, window_read.py and the surgery after 105 live minutes, then a frozen read of the end network (no LLM)
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O11-6/20261105-060124/learn
  NET=/home/yezus/agent/runs/lab/O13-refit/20261105-100029/v12/net.pt
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 105 --ckpt $NET --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 641 --check-rate 20 --screen 0.5 --audit 0.2 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 30 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-05 afternoon, after O13-frozen. v12 defaults are on (--step-w 1, --event-starts 1). The state is O11-6's (replay, reserve,
vault, frontier, places, notes, saves o8); the weights are the v12 refit's (R409). Terra teaches as last night; every checked try
logs how far the agent's own progress sense rose across it. Screening at 0.5 (calibrated on O11-6's 940 checked tries with the
v12 refit - median rise 1.89 for the 12 steps, 0.60 for other-star events, 0.18 for nothing; 0.5 screens 58% and keeps all 12
steps, in sample) skips tries whose event sense never fired and whose rise stayed below 0.5, except a 20% audit. Last night
15,199 checks found 96 steps. The frozen read after it decides whether the new successes reached the weights.
