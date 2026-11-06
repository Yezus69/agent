---
id: O25-learn
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With the drift's cause deleted (R438) the system learns from its own play alone - 110 live minutes from the start network resumed on O13-train, Terra off, no planner copy - without drifting toward standing still or collapsing its choices, and leaves a network that O25-frozen can test against the start in frozen play
falsifier: the policy's far-travel P(still) on still_read's probe more than 0.05 above the start, or its stick entropy more than 0.5 below; a crash, a hang or a non-finite update; frontier tries or own pay above 200 per minute in any minute after minute 3; LLM calls above 0; learner_replay.npz missing at the end or without t_end
primary: still_read start vs end; beside them pounds on the post, post-top episodes and lives reaching 300 u of the post per course body-h in the first and last 30 minutes (telemetry, evaluation only), the surgery's credit reads
max_hours: 2
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only; the planned read is at 110 live minutes, then O25-frozen
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  D=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  cp -r /home/yezus/agent/runs/core/saves/o8 $LAB_RUN/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 110 --ckpt $S --resume-from $D --keep-min 30 --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 751 --judge-every 0 --screen 0.8 --audit 0.05 --mem 1 --archive 1 --saves $LAB_RUN/saves > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/still_read.py $LAB_RUN/learn --nets $S $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/still_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 30 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-06 afternoon. The owner, 11-06 13:44: no long run until the odds of several different stars pass 50 percent. The first
evidence toward that is whether training makes the frozen agent better at all, which no run has done since the O11 night
(R432). Terra off, so the test costs no Codex and measures learning from the agent's own experience (H3); a copy of the o8
saves.
