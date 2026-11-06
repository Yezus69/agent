---
id: O23-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The core-learn system's exact long-run command runs end to end for 15 live minutes with Terra off - 32 bodies play from the start network with O18-dense's replay, reserve, vault and frontier resumed (old Terra pins dropped, every stored death at the full price), the learner updates on lambda returns and stores play-time values, the efference copy reaches the policy in play and planning, and the run ends by saving its replay with play-time values on its new rows
falsifier: a crash, a hang (no log row for 3 minutes) or a non-finite update; learn.jsonl with no vp_rows > 0 after minute 3, no kl_rows, or fewer than 1,000 updates; log.jsonl with no plans, no goals or attempts, or LLM calls above 0; learner_replay.npz missing at the end, or its vp field not finite on the rows written in this run; frozen-path behaviour broken (a body with no goal for 5 minutes while lit)
primary: instrument checks above; beside them the still share, stick entropy, castle and course reach per body-h, pounds and post-top lives (telemetry, evaluation only), and still_read.py's policy P(still) start vs end
max_hours: 1
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only; the planned read is at the end of the 15 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  D=/home/yezus/agent/runs/lab/O18-dense/20261106-042245/learn
  cp -r /home/yezus/agent/runs/core/saves/o8 $LAB_RUN/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 15 --ckpt $S --resume-from $D --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 731 --judge-every 0 --mem 1 --archive 1 --saves $LAB_RUN/saves > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/still_read.py $LAB_RUN/learn --nets $S $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/still_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 5 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-06 afternoon. The trace the charter requires before any long run of core-learn (protocol 3): the long run's own command with
Terra off, so it costs no Codex, on a copy of the o8 saves (9 bodies already hold 'Behind Chain Chomp's Gate') so the shared saves
are untouched. It runs after O23-refit, because both hold a 34 GB replay in memory. It checks the critical path only; no learning
claim is read from 15 minutes.
