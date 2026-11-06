---
id: O23-trace2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The long run's exact command, with every fix after O23-trace and Terra off, runs 15 live minutes from the start network resumed on O13-train's replay, reserve, vault and lives - the learner updates on lambda returns with play-time values, planner copies come only from new rows, 0-star bodies keep their seeded pay reference so frontier tries stay near the frozen rate (O23-trace's thin reference made 327 per minute), holders build their own, and the run ends by saving its replay with t_end
falsifier: a crash, a hang, or a non-finite update; vp_rows not rising past minute 3; frontier tries above 200 per minute in any minute after minute 3; LLM calls above 0; learner_replay.npz missing at the end or without t_end
primary: the instrument checks above; beside them still share, plan still picks, practice tries and goals per minute, lost restarts, castle and course reach (telemetry, evaluation only), and still_read.py's far-travel P(still) start vs end
max_hours: 1
codex_budget_pct: 0
p_success: 0.7
stop: instrument failures only; the planned read is at the end of the 15 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  D=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  cp -r /home/yezus/agent/runs/core/saves/o8 $LAB_RUN/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 15 --ckpt $S --resume-from $D --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 733 --judge-every 0 --screen 0.8 --audit 0.05 --mem 1 --archive 1 --saves $LAB_RUN/saves > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/still_read.py $LAB_RUN/learn --nets $S $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/still_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 5 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-06 13:10. O23-trace found practice tries at 327 per minute because the 0-star pay reference switched to the run's own first
lives; fixed with every other open item in 74fbc8a8. This is the long run's own command with Terra off, resumed from O13-train,
whose stored play is far less passive than O18-dense's (executed far-travel still 0.371 vs 0.484). Copy of the o8 saves: 9 bodies
hold the star.
