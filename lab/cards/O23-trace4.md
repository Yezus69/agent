---
id: O23-trace4
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With the policy's imagination consistency deleted (R438 - offline it drove far-travel P-still 0.218 to 0.469, and without it the policy moved to 0.076), the long run's exact command, Terra off, learns 15 live minutes from the start network resumed on O13-train without drifting toward standing still or collapsing its choices
falsifier: the policy's far-travel P(still) on still_read's probe more than 0.02 above the start, or its stick entropy more than 0.4 below the start (O23-trace3 0.218 to 0.419 and 1.49 to 0.95); a crash, a hang or a non-finite update; vp_rows not rising past minute 3; frontier tries above 200 per minute in any minute after minute 3; LLM calls above 0; learner_replay.npz missing at the end or without t_end
primary: still_read's far-travel P(still), P(Z) and stick entropy start vs end for the policy and the goal head; beside them the surgery's credit reads (executed-action log-probability at random rows and before verified steps), plan still picks, practice tries per minute, post-top episodes and pounds (telemetry, evaluation only)
max_hours: 1
codex_budget_pct: 0
p_success: 0.65
stop: instrument failures only; the planned read is at the end of the 15 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  D=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  cp -r /home/yezus/agent/runs/core/saves/o8 $LAB_RUN/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 15 --ckpt $S --resume-from $D --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 737 --judge-every 0 --screen 0.8 --audit 0.05 --mem 1 --archive 1 --saves $LAB_RUN/saves > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/still_read.py $LAB_RUN/learn --nets $S $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/still_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 5 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-06 14:25. O23-ablate (R438) found the drift's channel: the term that trained the policy head on imagined states toward its
own detached output on real states. Deleted with the re-centring switch; the planner copy stays off. Same command as O23-trace3
with a new seed.
