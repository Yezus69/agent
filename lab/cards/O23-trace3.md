---
id: O23-trace3
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With the planner copy off (--kl 0, now the default) the long run's exact command no longer drifts toward standing still - in 15 live minutes from the start network resumed on O13-train, Terra off, the policy's far-travel P(still) on still_read's fixed probe stays within 0.02 of the start, because the copy was the drift's channel - on O23-trace's own rows the planner's targets held still 0.345 on far travel against the start policy's 0.254 (higher on 79 percent of rows) and the end policy matched them at 0.334, while realised advantages did not favour still (mean 0.0045 still vs 0.0071 moving, P(A>=0) 0.556 vs 0.555)
falsifier: pi far-travel P(still) end minus start above +0.02 on still_read's probe (O23-trace +0.065 with the copy on); a crash, a hang or a non-finite update; vp_rows not rising past minute 3; frontier tries above 200 per minute in any minute after minute 3; LLM calls above 0; learner_replay.npz missing at the end or without t_end
primary: still_read's far-travel P(still) start vs end for the policy and the goal head; beside them the policy's pull by loss, plan still picks, still share, practice tries per minute, post-top episodes and pounds (telemetry, evaluation only)
max_hours: 1
codex_budget_pct: 0
p_success: 0.65
stop: instrument failures only; the planned read is at the end of the 15 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  D=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  cp -r /home/yezus/agent/runs/core/saves/o8 $LAB_RUN/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 15 --ckpt $S --resume-from $D --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 735 --judge-every 0 --screen 0.8 --audit 0.05 --mem 1 --archive 1 --saves $LAB_RUN/saves > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/still_read.py $LAB_RUN/learn --nets $S $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/still_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 5 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-06 13:30. O23-trace (R434) found the policy drifting toward standing still with the planner copy carrying 7.01 of its pull
against 0.39 for the advantage. Its own rows show the copy is the channel: the targets lean still on far travel, real outcomes do
not. This is O23-trace2's command with the copy off and a new seed. It runs before O23-plan, which reads the start network frozen
and does not depend on this change.
