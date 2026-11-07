---
id: O34-opt
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The agent is passive because its planner reads each candidate by the worse of its two imagined futures (pessimism), so the least uncertain choice - standing still - wins wherever imagination is unsure, and its learner then copies that (R450); reading the two imaginations by the better one (optimism about what it has not tried) makes the frozen agent, same weights (R449's counterfactual network), try more - reach the stake top and pound more often - without losing its route
falsifier: the optimistic arm (cuda 1, --opt 1) has post-top lives per body-h not above the pessimistic arm's (cuda 0, --opt -1, the old rule) and lives with a pound per body-h not above it; or its castle reach per body-h more than 10 percent below the pessimistic arm's; an instrument failure (a crash, mean late pads above 5 percent in either 4090 arm)
primary: post-top lives and lives with a pound on the post per body-h, optimistic against pessimistic, both on 4090s; beside them lives reaching 300 u per life, still share of executed pads, deaths, castle and course reach per body-h, frame-to-pad latency; the mean-reading arm on the PRO 5000 is secondary (late pads there were 6.3 percent in R451); contact sheets before any number is believed
max_hours: 1.2
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; the planned read at 50 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  O=/home/yezus/agent/runs/lab/O31-cf/20261106-205043
  C="--frozen 1 --rt 1 --envs 32 --minutes 50 --seed 9161 --archive 1 --ckpt $O/cf/net.pt"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/pess --device cuda:0 --gpus 0 $C --opt -1 > $LAB_RUN/pess.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/opt --device cuda:1 --gpus 1 $C --opt 1 > $LAB_RUN/opt.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/mean --device cuda:2 --gpus 2 $C --opt 0 > $LAB_RUN/mean.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/pess $LAB_RUN/opt $LAB_RUN/mean > $LAB_RUN/frozen_read.txt 2>&1
  for r in pess opt mean; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 25 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 night, 0 Codex. Same weights in every arm (R449's counterfactual network); only the planner's reading of its two
imaginations changes. The pessimistic arm repeats O33-read's cf arm on a 4090 at the same seed, so it also shows how much the
PRO 5000's late pads cost there.
