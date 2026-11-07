---
id: O37-read
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With a memory of past best lives in every batch, success-only policy updates and an entropy floor (O36-anchor's anchor_fix arm), 40 minutes of the agent's own play leave a frozen player at least as good as the start network and better on its route - where the same learner without the memory lost the route entirely (R453) - weights only, no LLM, real time, from power-on on new saves
falsifier: the anchor_fix network's castle reach per body-h more than 10 percent below the start network's, or its course reach per body-h not above the start network's; an instrument failure (a crash, mean late pads above 5 percent on either 4090 arm)
primary: castle and course reach per body-h and lives reaching 300 u per life, anchor_fix against start (both on 4090s); beside them post-top lives and lives with a pound per body-h, deaths, still share of executed pads, the anchor-only network on the PRO 5000 (secondary; late pads there were 6-7 percent in R451 and R452); contact sheets before any number is believed
max_hours: 1.2
codex_budget_pct: 0
p_success: 0.45
stop: instrument failures only; the planned read at 50 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  A=$(ls -d /home/yezus/agent/runs/lab/O36-anchor/*/ | tail -1)
  C="--frozen 1 --rt 1 --envs 32 --minutes 50 --seed 9181 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --device cuda:0 --gpus 0 $C --ckpt $S > $LAB_RUN/start.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/anchor_fix --device cuda:1 --gpus 1 $C --ckpt $A/anchor_fix/net.pt > $LAB_RUN/anchor_fix.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/anchor --device cuda:2 --gpus 2 $C --ckpt $A/anchor/net.pt > $LAB_RUN/anchor.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/start $LAB_RUN/anchor_fix $LAB_RUN/anchor > $LAB_RUN/frozen_read.txt 2>&1
  for r in start anchor_fix anchor; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 25 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-07 night, 0 Codex. A new seed (9181) so no arm repeats an earlier read; the start network is read beside the learned ones at
the same seed and time.
