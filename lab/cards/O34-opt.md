---
id: O34-opt
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The agent is passive because its planner reads each candidate by the worse of its two imagined futures (pessimism), so the least uncertain choice - standing still - wins wherever imagination is unsure, and its learner then copies that (R450); reading the two imaginations by their mean or by the better one (optimism about what it has not tried) makes the frozen agent, same weights, try more - stand still less and reach the stake top more often - without losing its route (castle and course reach), most of all with the imagination that follows presses (R449)
falsifier: neither optimistic cf arm (opt 0, opt 1) has post-top lives per body-h above O33-read's cf arm (same weights, same seed, opt -1), and neither has lives reaching 300 u per life above it; or an optimistic arm's castle reach per body-h more than 10 percent below O33-read's start arm; an instrument failure (a crash, late pads above 5 percent)
primary: post-top lives per body-h and lives reaching 300 u per life against O33-read's arms at the same seed; beside them the still share of executed pads, lives with a pound on the post per body-h, deaths per body-h, castle and course reach per body-h, frame-to-pad latency; contact sheets before any number is believed
max_hours: 1.2
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; the planned read at 50 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  O=/home/yezus/agent/runs/lab/O31-cf/20261106-205043
  C="--frozen 1 --rt 1 --envs 32 --minutes 50 --seed 9161 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/cf_mean --device cuda:0 --gpus 0 $C --ckpt $O/cf/net.pt --opt 0 > $LAB_RUN/cf_mean.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/cf_opt --device cuda:1 --gpus 1 $C --ckpt $O/cf/net.pt --opt 1 > $LAB_RUN/cf_opt.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start_opt --device cuda:2 --gpus 2 $C --ckpt $S --opt 1 > $LAB_RUN/start_opt.log 2>&1 &
  wait
  P=$(ls -d /home/yezus/agent/runs/lab/O33-read/*/ | tail -1)
  ~/venvs/gpu/bin/python scripts/frozen_read.py $P/start $P/cf $LAB_RUN/cf_mean $LAB_RUN/cf_opt $LAB_RUN/start_opt > $LAB_RUN/frozen_read.txt 2>&1
  for r in cf_mean cf_opt start_opt; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 25 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 night, 0 Codex. Same seed and settings as O33-read, which supplies the pessimistic arms (start and cf with --opt -1, the old
rule). Only the planner's reading of its two imaginations changes; the weights are R449's networks.
