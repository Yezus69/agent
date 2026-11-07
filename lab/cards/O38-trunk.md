---
id: O38-trunk
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The live learner destroys the agent's route (R455, castle reach 19.6 -> 3.1 per body-h after 40 minutes) because training rewrites the shared trunk every head reads - after 40 minutes its state for the same moments had cosine 0.69 with the start network's and a difference larger than the state itself, its weights 10 percent changed in norm - so the policy, senses, goal head and planner lose their meaning together; with the trunk frozen and only the heads learning (same memory, success-only updates and entropy floor as O36-anchor's anchor_fix) the frozen player keeps its route
falsifier: the frozen-trunk network's castle reach per body-h, read frozen in real time from power-on, more than 25 percent below the start network's read beside it, or its course reach more than 25 percent below; an instrument failure (a crash, a non-finite loss, under 1 update per second, mean late pads above 5 percent in either frozen arm)
primary: castle and course reach per body-h, frozen-trunk network against the start network, both on 4090s at the same seed; beside them lives within 300 u of the post per life, post-top lives, deaths and still share; during learning the share of body-ticks in the course by quarter and still_read's probe (diagnostics)
max_hours: 1.9
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only; the planned reads at 40 live minutes of learning and 45 of frozen play
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  M=/home/yezus/agent/runs/lab/O27-coach/20261106-162027/learn/reserve.npz
  H="pi.,eff.,v.,rew.,dead.,pain.,prog.,sense.,adv.,ev.,place.,q.,cf.,goal.,gn.,dyn.,dyn2.,dec.,inv."
  C="--envs 32 --minutes 40 --ckpt $S --keep-min 20 --device cuda:2 --gpus 2 --seed 771 --judge-every 0 --mem 1 --archive 1 --cap 900000 --vault 50000 --reserve 200000 --reserve-from $M --reserve-share 0.5"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/heads $C --learn-device cuda:0 --awr-pos 1 --ent-floor 1.2 --train-only $H > $LAB_RUN/heads.log 2>&1
  ~/venvs/gpu/bin/python scripts/still_read.py $LAB_RUN/heads --nets $S $LAB_RUN/heads/net.pt --device cuda:0 > $LAB_RUN/still_read.json 2>&1
  F="--frozen 1 --rt 1 --envs 32 --minutes 45 --seed 9191 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/read_start --device cuda:0 --gpus 0 $F --ckpt $S > $LAB_RUN/read_start.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/read_heads --device cuda:1 --gpus 1 $F --ckpt $LAB_RUN/heads/net.pt > $LAB_RUN/read_heads.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/read_start $LAB_RUN/read_heads > $LAB_RUN/frozen_read.txt 2>&1
  for r in read_start read_heads; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 20 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-07 02:00, 0 Codex. One learning arm (the configuration that lost the route in R455, with the trunk frozen: encoder,
input layers, transformer blocks, final norm and memory stay the start network's), then a frozen real-time read of it beside the
start network at a new seed, both on the 4090s.
