---
id: O40-read
question: Q4
kind: instrument
diagnostic: oracle
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: O39-oracle's hypothesis read frozen. If the outcome sense is what blocks the precise act (rung B0), the network that learned for 90 minutes while a quarantined telemetry oracle told it every pound landing on the post pounds the post more in frozen play from power-on (weights only, no oracle, no LLM, real time) than the start network at the same seed and more than the control network that learned the same way without the oracle
falsifier: the oracle network's pound landings on the post per body-h at or below the start network's at seed 9191 (12 landings in 23.7 body-h, 0.51 per body-h, O38-trunk read_start); an instrument failure (a crash, mean late pads above 5 percent in either arm)
primary: pound landings on the post per body-h, oracle network against the start network (O38-trunk read_start, same seed and GPUs) and the control network; supported at 2x the start network's landings or more with castle and course reach within 25 percent of its; beside it pound lives, post-top lives, lives within 300 u of the post, stake-top episodes, ground pounds in the course, deaths, still share and late pads
max_hours: 1.0
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; the planned read at 45 minutes of frozen play
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  D=/home/yezus/agent/runs/lab/O39-oracle/20261107-032620
  O=/home/yezus/agent/runs/lab/O38-trunk/20261107-014614/read_start
  F="--frozen 1 --rt 1 --envs 32 --minutes 45 --seed 9191 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/read_oracle --device cuda:0 --gpus 0 $F --ckpt $D/oracle/net.pt > $LAB_RUN/read_oracle.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/read_control --device cuda:1 --gpus 1 $F --ckpt $D/control/net.pt > $LAB_RUN/read_control.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/read_oracle $LAB_RUN/read_control $O > $LAB_RUN/frozen_read.txt 2>&1
  for r in read_oracle read_control; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 20 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-07, 0 Codex. The frozen reads of O39-oracle's two networks (quarantined, D004), both on the 4090s at seed 9191 like
O38-trunk's read of the start network.
