---
id: O39-oracle
question: Q4
kind: instrument
diagnostic: oracle
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With the trunk frozen the learner keeps its route (R456) but unlearns the pound, because nothing it is paid for values the pound (own pay 0.31 vs 0.20 for standing on the post, deep diagnosis 11-06) and its memory held only 27 verified-step rows to imitate. If the outcome sense is what blocks the precise act (rung B0), then telling the same learner every pound landing on the post - a quarantined telemetry oracle that pays 3.0, the size of Terra's check pay, labels the landing a verified step for self-imitation and keeps the 30 s before it in the success store - makes a frozen player that pounds the post more than the start network and more than the same learner without the oracle
falsifier: the oracle network's pound landings on the post per body-h, read frozen in real time from power-on with no oracle and no LLM, at or below the start network's at the same seed (12 landings in 23.7 body-h, 0.51 per body-h, O38-trunk read_start) - then even a perfect outcome sense does not teach this learner the pound in 90 minutes of its own play and the learner or the exposure blocks, not the sense; an instrument failure (a crash, a non-finite loss, under 1 update per second, the oracle firing fewer than 10 times during learning, mean late pads above 5 percent in either frozen arm)
primary: pound landings on the post per body-h in frozen real-time play from power-on at seed 9191, oracle network against the start network (O38-trunk read_start, same seed and GPUs) and against the control network (same learner and seed, no oracle); supported at 2x the start network's landings or more with castle and course reach within 25 percent of the start network's; beside it pound lives, post-top lives, lives within 300 u of the post, stake-top episodes, ground pounds in the course, deaths and still share; during learning the oracle's firings and stake-top episodes by quarter and still_read's probe (diagnostics)
max_hours: 2.8
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; the planned reads at 90 live minutes of learning and 45 of frozen play
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  M=/home/yezus/agent/runs/lab/O27-coach/20261106-162027/learn/reserve.npz
  O=/home/yezus/agent/runs/lab/O38-trunk/20261107-014614/read_start
  H="pi.,eff.,v.,rew.,dead.,pain.,prog.,sense.,adv.,ev.,place.,q.,cf.,goal.,gn.,dyn.,dyn2.,dec.,inv."
  C="--envs 32 --minutes 90 --ckpt $S --keep-min 20 --device cuda:2 --gpus 2 --seed 771 --judge-every 0 --mem 1 --archive 1 --cap 900000 --vault 50000 --reserve 200000 --reserve-from $M --reserve-share 0.5 --awr-pos 1 --ent-floor 1.2 --train-only $H"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/oracle $C --learn-device cuda:0 --oracle-pound 3.0 > $LAB_RUN/oracle.log 2>&1 &
  sleep 30
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control $C --learn-device cuda:1 > $LAB_RUN/control.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/still_read.py $LAB_RUN/oracle --nets $S $LAB_RUN/oracle/net.pt $LAB_RUN/control/net.pt --device cuda:0 > $LAB_RUN/still_read.json 2>&1
  F="--frozen 1 --rt 1 --envs 32 --minutes 45 --seed 9191 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/read_oracle --device cuda:0 --gpus 0 $F --ckpt $LAB_RUN/oracle/net.pt > $LAB_RUN/read_oracle.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/read_control --device cuda:1 --gpus 1 $F --ckpt $LAB_RUN/control/net.pt > $LAB_RUN/read_control.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/read_oracle $LAB_RUN/read_control $O > $LAB_RUN/frozen_read.txt 2>&1
  for r in oracle control read_oracle read_control; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 20 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-07 04:30, 0 Codex. Rung B0 for the pound, asked for the first time of a learner that keeps its route (R456). Two learning
arms in parallel from the start network with the trunk frozen and O38-trunk's settings (memory of past best lives, success-only
updates, entropy floor), 90 minutes, same seed: the oracle arm is told every pound landing on the post by telemetry; the control is
not. Then both networks are read frozen, weights only, no oracle, no LLM, beside O38-trunk's read of the start network at the same
seed. Quarantined (D004): the oracle network and its stores are never a parent, baseline or input; the answer is only which part
blocks the precise act - the sense (build a self-sensed outcome next) or the learner and its exposure (fix those first).
