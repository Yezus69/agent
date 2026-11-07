---
id: O33-read
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: 75 live minutes of the agent's own play with counterfactual imagination and practice in imagination (O32-learn's learn arm) make a better frozen player than the same minutes without them (its control arm) and than the start network - weights only, no LLM, real time, from power-on on new saves
falsifier: the learn network's post-top lives per body-h not above both the control's and the start network's, and its lives reaching 300 u of the post per life not above both; or its castle reach per body-h more than 10 percent below the start network's (retention); an instrument failure (a crash, late pads above 5 percent)
primary: post-top lives per body-h and lives reaching 300 u per life; beside them lives with a pound on the post per body-h, pound landings, releases, stars, castle and course reach per body-h, deaths, frame-to-pad latency; contact sheets from the archive before any number is believed
max_hours: 1.2
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned read at 50 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  L=$(ls -d /home/yezus/agent/runs/lab/O32-learn/*/ | tail -1)
  C="--frozen 1 --rt 1 --envs 32 --minutes 50 --seed 9161 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --device cuda:0 --gpus 0 $C --ckpt $S > $LAB_RUN/start.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control --device cuda:1 --gpus 1 $C --ckpt $L/control/net.pt > $LAB_RUN/control.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --device cuda:2 --gpus 2 $C --ckpt $L/learn/net.pt > $LAB_RUN/learn.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/start $LAB_RUN/control $LAB_RUN/learn > $LAB_RUN/frozen_read.txt 2>&1
  for r in start control learn; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 25 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 night, 0 Codex. Three arms at once, one per GPU, same seed and settings; only the weights differ.
