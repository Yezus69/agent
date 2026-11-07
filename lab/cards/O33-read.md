---
id: O33-read
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: An imagination that follows the agent's presses (R449's counterfactual refit, the start network with only its dynamics retrained by counterfactual contrast) makes the frozen agent, same trunk, heads, policy and procedure, plan better - it stands still less (its planner picked still 0.22 of the time against 0.52 with the plain refit's imagination in O32-learn's first minute) and reaches the stake top more often than with the start network's imagination or the plain refit's - weights only, no LLM, real time, from power-on on new saves
falsifier: the cf arm's post-top lives per body-h not above both the start and base arms', and its lives reaching 300 u of the post per life not above both; or its castle reach per body-h more than 10 percent below the start arm's (retention); an instrument failure (a crash, late pads above 5 percent)
primary: post-top lives per body-h and lives reaching 300 u per life; beside them the still share of executed pads and the planner's still picks per minute, lives with a pound on the post per body-h, pound landings, releases, stars, castle and course reach per body-h, deaths, frame-to-pad latency; contact sheets from the archive before any number is believed
max_hours: 1.2
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned read at 50 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  O=/home/yezus/agent/runs/lab/O31-cf/20261106-205043
  C="--frozen 1 --rt 1 --envs 32 --minutes 50 --seed 9161 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --device cuda:0 --gpus 0 $C --ckpt $S > $LAB_RUN/start.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/base --device cuda:1 --gpus 1 $C --ckpt $O/base/net.pt > $LAB_RUN/base.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/cf --device cuda:2 --gpus 2 $C --ckpt $O/cf/net.pt > $LAB_RUN/cf.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/start $LAB_RUN/base $LAB_RUN/cf > $LAB_RUN/frozen_read.txt 2>&1
  for r in start base cf; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 25 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 night, 0 Codex. Three arms at once, one per GPU, same seed and settings; the three networks share every weight except the
imagination's (dyn, dyn2), so any difference in play comes from what the planner imagines. Replaces the earlier O33 draft that
would have read O32-learn's arms: both drifted toward standing still on fresh replays (learn by practice in imagination, control by
imitating its planner's picks) and were stopped at 7 and 12 minutes.
