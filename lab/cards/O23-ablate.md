---
id: O23-ablate
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The policy's drift toward standing still without the planner copy (R437, far-travel P-still 0.218 to 0.419 in 15 live minutes) comes from the advantage weights copying executed actions - exp weights centred on the median average above 1, so the update also imitates what was executed, and executed play stands still far more than the policy (practice holds the stick still on 88 percent of its rows) - so offline from the start network on O23-trace3's play, re-centring the weights to mean zero stops the drift while dropping the imitation of pre-verified steps or the policy's imagination consistency does not
falsifier: on still_read's probe of O23-trace3's replay (start 0.218), the centred arm's far-travel policy P-still more than 0.02 above the start, or the base arm not drifting (then offline refits cannot test the live drift); a crash or non-finite update in any arm
primary: far-travel policy P(still) and stick entropy per arm against the start; beside them the goal head's P(still), updates per arm, and each arm's AWR and SIL losses
max_hours: 1
codex_budget_pct: 0
p_success: 0.45
stop: instrument failures only; the planned read is still_read after both rounds
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  D=/home/yezus/agent/runs/lab/O23-trace3/20261106-132729/learn
  C="--ckpt $S --resume-from $D --minutes 15 --ratio 0 --seed 761 --keep-min 20 --mem 1"
  ~/venvs/gpu/bin/python scripts/refit.py --run $LAB_RUN/base $C --learn-device cuda:0 > $LAB_RUN/base.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/refit.py --run $LAB_RUN/center $C --awr-center 1 --learn-device cuda:1 > $LAB_RUN/center.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/refit.py --run $LAB_RUN/nosil $C --sil 0 --learn-device cuda:0 > $LAB_RUN/nosil.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/refit.py --run $LAB_RUN/noimag $C --imag-pi 0 --learn-device cuda:1 > $LAB_RUN/noimag.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/still_read.py $D --nets $S $LAB_RUN/base/net.pt $LAB_RUN/center/net.pt $LAB_RUN/nosil/net.pt $LAB_RUN/noimag/net.pt --device cuda:0 > $LAB_RUN/still_read.json 2>&1
---

11-06 14:00. R437: with the planner copy off the policy collapsed toward standing still (entropy 1.49 to 0.95) and the
log-probability of executed actions on random rows fell 1.23 nats. Left on the policy: the advantage weights, the imitation of
the 3 s before Terra-verified steps, and the consistency of the policy on imagined states. One arm per suspect, two at a time
(each refit holds about 40 GB). The owner, 11-06: no long run until the odds of several different stars pass 50 percent.
