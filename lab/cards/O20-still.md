---
id: O20-still
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The planner's stand-still candidates make frozen play passive - the start network (O15-on at 45 minutes), frozen with no LLM in real time on new saves at R426's seed, reaches the castle more often per body-hour with them off (--still 0 --still-travel 0) than with them on (the defaults, 0.25 in practice and 0.1 in travel), run at the same time; the dense end (O18-dense, the more passive network) gains at least as much against its own R426 arm
falsifier: Read after 100 live minutes per arm by frozen_read.py and post_read.py (telemetry for evaluation only) - lives reaching the castle per body-hour with the candidates off not above on, for the start network (one-sided Poisson rate test, p < 0.05, frozen_read's first arm against its last); or an instrument failure - late pads at or above 5% of body-ticks over the read, a crash, missing telemetry
primary: lives reaching the castle per body-hour of real-time play, the start network with the stand-still candidates off against on (telemetry, evaluation only); beside them pounds on the post, every later stage, the still share and deaths per arm, and the dense end off against R426's dense arm (12 pounds, castle 15.6 per body-h)
max_hours: 2
codex_budget_pct: 0
p_success: 0.45
stop: instrument failures only; the planned read is frozen_read.py and post_read.py after 100 live minutes per arm, then contact sheets of any release or star
arms:
  - name: start-off
    what: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt with --still 0 --still-travel 0, 32 bodies, cuda:0, games on GPU 0
  - name: start-on
    what: the same network with the defaults (the concurrent control; a replicate of R426's start arm), cuda:1, games on GPU 1
  - name: dense-off
    what: runs/lab/O18-dense/20261106-042245/learn/net.pt with --still 0 --still-travel 0, cuda:2, games on GPU 2
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  D=/home/yezus/agent/runs/lab/O18-dense/20261106-042245/learn/net.pt
  C="--frozen 1 --rt 1 --envs 32 --minutes 100 --seed 9106 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start_off --ckpt $S --device cuda:0 --gpus 0 $C --still 0 --still-travel 0 > $LAB_RUN/start_off.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start_on --ckpt $S --device cuda:1 --gpus 1 $C > $LAB_RUN/start_on.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/dense_off --ckpt $D --device cuda:2 --gpus 2 $C --still 0 --still-travel 0 > $LAB_RUN/dense_off.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/start_off $LAB_RUN/dense_off $LAB_RUN/start_on > $LAB_RUN/frozen_read.txt 2>&1
  for r in start_off start_on dense_off; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 30 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 08:15, the owner: "Yes, run it" (the 0-Codex test proposed in docs/STATE.md after R426/R427). The morning findings
(runs/lab/O18-dense/20261106-042245/diag/FINDINGS.txt items 7-9) name a candidate mechanism for the night's passive players. As
the death head and critic sharpen, imagination stops preferring movement over standing still (score gap 0.18 -> 0.05). The
planner's stand-still candidates then win, and imitation distils them into the policy. This read tests the play-time half
without any training: H7 holds, since the weights are frozen, no LLM plays, and the planner is part of the agent.

Removing the candidates also removes their protection. Some still picks may avoid deaths near the Chomp, so deaths and pounds
per arm are read beside the primary. Practice moves that Terra's prior marks as still (STILLBIT schedules) keep their own still
stick; only the planner's extra calm candidates go. The start-on arm replicates R426's start arm at the same seed. Its
difference from R426 (14 pounds, castle 20.4 per body-h) is the test-retest noise for this read.
