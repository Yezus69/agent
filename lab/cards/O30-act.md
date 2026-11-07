---
id: O30-act
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: On the post top the move that works (A then Z, or A+Z, 58-68 percent) is the one Terra's distilled advice proposes, but since 2efae246 practice samples half its moves uniformly over about 20 codes while the act values are near zero, diluting it; picking practice moves by the advice head alone (--q-mix 1.0) lets the same frozen start network, with no LLM, real time, from power-on on new saves, convert more of its post-top lives into pounds than the half-uniform picker
falsifier: lives with a pound on the post per post-top life in the q-mix 1.0 arm not above the q-mix 0.5 arm's (both with --front-fine 0.2), or its lives with a pound per body-h not above; an instrument failure (a crash, a hang, late pads above 5 percent on a 4090)
primary: lives with a pound on the post per post-top life and per body-h; beside them pound landings, lives with 2 and 3 pounds, releases, stars, post-top lives and seconds on the top per body-h, castle reach per life (retention), frame-to-pad latency
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.4
stop: instrument failures only; the planned read is at 45 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  C="--frozen 1 --rt 1 --envs 32 --minutes 45 --seed 9141 --archive 1 --ckpt $S --front-fine 0.2"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/mix05 --device cuda:0 --gpus 0 $C --q-mix 0.5 > $LAB_RUN/mix05.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/mix10 --device cuda:1 --gpus 1 $C --q-mix 1.0 > $LAB_RUN/mix10.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/mix05 $LAB_RUN/mix10 > $LAB_RUN/frozen_read.txt 2>&1
  for r in mix05 mix10; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 evening, 0 Codex. R446: time on the top is about 1 s per body-h whatever the frontier's grain, and post-top lives are
1.4-2.2 per body-h, so the conversion on the top is the lever (the counterfactual in runs/lab/deep-2026-11-06: the working
sequence at the first decision on the top gives about 4-5 times the releases). Both arms on 4090s; the PRO 5000 is left free.
