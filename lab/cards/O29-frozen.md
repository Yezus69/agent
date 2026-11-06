---
id: O29-frozen
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Training with Terra as a gated teacher (O29-coach) makes the frozen agent better than the frontier fix alone - with no LLM, real time, from power-on on new saves, both arms on --front-fine 0.2 - O29-coach's end network lands more pounds on the post per body-h than the start network it began from
falsifier: the end arm's lives with a pound on the post per body-h not above the start arm's at one-sided p < 0.05 (quasi-Poisson, phi 2.5); an instrument failure (a crash, a hang, late pads above 5 percent on a 4090)
primary: lives with a pound on the post per body-h; beside them pound landings, seconds on the top and post-top lives per body-h, lives with 2 and 3 pounds, releases, stars, castle reach per life (retention), frame-to-pad latency
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned read is at 45 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=$(ls -d /home/yezus/agent/runs/lab/O26-dream2/*/ | tail -1)dream.pt
  E=$(ls -d /home/yezus/agent/runs/lab/O29-coach/*/ | tail -1)learn/net.pt
  C="--frozen 1 --rt 1 --envs 32 --minutes 45 --seed 9131 --archive 1 --front-fine 0.2 --q-go 0.19"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --device cuda:0 --gpus 0 $C --ckpt $S > $LAB_RUN/start.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/end --device cuda:1 --gpus 1 $C --ckpt $E > $LAB_RUN/end.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/start $LAB_RUN/end > $LAB_RUN/frozen_read.txt 2>&1
  for r in start end; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 evening. The frozen test of whether the gated teacher's training improved Mario beyond the frontier fix; the trained network
plays with no LLM at all. Both arms on 4090s.
