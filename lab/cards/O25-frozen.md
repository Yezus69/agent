---
id: O25-frozen
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Two hours of learning from its own play (O25-learn) make the frozen agent better - with no LLM, real time, from power-on on new saves, O25-learn's end network reaches the Chain Chomp post's top in more lives per body-h than its start network - and the planner's ranking adds nothing over a uniform pick among the same candidates (start network, --kappa 1e6)
falsifier: the end arm's post-top lives per body-h not above the start arm's at one-sided p < 0.05 (quasi-Poisson, phi 1.7 from repeat reads); for the planner, the uniform arm's post-top lives per body-h below the start arm's at one-sided p < 0.05; an instrument failure - a crash, a hang, late pads above 5 percent
primary: post-top lives per body-h and 300-u lives per life (the reliable frozen metrics); beside them P(pound | top), pounds, stars, castle reach per life (retention), lives per body-h, still share, frame-to-pad latency
max_hours: 2
codex_budget_pct: 0
p_success: 0.25
stop: instrument failures only; the planned read is at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  E=$(ls -d /home/yezus/agent/runs/lab/O25-learn/*/ | tail -1)learn/net.pt
  C="--frozen 1 --rt 1 --envs 32 --minutes 100 --seed 9111 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --device cuda:0 --gpus 0 $C --ckpt $S > $LAB_RUN/start.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/end --device cuda:1 --gpus 1 $C --ckpt $E > $LAB_RUN/end.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/uniform --device cuda:2 --gpus 2 $C --ckpt $S --kappa 1e6 > $LAB_RUN/uniform.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/start $LAB_RUN/end $LAB_RUN/uniform > $LAB_RUN/frozen_read.txt 2>&1
  for r in start end uniform; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 30 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 afternoon. The first test since the O11 night of whether training improves frozen play (R432), on code that no longer
drifts toward standing still (R438). The third arm answers O23-plan's main question on the same seed at no extra time.
