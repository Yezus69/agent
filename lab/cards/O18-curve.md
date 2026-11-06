---
id: O18-curve
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Terra's rate decides whether 100 minutes of training from the chain's start make a better or worse player - frozen, with no LLM, from power-on on new saves in real time, the end of O18-dense (O15-on's Terra rates) pounds the Chain Chomp's post more per body-hour than the start (O15-on at 45 minutes), and the end of O16-1 (the same start and code at a third of Terra's rate) less
falsifier: Read after 100 live minutes per arm by frozen_read.py and post_read.py (telemetry for evaluation only) - pound landings on the post per body-hour in the dense arm not above the start arm's (one-sided Poisson rate test, p < 0.05); or an instrument failure - late pads at or above 5% of body-ticks over the read after its first two minutes, a crash, missing telemetry
primary: pound landings on the post per body-hour of real-time play, the dense arm against the start arm (telemetry, evaluation only); beside them the sparse arm, stars and releases per arm, and every stage from castle reach to the post top
max_hours: 2
codex_budget_pct: 0
p_success: 0.25
stop: instrument failures only; the planned read is frozen_read.py and post_read.py after 100 live minutes per arm, then contact sheets of the lives that release the Chomp or take a star
arms:
  - name: dense
    what: the latest O18-dense learn/net.pt, 32 bodies, cuda:0, games on GPU 0
  - name: start
    what: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt (the start of O16-1 and O18-dense), 32 bodies, cuda:1, GPU 1
  - name: sparse
    what: runs/lab/O16-1/20261105-203008/learn/net.pt (end of link 1, Terra at a third of the rate), 32 bodies, cuda:2, GPU 2
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  E=$(ls -d /home/yezus/agent/runs/lab/O18-dense/*/learn | tail -1)
  C="--frozen 1 --rt 1 --envs 32 --minutes 100 --seed 9106 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/dense --ckpt $E/net.pt --device cuda:0 --gpus 0 $C > $LAB_RUN/dense.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --ckpt /home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt --device cuda:1 --gpus 1 $C > $LAB_RUN/start.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/sparse --ckpt /home/yezus/agent/runs/lab/O16-1/20261105-203008/learn/net.pt --device cuda:2 --gpus 2 $C > $LAB_RUN/sparse.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/dense $LAB_RUN/sparse $LAB_RUN/start > $LAB_RUN/frozen_read.txt 2>&1
  for r in dense start sparse; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 30 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 04:40, after R424 (O17-curve2): frozen with no LLM the chain's start pounded the post 16 times in 52 body-h and took a star,
link 2's end 5, link 4's end 2 - every stage fell, castle reach 22.2 -> 8.7 per body-h. This read tells whether Terra's rate is
the cause. H7 (D054): every claim of skill is read from frozen weights, from power-on, no LLM, nothing carried over from training
that holds an LLM's labels; new saves, so every body starts with no star; a new seed (9106) for all arms. frozen_read.py tests its
first arm (dense) against its last (start). The start arm on GPU 1 here (it ran on GPU 2 in R424 with 2.6% late pads).
