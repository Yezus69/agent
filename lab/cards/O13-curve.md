---
id: O13-curve
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The agent gets better at the Chain Chomp's post from its own play once credit lands in its own senses - frozen, with no LLM, from power-on on new saves in real time and with its own pay reaching its practice, the network at the end of O13-train (17 hours of its own play after the start of last night, the last two with v12) pounds the post more per body-hour than the network that started last night, with last night's final network between them
falsifier: Read after 100 live minutes per arm by frozen_read.py and post_read.py (telemetry for evaluation only) - pound landings on the post per body-hour in the O13-train arm not above the start arm's (one-sided Poisson rate test, p < 0.05); or an instrument failure - late pads at or above 5% of body-ticks over the read after its first two minutes, a crash, missing telemetry
primary: pound landings on the post per body-hour of real-time play, O13-train's end network against last night's start network (telemetry, evaluation only)
max_hours: 2
codex_budget_pct: 0
p_success: 0.55
stop: instrument failures only; the planned read is frozen_read.py and post_read.py after 100 live minutes per arm, then contact sheets of the lives that release the Chomp
arms:
  - name: trained
    what: O13-train's learn/net.pt (v12 in-run, Terra screened), 32 bodies, cuda:0, games on GPU 0
  - name: final
    what: runs/lab/O11-6/20261105-060124/learn/net.pt (06:52), 32 bodies, cuda:1, GPU 1
  - name: start
    what: runs/lab/O10-trace18/20261104-201145/learn/net.pt (20:52, before last night), 32 bodies, cuda:2, GPU 2
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  T=$(ls -d /home/yezus/agent/runs/lab/O13-train/*/learn | tail -1)
  C="--frozen 1 --rt 1 --envs 32 --minutes 100 --seed 9104 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/trained --ckpt $T/net.pt --device cuda:0 --gpus 0 $C > $LAB_RUN/trained.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/final --ckpt /home/yezus/agent/runs/lab/O11-6/20261105-060124/learn/net.pt --device cuda:1 --gpus 1 $C > $LAB_RUN/final.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --ckpt /home/yezus/agent/runs/lab/O10-trace18/20261104-201145/learn/net.pt --device cuda:2 --gpus 2 $C > $LAB_RUN/start.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/trained $LAB_RUN/final $LAB_RUN/start > $LAB_RUN/frozen_read.txt 2>&1
  for r in trained final start; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 30 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-05 afternoon, after O13-train. A learning curve under the fixed frozen instrument (R410: own pay reaches practice in frozen
play): start (20:52, O10-trace18), final (06:52, O11-6), trained (end of O13-train, v12 in-run with Terra screened). Same seed for
all arms, new saves, no LLM, no memory from training. This also re-reads R407's start-vs-final verdict, which was taken with
blind practice. frozen_read.py tests the first arm (trained) against the last (start).
