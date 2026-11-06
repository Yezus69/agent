---
id: O17-curve2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The night's chain (O15-on's first 45 minutes, then O16-1..4, about 6 hours of the agent's own play with Terra at about a third of its earlier calls) made a better player - frozen, with no LLM, from power-on on new saves in real time, the chain's end network (end of O16-4) pounds the Chain Chomp's post more per body-hour than the chain's start network, with the middle network (end of O16-2) between them, and takes stars
falsifier: Read after 100 live minutes per arm by frozen_read.py and post_read.py (telemetry for evaluation only) - pound landings on the post per body-hour in the end arm not above the start arm's (one-sided Poisson rate test, p < 0.05); or an instrument failure - late pads at or above 5% of body-ticks over the read after its first two minutes, a crash, missing telemetry
primary: pound landings on the post per body-hour of real-time play, the chain's end network against its start network (telemetry, evaluation only); beside it stars and releases per arm
max_hours: 2
codex_budget_pct: 0
p_success: 0.4
stop: instrument failures only; the planned read is frozen_read.py and post_read.py after 100 live minutes per arm, then contact sheets of the lives that release the Chomp or take a star
arms:
  - name: end
    what: the latest O16-4 learn/net.pt (end of link 4), 32 bodies, cuda:0, games on GPU 0
  - name: mid
    what: the latest O16-2 learn/net.pt (end of link 2), 32 bodies, cuda:1, GPU 1
  - name: start
    what: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt (the chain's start, O15-on at 45 minutes), 32 bodies, cuda:2, GPU 2
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  E=$(ls -d /home/yezus/agent/runs/lab/O16-4/*/learn | tail -1)
  M=$(ls -d /home/yezus/agent/runs/lab/O16-2/*/learn | tail -1)
  C="--frozen 1 --rt 1 --envs 32 --minutes 100 --seed 9105 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/end --ckpt $E/net.pt --device cuda:0 --gpus 0 $C > $LAB_RUN/end.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/mid --ckpt $M/net.pt --device cuda:1 --gpus 1 $C > $LAB_RUN/mid.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --ckpt /home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt --device cuda:2 --gpus 2 $C > $LAB_RUN/start.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/end $LAB_RUN/mid $LAB_RUN/start > $LAB_RUN/frozen_read.txt 2>&1
  for r in end mid start; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 30 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 dawn, after the night's chain (H7, D054: every claim of skill is read from frozen weights, from power-on, no LLM, nothing
carried over from training that holds an LLM's labels - no frontier, places, milestones or notes are loaded; new saves, so every
body starts with no star). Same seed for all arms (9105, new). The memory turns on by itself when a network's memory output is
trained (all three arms trained with --mem 1); the star head is a training signal only. frozen_read.py tests the first arm (end)
against the last (start). Base rates: R412 (O13-curve, seed 9104): 6 / 13 / 17 pounds per arm of about 52.6 body-h, 1 star each
for final and trained.
Amended 11-06 01:20, before launch: read after link 4, not link 5. In training the Chomp play fell through the night (pounds per
course body-h 0.56 O15-on, then 0.47, 0.23, 0.16, 0.18 in links 1-4; time within 300 u of the post 3.8% -> 1.7% of course time;
course entry to the post 45 s -> 61 s; Z presses 0.14 -> 0.26 and stick-still 0.40 -> 0.53 of ticks). Training rates are
diagnostics, so the frozen read decides: link 5 runs after it only if the end arm beats the start arm.
O17-curve2 (11-06 03:10) is O17-curve rerun unchanged after R423 (BR: every arm crashed at start - play()'s local 'live'
shadowed the helper that turns the memory on in frozen play; fixed in 8d00ef82).
