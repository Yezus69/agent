---
id: O12-frozen
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Last night's 10 hours of the agent's own play put usable skill into its weights - frozen, with no LLM in the loop, no memory carried over from training and new save files, playing in real time from power-on (H5), the final network (O11-6) gets further toward 'Behind Chain Chomp's Gate' than the network the night started from (O10-trace18), with the network that took the first star (O11-3) between them
falsifier: Read after 100 live minutes per arm by frozen_read.py and post_read.py (telemetry for evaluation only) - the final arm's lives reaching the top of the Chomp's post per body-hour not above the start arm's (one-sided Poisson rate test, p < 0.05); or an instrument failure in any arm - late pads (a decision that missed its 100-ms boundary, so the previous pad was held) at or above 5% of body-ticks over the read after its first two minutes (R406, O12-trace - 0.4-1.5% a minute once all 96 games had booted, 4.2% in the minute they booted), a crash, missing telemetry; frame-to-pad latency (capture to send, including the frame's age at the boundary) is reported, not a bound - O12-trace p50 36-42 ms, p95 98-103 ms
primary: lives that reach the top of the Chomp's post (within 60 u of its axis, above y 950) per body-hour of real-time play, final arm against start arm (telemetry, evaluation only)
max_hours: 2
codex_budget_pct: 0
p_success: 0.45
stop: instrument failures only; the planned read is frozen_read.py and post_read.py after 100 live minutes per arm, then a contact sheet of every life that pounds the post
arms:
  - name: final
    what: runs/lab/O11-6/20261105-060124/learn/net.pt (sha256 9e22c6b5...), the network after the whole night, 32 bodies, cuda:2, games rendered on GPU 2
  - name: mid
    what: runs/lab/O11-3/20261105-003511/learn/net.pt (167b740c...), the network that took the first star at 01:13, 32 bodies, cuda:1, GPU 1
  - name: start
    what: runs/lab/O10-trace18/20261104-201145/learn/net.pt (cb8de6d9...), the network O11-1 resumed at 20:54, 32 bodies, cuda:0, GPU 0
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  F=/home/yezus/agent/runs/lab/O11-6/20261105-060124/learn/net.pt
  M=/home/yezus/agent/runs/lab/O11-3/20261105-003511/learn/net.pt
  S=/home/yezus/agent/runs/lab/O10-trace18/20261104-201145/learn/net.pt
  C="--frozen 1 --rt 1 --envs 32 --minutes 100 --seed 9102 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/final --ckpt $F --device cuda:2 --gpus 2 $C > $LAB_RUN/final.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/mid --ckpt $M --device cuda:1 --gpus 1 $C > $LAB_RUN/mid.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --ckpt $S --device cuda:0 --gpus 0 $C > $LAB_RUN/start.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/final $LAB_RUN/mid $LAB_RUN/start > $LAB_RUN/frozen_read.txt 2>&1
  for r in final mid start; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 30 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-05 morning. The owner: "frozen test is to see what agent learned during its training like is there any useful info in
agents weights" - so no LLM anywhere in the loop.

**What is frozen.** The weights (no learner, no dreamer). Terra is off. Nothing learned outside the weights is carried over: no
remembered spots, places, notes or plans from training (they hold Terra's labels). Each game is a new save file booted from
power-on with the game's own start presses. The agent's own senses (HUD reader, health) are its frozen sense networks.

**What still happens inside the read.** The agent builds its own spot memory from its own frames, rated by its frozen progress
sense, and practises at the best spots, as it did in training. It restarts a game when its progress sense says it is lost
(90 s), and when the lives counter stays unreadable (a game over). Deaths send Mario back to the castle; nothing places or
restores him (H4).

**Basis for the forecast.** In training, O11-6 lives reached the post top 2.4 times and pounded it 0.27 times per body-hour,
but with Terra's picks and the night's spot memory guiding them. Frozen without either, rates near the post will be lower in
every arm. p 0.45 that the final arm beats the start arm on the primary; a star in the final arm about 3%: without Terra no body
is ever moved on to the star after a release, and no remembered spot leads it through the gate.

**Read beside the primary.** Per arm: first lives from power-on reaching the castle, the course, the Chomp's area, the post;
lives and rates per body-hour for every stage; pounds on the post, releases (3 pounds in a life), stars (the agent's own HUD
event and the telemetry count); deaths by place; frame-to-pad latency p50/p95/max and late pads (H5).
