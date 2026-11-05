---
id: O12-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The frozen real-time read path works end to end - one.py with --frozen 1 --rt 1 plays 32 bodies per network on the real-time fleet (H5) from power-on with new save files, with no Terra and no memory carried over from training (frozen weights only), for three networks at once (the start of last night's chain, the network that took the first star, the final one), and the box keeps every pad on time
falsifier: Read after 8 live minutes - a crash or a fleet that does not boot from new saves; in any arm frame-to-pad p95 at or above 100 ms or late pads at or above 5% of body-ticks; no telemetry rows; frozen_read.py or post_read.py failing; contact-sheet frames not showing the game (black, frozen or the title screen after the boot); no body of the final arm entering the castle in 8 minutes (castle entry from power-on is the earliest skill all three networks have - training lives enter it within about a minute)
primary: per arm, frame-to-pad latency p50/p95/max and late-pad share (the H5 instrument), then bodies entering the castle and the course from power-on (telemetry, evaluation only)
max_hours: 0.5
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only; the planned read is frozen_read.py, post_read.py and a contact sheet after 8 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  F=/home/yezus/agent/runs/lab/O11-6/20261105-060124/learn/net.pt
  M=/home/yezus/agent/runs/lab/O11-3/20261105-003511/learn/net.pt
  S=/home/yezus/agent/runs/lab/O10-trace18/20261104-201145/learn/net.pt
  C="--frozen 1 --rt 1 --envs 32 --minutes 8 --seed 9101 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/final --ckpt $F --device cuda:2 --gpus 2 $C > $LAB_RUN/final.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/mid --ckpt $M --device cuda:1 --gpus 1 $C > $LAB_RUN/mid.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --ckpt $S --device cuda:0 --gpus 0 $C > $LAB_RUN/start.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/final $LAB_RUN/mid $LAB_RUN/start > $LAB_RUN/frozen_read.txt 2>&1
  for r in final mid start; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 30 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-05 morning, after the owner's "yes do the frozen star test" and his correction: "frozen test is to see what agent learned
during its training like is there any useful info in agents weights" - no LLM in the loop. So: --frozen 1 (no learner, no
dreamer, no Terra), no --resume-from (no remembered spots, places or notes from training, which carry Terra's labels), new save
files (a new cartridge, power-on, the game's own boot presses), real-time fleet at 10 Hz. The agent still builds its own spot
memory within the read from its own frames with its frozen weights. Networks (sha256 prefix): final O11-6 net.pt 9e22c6b5,
first-star O11-3 net.pt 167b740c, start of the night O10-trace18 net.pt cb8de6d9.
