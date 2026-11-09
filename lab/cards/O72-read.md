---
id: O72-read
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: If selection by own-sensed stars over heritable genomes worked in O67-O71, the evolve population played frozen (its final genomes, no copies) pounds the Chain Chomp's post, releases the Chomp and takes stars more often per body-h than the control population played frozen and than the start network's identical clones, on new paired seeds
falsifier: an instrument failure - a crash, a population that does not load all 64 genomes, ms per tick above 120. This read alone has no pass line (about 110 body-h per arm, releases at about 3 per 100 body-h); it is pooled with the night's training-time counts (scripts/evolve_tally.py) to size the next read
primary: post pounds, Chomp releases (lives with 3 post pounds) and stake-top episodes per body-h (telemetry, evaluation only), stars from the agent's own HUD, per arm - evolve population, control population, start clones
max_hours: 2
codex_budget_pct: 0
p_success: 0.85
stop: instrument failures only; the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/evolve-2026-11-08
  for f in $P/evolve/state_0.pt $P/evolve/state_1.pt $P/control/state_0.pt $P/control/state_1.pt; do test -f $f || { echo "missing $f"; exit 1; }; done
  F="--frozen 1 --envs 32 --minutes 100 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --star-window 12000 --ckpt $B/net.pt"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/evolve_a --device cuda:0 --gpus 0 --seed 7301 --genomes 4 --pop-from $P/evolve --pop-offset 0 --breed 0 $F > $LAB_RUN/evolve_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control_a --device cuda:1 --gpus 1 --seed 7301 --genomes 4 --pop-from $P/control --pop-offset 0 --breed 0 $F > $LAB_RUN/control_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/evolve_b --device cuda:2 --gpus 2 --seed 7302 --genomes 4 --pop-from $P/evolve --pop-offset 32 --breed 0 $F > $LAB_RUN/evolve_b.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control_b --device cuda:2 --gpus 2 --seed 7302 --genomes 4 --pop-from $P/control --pop-offset 32 --breed 0 $F > $LAB_RUN/control_b.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --device cuda:1 --gpus 1 --seed 7301 $F > $LAB_RUN/start.log 2>&1 &
  wait
  for r in evolve_a control_a evolve_b control_b start; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-09 early morning, 0 Codex, no teacher, judge or LLM. The read after the night's selection (O67-O71). Each population plays
its final 64 genomes (offset 0 and 32), loaded read-only from runs/lab/evolve-2026-11-08 (no shared directory, no copies, so
nothing is written back). The start network plays as identical clones. Seeds 7301/7302 are new and paired across arms.
Amended 11-08 20:30 before launch: --star-window 6000 saves each own star's last 10 game-minutes of trunk states and pads (and two random bodies') for offline precursor learning; play is unchanged (84e197a0).
Amended 11-08 21:45 before launch: --star-window 12000 (20 game-minutes): without the reflex the star comes a median 10 minutes after the release (R479), so a 10-minute window often misses the pounds; play is unchanged.
