---
id: O70-evolve
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Continuation 3 of O67-evolve's two populations (the same shared directories, genomes, ages and star counts carried over; fresh saves, new paired seeds 7131/7132). If selection by own-sensed stars over heritable genomes works, the evolve population's stars and Chomp releases per body-h rise across the night's cards relative to the control population, whose stars copy random genomes
falsifier: an instrument failure - a crash, ms per tick above 120, a process that does not continue its population from the shared directory (births or ages restart at zero), a star with eligible genomes that copies nothing, or a copy outside the rule
primary: births, stars and releases (lives with 3 post pounds, telemetry for evaluation only) per body-h per arm in this card and pooled across O67-O71 (scripts/evolve_tally.py); per-body press-rate spread; course share. No claim; the frozen population read after the night is the read
max_hours: 2
codex_budget_pct: 0
p_success: 0.85
stop: instrument failures only; the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/evolve-2026-11-08
  for f in $P/evolve/state_0.pt $P/evolve/state_1.pt $P/control/state_0.pt $P/control/state_1.pt; do test -f $f || { echo "missing $f: nothing to continue"; exit 1; }; done
  G="--frozen 1 --envs 32 --minutes 100 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --ckpt $B/net.pt --genomes 4 --genome-scale 0.6 --genome-qscale 0.15 --breed 4 --breed-min-age 1.0 --mutate 0.25 --jitter 0.1 --star-window 12000"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/evolve0 --device cuda:0 --gpus 0 --seed 7131 --archive 1 --pop-dir $P/evolve --pop-proc 0 $G > $LAB_RUN/evolve0.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control0 --device cuda:1 --gpus 1 --seed 7131 --archive 1 --pop-dir $P/control --pop-proc 0 --breed-shuffle 1 $G > $LAB_RUN/control0.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/evolve1 --device cuda:2 --gpus 2 --seed 7132 --pop-dir $P/evolve --pop-proc 1 $G > $LAB_RUN/evolve1.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control1 --device cuda:2 --gpus 2 --seed 7132 --pop-dir $P/control --pop-proc 1 --breed-shuffle 1 $G > $LAB_RUN/control1.log 2>&1 &
  wait
  for r in evolve0 control0 evolve1 control1; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
  ~/venvs/gpu/bin/python scripts/evolve_tally.py /home/yezus/agent/runs/lab/O6[7-9]-evolve/2* /home/yezus/agent/runs/lab/O7[01]-evolve/2* > $LAB_RUN/tally.json 2>&1
---
11-08 night, 0 Codex, no teacher, judge or LLM. Continuation 3 of O67-evolve (that card's notes hold the design). The four
processes load state_<proc>.pt from runs/lab/evolve-2026-11-08/{evolve,control}, so genomes keep their ages and stars and can
be replaced from the first star. Archives only on one process per arm (contact sheets), to save disk.
Amended 11-08 20:30 before launch: --star-window 6000 saves each own star's last 10 game-minutes of trunk states and pads (and two random bodies') for offline precursor learning; play is unchanged (84e197a0).
Amended 11-08 21:45 before launch: --star-window 12000 (20 game-minutes): without the reflex the star comes a median 10 minutes after the release (R479), so a 10-minute window often misses the pounds; play is unchanged.
