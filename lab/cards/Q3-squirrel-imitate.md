---
id: Q3-squirrel-imitate
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: Self-imitation of the agent's own remembered presses weighted by their real 40 s returns, 40 s near-Monte-Carlo credit for the critic, and pessimism instead of curiosity while dreaming turn the squirrel weights into a player that heads for the castle from power-on, where the same weights without them (Q3-squirrel-look) did not.
falsifier: In the same frozen read as Q3-squirrel-look (8 bodies x 10 min from power-on, seed 9001, telemetry scored only by the evaluator), the new learn-S weights do not bring the median body closer to the castle door than the look card's players did (their end medians 7101-8122 units) and reach the door stage (within 1200 units) in no more bodies, or the twin does as well.
primary: Per player, the evaluator's median and closest distance to the castle door over time, bodies reaching each ladder stage, deaths; press rates. Held-out surgery as diagnostic. Instrument only.
base_rate_source: R157
base_rate: 0
effect: Q3-squirrel-look - every player 0 of 8 at the door stage in 10 min; end median door distance 7101-8122.
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 0
max_hours: 0.75
stop: The cap; earlier for a crash or NaN losses.
arms:
  - name: learn
    what: squirrel S from the Q3-squirrel-credit parent, 4000 offline updates with self-imitation 1.0, long credit 400 ticks, offline curiosity -0.02, cuda:0, then read frozen
  - name: control
    what: the pooled-reward twin with the identical schedule, cuda:1, read frozen
  - name: capacity
    what: squirrel M with the identical schedule, cuda:2, read frozen
  - name: frozen
    baseline: squirrel_parent_s
    what: read in Q3-squirrel-look on the same seed; not re-read
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q3-squirrel-credit/20261027-214102
  P="--offline 4000 --old 0.5 --focus 0.25 --surgery-every 2000 --batch 16 --seed 41 --labels $L --long 400 --awr 1.0 --offline-beta -0.02 --repval 0.3"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $P --ckpt $C/learn/parent.pt --device cuda:0 > ../learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $P --ckpt $C/twin/parent.pt --shuffle 1 --device cuda:1 > ../twin.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn_m $P --ckpt $C/learn_m/parent.pt --size M --device cuda:2 > ../learn_m.log 2>&1 &
  wait
  Q="--rt 1 --frozen 1 --envs 8 --minutes 10 --gpus 2 --seed 9001 --labels $L --goals 0"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_learn $Q --ckpt ../learn/parent.pt --device cuda:0 > ../read_learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_twin $Q --ckpt ../twin/parent.pt --device cuda:1 > ../read_twin.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_learn_m $Q --ckpt ../learn_m/parent.pt --size M --device cuda:2 > ../read_learn_m.log 2>&1 &
  wait
  for k in learn twin learn_m; do ~/venvs/gpu/bin/python scripts/ladder.py ../read_$k --hours wall --out ../ladder_$k.json > ../ladder_$k.log 2>&1 || true; done
---

**Why.** Q3-squirrel-look (R158): no squirrel weights played better than the untrained copy; trained policies pressed buttons
including the camera on 50-70 percent of ticks, and nothing pulled bodies across the 25-40 s from the spawn to the door (value
ramps reach about 8 s, R157). The agent's own stored play holds hundreds of its earlier controllers' walks from the spawn into the
castle with sensed arrivals at their ends; self-imitation weighted by those real returns is the most direct own-experience source
of that pull (H3: own replay; no human data, no telemetry, the advantage comes from the declared own senses). Curiosity while
dreaming offline rewarded the model's blind spots, so offline it is replaced by a small penalty on disagreement.
