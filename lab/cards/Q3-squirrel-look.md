---
id: Q3-squirrel-look
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: Weights trained longer on the agent's own stored play with the replay value loss (Q3-squirrel-credit at 14000 updates) play further into the game from power-on than R155's parent (6000 updates) and the untrained birth copy, in frozen real-time play.
falsifier: In 8 bodies x 10 min per player from power-on (seed 9001 for every player, telemetry scored only by the evaluator), the credit weights reach the castle or a deeper ladder stage in no more bodies than R155's parent, and their closest approach to the castle door is not nearer than the parent's. Eight bodies is a first look before spending more compute, not a verdict.
primary: Per player, bodies reaching each ladder stage (castle, painting room, Bob-omb Battlefield) within 10 min, the closest and median distance to the castle door, deaths per minute alive (scripts/ladder.py and the telemetry written for scoring); own-sense deaths and arrivals from events.jsonl. Instrument only.
base_rate_source: R156
base_rate: 0
effect: R156 live lock-step (6000-update parents) - 0 arrivals in 0.8 body-h, median door distance 7535 -> 7592.
exposure_body_hours_per_arm: 0
p_success: 0.25
codex_budget_pct: 0
max_hours: 0.5
stop: The 0.5 h cap; earlier for a crash.
arms:
  - name: learn
    what: Q3-squirrel-credit learn-S parent at 14000 updates (replay value loss), frozen, cuda:1
  - name: control
    what: Q3-squirrel-credit twin at 14000 updates, frozen, cuda:1
  - name: frozen
    baseline: squirrel_parent_s
    what: R155's learn-S parent at 6000 updates and the untrained birth copy squirrel_birth_s, frozen, cuda:0
  - name: capacity
    what: Q3-squirrel-credit learn-M at 12000 updates, frozen, cuda:2
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  W=/home/yezus/agent/runs/lab/Q3-squirrel-whole/20261027-211602
  C=/home/yezus/agent/runs/lab/Q3-squirrel-credit/20261027-214102
  Q="--rt 1 --frozen 1 --envs 8 --minutes 10 --gpus 2 --seed 9001 --labels $L --goals 0"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../birth $Q --ckpt $W/learn/birth.pt --device cuda:0 > ../birth.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../r155 $Q --ckpt $W/learn/parent.pt --device cuda:0 > ../r155.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../credit $Q --ckpt $C/learn/parent.pt --device cuda:1 > ../credit.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $Q --ckpt $C/twin/parent.pt --device cuda:1 > ../twin.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../credit_m $Q --ckpt $C/learn_m/parent.pt --size M --device cuda:2 > ../credit_m.log 2>&1 &
  wait
  for k in birth r155 credit twin credit_m; do ~/venvs/gpu/bin/python scripts/ladder.py ../$k --hours wall --out ../ladder_$k.json --q3 ../zones_$k.json > ../ladder_$k.log 2>&1 || true; done
---

**Why.** The owner: before another hour of compute, show that the trained weights make a better player in the game. This reads
every stage of the squirrel lineage the same way, from power-on in real time, before any further training.
