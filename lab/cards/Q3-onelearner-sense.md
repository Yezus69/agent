---
id: Q3-onelearner-sense
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Pre-trained on all bootstrap chunks of runs/lab/Q3-onelearner-boot (random pairs, rare-beside-random pairs, and rare-beside-high-sense pairs of own moments, all judged by Terra), the progress sense on R177's world-model state ranks the course above the castle and the painting room on the replication pairs, which the sense trained on chunks 0-1 did not (castle < course 0.31, painting room < course 0.06, inside the course 0.33).
falsifier: On the replication pairs (runs/lab/Q3-terra-judge/repl, truth from the evaluator's telemetry; evaluation only), the sense of this card's ps0.pt ranks painting room < course or castle < course in fewer than 0.80 of pairs, or grounds < castle in fewer than 0.90.
primary: The share of replication pairs whose later stage the sense values higher, by stage pair; the sense's held-out accuracy on Terra's pairs.
p_success: 0.5
codex_budget_pct: 0
max_hours: 0.25
stop: The run ends by itself after the sense pre-training; earlier only for a crash.
arms:
  - name: sense
    what: Q3-onelearner's learn command with --minutes 0 - load R177 and its replay, clear the old rewards, copy the bootstrap chunks, pre-train the sense, save ps0.pt, exit before play
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  B=/home/yezus/agent/runs/lab/Q3-onelearner-boot
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 8 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --clear-rewards 1 --judged-boot $B --ps-pre 600 --ps-every 4 --judge-every 300 --judge-pairs 16 --frames 1 --ckpt $P/learn/learner.pt"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../sense $A --minutes 0 --device cuda:2 > ../sense.log 2>&1
---

**Why.** The sense pre-trained on chunks 0-1 (Q3-onelearner-trace's ps0.pt) put the course below the castle and the painting room
on the replication pairs: random own moments are almost never in the course, so its few course moments were compared mostly with
grounds moments. Chunk 2 pairs the rarest own moments (5 percent of them in the course) with moments that sense valued highest
(castle and painting-room scenes), the comparisons that were missing. This card checks the retrained sense before Step 2 launches.
Telemetry is used only to score the sense on the replication pairs.
