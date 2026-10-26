---
id: Q2-C0d-sol
question: Q2
kind: instrument
author: claude-opus-5-5 (session d5d5e7fd, Q2 C0'-d, the f5_sol half)
charter: e33685e62074
hypothesis: Played from power-on in real time with the thinker off, f5_sol (f5's Dyn, foot, flow and planner with goals from the head distilled in Q2-C0c-sol) reaches some ladder stage beyond the castle in 15 to 40 percent of 32 reads of 20 minutes, so Q2's frontier under the f5_sol parent is the painting room or Bob-omb Battlefield.
falsifier: No stage lies in 0.15-0.40 of reads, or the castle is the deepest such stage. As an instrument it fails on a traceback, a Codex call, a body with no stored rows, more than 2 percent of 10 Hz boundaries held or capture-to-pad p99 above 100 ms in any minute from minute 2 in either process, or a 12-life contact sheet that disagrees with the ladder's stage or death calls.
primary: share of the 32 reads reaching each ladder stage (door, castle, painting room, BoB, lawn) at any time and before the first death; per-life rates by life class; median castle-to-frontier gap in seconds
effect: none (a base read; it sets the frontier, the primary's form, the size and gamma for the f5_sol parent)
base_rate: R039 f5_free on the same seeds - castle 14/32 (0 before the first death), painting room 5/32, BoB 3/32; R035 f5_dyn reference castle 11/24, painting room 8/24, BoB 7/24
base_rate_source: R039
exposure_body_hours_per_arm: 10.7
max_hours: 1
codex_budget_pct: 0
arms:
  - name: f5_sol
    what: couch.agent.hands with runs/hands/f5/dyn.pt and --goals runs/lab/Q2-C0c-sol/20261025-215819/head_final.pt, frozen, thinker off (--point 0 --judge none --sol-audit 0), the fresh lives head of Q2-C0b-lives live (--lives), two concurrent real-time processes of 16 bodies (cuda:0 and cuda:1, fleet on GPU 2), 20 minutes, fresh run directories (one empty save), process seeds 31001 and 31002 (the read list from its start, paired with R039)
p_success: 0.45
stop: runs to completion (about 25 minutes); stop only for a crash, a constraint breach or a Codex call
trace: the run logs under runs/lab/Q2-C0d-sol/
command: |
  set -e
  H="--learner /home/yezus/agent/runs/hands/f5/dyn.pt --learner-module couch.agent.hands --goals /home/yezus/agent/runs/lab/Q2-C0c-sol/20261025-215819/head_final.pt --lives /home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 16 --rt 1 --minutes 20"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../a $H --device cuda:0 --seed 31001 > ../a.log 2>&1 &
  P1=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../b $H --device cuda:1 --seed 31002 > ../b.log 2>&1 &
  P2=$!
  wait $P1
  wait $P2
  ~/venvs/gpu/bin/python scripts/ladder.py ../a ../b --hours wall --out ../ladder.json --sheet ../lives_sheet.jpg
---

## How it is read (telemetry for evaluation only)

As Q2-C0d-free (R039), on the same seeds, so the two parents are paired body by body:

- **The ladder:** per stage, the reads that reach it at any time and before the first death; per-life rates for power-on and
  respawn lives; the gap after walking into the castle; deaths by level.
- **What it sets for f5_sol** (lab/QUESTION.md, "The primary and the evaluator"): the frontier (the deepest stage reached in
  15-40 percent of reads), the primary's form, the size from Q2's table, and gamma's time constant (the median
  castle-to-frontier gap).
- **H5:** per-minute held share, cap_99 and rt_latency_p99 from each log; the second HUD head (`--lives`) runs on every frame.
- **The film:** 12 random lives on `lives_sheet.jpg`, looked at.
- **Fresh play for C0'-b:** these stores carry the fresh lives head's column and the luminance flag. Q2-C0b-scene rescores the
  revised scene rule and the death rule on them once.

## What it cannot show

- Thinker-on play; and the parent as couch.agent.climb runs it (goals on light frames only). C0'-f traces that path and C1 reads
  the frozen parent through it.
