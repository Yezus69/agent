---
id: Q2-C0d-free
question: Q2
kind: instrument
author: claude-opus-5-5 (session b16d96a9, Q2 C0'-d, the f5_free half)
charter: e33685e62074
hypothesis: Played from power-on in real time with the thinker off, f5_free (f5's Dyn, foot, flow and planner with uniform goals) reaches the castle in 15 to 40 percent of 32 reads of 20 minutes (10-16 measured 11 of 30), so under f5_free Q2's frontier is the castle.
falsifier: The castle share of reads lies outside 0.15-0.40. As an instrument it fails on a traceback, a Codex call, a body with no stored rows, more than 2 percent of 10 Hz boundaries held or capture-to-pad p99 above 100 ms in any minute from minute 2 in either process, or a 12-life contact sheet that disagrees with the ladder's stage or death calls.
primary: share of the 32 reads reaching each ladder stage (door, castle, painting room, BoB, lawn) at any time and before the first death; per-life rates by life class; median castle-to-frontier gap in seconds
effect: none (a base read; it sets the frontier, the primary's form, the size and gamma for the f5_free parent)
base_rate: 10-16 f5_free castle 11 of 30 and BoB 0 of 30; R035 f5_dyn reference castle 11 of 24 at any time, 1 of 24 before the first death
base_rate_source: R035
exposure_body_hours_per_arm: 10.7
max_hours: 1
codex_budget_pct: 0
arms:
  - name: f5_free
    what: couch.agent.hands with runs/hands/f5/dyn.pt and --goals free, frozen, thinker off (--point 0 --judge none --sol-audit 0), two concurrent real-time processes of 16 bodies (cuda:0 and cuda:1, fleet on GPU 2), 20 minutes, fresh run directories (one empty save), process seeds 31001 and 31002
p_success: 0.5
stop: runs to completion (about 25 minutes); stop only for a crash, a constraint breach or a Codex call
trace: the run logs under runs/lab/Q2-C0d-free/
command: |
  set -e
  H="--learner /home/yezus/agent/runs/hands/f5/dyn.pt --learner-module couch.agent.hands --goals free --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 16 --rt 1 --minutes 20"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../a $H --device cuda:0 --seed 31001 > ../a.log 2>&1 &
  P1=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../b $H --device cuda:1 --seed 31002 > ../b.log 2>&1 &
  P2=$!
  wait $P1
  wait $P2
  ~/venvs/gpu/bin/python scripts/ladder.py ../a ../b --hours wall --out ../ladder.json --sheet ../lives_sheet.jpg
---

## The read list (lab/QUESTION.md: every arm and C0'-d use one list of new seeds and one save file)

Q2's reads use process seeds 31001, 31002, 31003 and on, in order, 16 bodies per process, each in a fresh run directory so
every body starts from the same empty save. This card uses the first two. C0'-c's f5_sol read and every C1 read take the same
list from its start, as many processes as their size needs.

## How it is read (telemetry for evaluation only)

- **The ladder:** `scripts/ladder.py` (R035) on both runs, pooled: per stage, the reads that reach it at any time and before the
  first death; per-life rates for power-on and respawn lives; the time into the life; the gap after walking into the castle;
  deaths by level.
- **What it sets for f5_free** (lab/QUESTION.md, "The primary and the evaluator"):
  - the frontier: the deepest stage reached in 15-40 percent of reads;
  - the primary's form: before the first death if at least 15 percent reach the frontier then, otherwise any arrival plus
    per-life rates by life class; if no stage is in the band, the time to the deepest stage reached in over 40 percent;
  - the size from Q2's table;
  - gamma's time constant: the median castle-to-frontier gap.
- **H5:** per-minute held share, cap_99 and rt_latency_p99 from each `log.jsonl` (R037: 2 x 16 bodies met H5, the cuda:1
  process with fleet p99 up to 98.7 ms).
- **Painting jumps:** jumps from land in the painting room per body-hour, and the share reaching BoB within 3 s.
- **The film:** 12 lives drawn at random, from both runs, on a contact sheet that someone looks at (`lives_sheet.jpg`).

## What it cannot show

- **f5_sol:** C0'-c and its base read come next (D016 chose f5_sol; the D008 brief must be finished and hashed first), so this
  read sets the numbers only for the fallback parent.
- **Thinker on:** not read here.
