---
id: Q2-C0e-restarts
question: Q2
kind: instrument
author: claude-opus-5-5 (session b16d96a9, Q2 C0'-e)
charter: e33685e62074
hypothesis: restart_every (34014f9) relaunches each lock-step game every 30 game-minutes in its own directory with its save kept; two lock-step processes of 16 hands bodies run at 16 or more game body-hours per wall-hour each; 16 hands bodies meet H5 in one real-time process and in each of two concurrent ones.
falsifier: Any of these. A traceback. A shard restarting on its schedule at other than 18,000 ticks of play after its last boot, a body not flagged reset at a restart, or a save file missing from a body's directory after its restarts. Below 16 game body-hours per wall-hour in either lock-step process. In a real-time read, more than 2% of 10 Hz boundaries held, or capture-to-pad p99 above 100 ms (cap_99 or the fleet's rt_latency_p99), in any minute from minute 2; a failure at 16 means Q2's reads use 12 bodies per process.
primary: scheduled restarts per shard and their tick spacing; save files present; game body-hours per wall-hour per lock-step process; per-minute held share and capture-to-pad p99 at 16 bodies in one and in two real-time processes
effect: none (an instrument)
base_rate: R033 lock-step about 43 game body-hours per wall-hour per process; R032 at 12 real-time bodies capture-to-pad p99 at most 64 ms, fleet counter at most 95 ms
base_rate_source: R033
exposure_body_hours_per_arm: 0
max_hours: 1.5
codex_budget_pct: 0
arms:
  - name: lockstep
    what: two processes side by side (cuda:0, cuda:1; fleet on GPU 2), 16 bodies each, couch.agent.hands with --goals free (f5_free), frozen, --restart-every 30, unpaced, 25 wall-minutes, seeds 9301 and 9302
  - name: rt1
    what: one real-time process, 16 bodies, f5_free, 8 minutes, seed 9303
  - name: rt2
    what: two concurrent real-time processes, 16 bodies each (cuda:0, cuda:1), f5_free, 8 minutes, seeds 9304 and 9305
p_success: 0.6
stop: runs to completion (about 45 minutes); stop only for a crash or a constraint breach
trace: the run logs under runs/lab/Q2-C0e-restarts/
command: |
  set -e
  H="--learner /home/yezus/agent/runs/hands/f5/dyn.pt --learner-module couch.agent.hands --goals free --frozen 1 --resume 0 --point 0 --judge none --film 2 --gpus 2 --envs 16"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../ls_a $H --hz 0 --restart-every 30 --minutes 25 --device cuda:0 --seed 9301 > ../ls_a.log 2>&1 &
  P1=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../ls_b $H --hz 0 --restart-every 30 --minutes 25 --device cuda:1 --seed 9302 > ../ls_b.log 2>&1 &
  P2=$!
  wait $P1
  wait $P2
  ~/venvs/gpu/bin/python scripts/drive.py --run ../rt1 $H --rt 1 --minutes 8 --device cuda:0 --seed 9303 > ../rt1.log 2>&1
  ~/venvs/gpu/bin/python scripts/drive.py --run ../rt2a $H --rt 1 --minutes 8 --device cuda:0 --seed 9304 > ../rt2a.log 2>&1 &
  P3=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../rt2b $H --rt 1 --minutes 8 --device cuda:1 --seed 9305 > ../rt2b.log 2>&1 &
  P4=$!
  wait $P3
  wait $P4
  ls -l ../ls_a/sims/*/sm64_save_file.bin ../ls_b/sims/*/sm64_save_file.bin
---

## Why (lab/QUESTION.md, Q2, C0'-e)

**Training layout.** C1 trains learn and control side by side in lock-step for about 600 game body-hours. Q2 relaunches each
game every 30 game-minutes and keeps the save (a game restart, allowed by H4). The interval is hand-set and the same in every
arm.

**Speed.** R033 measured about 43 game body-hours per wall-hour with the landing learner. This card measures it with
`f5_free` hands and the restarts' boot cost included.

**Reads.** Every read is real time with latency reported (H5). Only 12 hands bodies per process have been measured (R032),
so this card measures 16 in one process and 16 in each of two.

## How it is read (after the run, from its files; no telemetry)

- **Restarts:** the `a game scheduled; restarting in place` lines in `ls_a.log` and `ls_b.log`, and the `reset` events after
  boot in each run's `events.jsonl`. Their tick spacing must be 18,000.
- **Saves:** the save files listed at the end of the command.
- **Speed:** bodies x ticks / 36,000, divided by wall hours from `log.jsonl`.
- **H5:** per-minute deltas of held_intervals over controller_intervals, and cap_99 and rt_latency_p99, from `log.jsonl`.

## What it cannot show

- **The learner's compute:** C1's goal head, its SARSA trainer and the chunk head are not built yet. The trace card (C0'-f)
  must re-measure latency with them.
- **Delivery:** `f5_free` is uniform goals and makes no claim about getting anywhere. C0'-d reads it.
