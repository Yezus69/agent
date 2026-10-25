---
id: Q1-C0-supply
question: Q1
kind: instrument
author: claude-opus-5-5 (session b16d96a9, C0 for session 60310eeb)
charter: e33685e62074
hypothesis: On core's live path (scripts/drive.py -> play.live, real-time fleet, thinker off) with the frozen jepa_v2 learner at the planned 16 bodies per process, jumps from land occur at 40 or more per body-hour, and every body gets a new pad at every 10 Hz boundary with capture-to-pad p99 at most 100 ms (H5).
falsifier: At 16 bodies, any of these. Jumps from land (frozen evaluator, scripts/landings.py, wall-clock body-hours) below 40 per body-hour. In any minute from minute 2 on, more than 2% of the 10 Hz controller boundaries without a new pad (change in held_intervals over change in controller_intervals). In any such minute, capture-to-pad p99 above 100 ms (cap_99 or rt_latency_p99 in log.jsonl). The same read at 8 bodies is reported as the fallback count.
primary: jumps from land per body-hour; share of 10 Hz boundaries held without a new pad; capture-to-pad p99 in ms
effect: none (an instrument)
base_rate: R030 (pilot clean, frozen evaluator) 261 jumps and 10.0 raised landings per body-hour, 0.038 per jump; on the castle grounds 1 of 951
base_rate_source: R030
exposure_body_hours_per_arm: 0
max_hours: 1
codex_budget_pct: 0
arms:
  - name: jepa16
    what: frozen jepa_v2 (lab/baselines.json), 16 bodies from power-on, real-time fleet, 8 minutes, seed 316, film bodies 0-3
  - name: jepa8
    what: the same at 8 bodies, seed 308 (the fallback count)
p_success: 0.5
stop: runs to completion (two 8-minute segments, about 20 minutes with boots); stop only for a crash or a constraint breach
trace: the run log under runs/lab/Q1-C0-supply/
command: |
  set -e
  for N in 16 8; do
    ~/venvs/gpu/bin/python scripts/drive.py --run ../b$N --envs $N --minutes 8 --rt 1 --learner /home/yezus/agent/runs/s5/learner/jepa/v2/gate_final.pt --learner-dev cuda:1 --frozen 1 --resume 0 --point 0 --judge none --film 4 --gpus 2 --device cuda:0 --seed $((300 + N))
    ~/venvs/gpu/bin/python scripts/landings.py ../b$N --hours wall --sheet 12 --seed 1
  done
---

## Why this command

Q1 asks for supply and latency "on the exact launch command" of C2. That command does not exist yet, and part of its plan
cannot run on `core`:

- **The `f5_dyn` arm cannot run.** C2's frozen arm in `lab/QUESTION.md` is `f5_dyn`. Commit 1794345 (10-24) deleted the Dyn
  planner's live path from `scripts/drive.py`, so no command on `core` plays `runs/hands/f5/dyn.pt`.
- **The pilot's harness is not on `core`.** It lived on branch `s5-pilot` (f398cc8) and delivered bodies with
  Codex-confirmed chain goals.
- **What `core` has.** The only live path is `scripts/drive.py --learner` (`play.live`). The only registered baseline it can
  run is `jepa_v2`.

So this card checks the harness C2 must be built on, at the body count C2's sizing implies, with the heaviest learner that
exists. Once C2's learner exists, this card must be re-run on C2's own command.

Without goals, `jepa_v2` acts through its exploration chunks (`motor.Chunks`: A pressed on 35% of segments). Its CEM planner
thread starts but has no goal to plan for. Telemetry is read only by the route scorer and the evaluator, never by the agent.

## Prior art (`scripts/lab.py prior`)

- `runs/s5/loopon/v5/load20` (10-24, `runs/s5/loopon/VERIFY.md`). Same live path, 20 bodies on the real-time fleet, with the
  JEPA planner, recall and chain goals on, and the 4090s at stock rate.
  - Capture-to-pad p99 was 71-74 ms after the first minute (122 ms in the first).
  - 14,380 of 60,040 controller boundaries got no new pad (24%), so each body got about 7.6 decisions per second. H5 failed
    on rate, not latency.
  - 1,380 jumps from land in about 1.7 body-hours (about 800 per body-hour).
- What differs here:
  - 16 and 8 bodies instead of 20.
  - No goals, so the planner thread is idle.
  - Both 4090s unlocked since 10-25 10:48 (DINOv3 encoder up to 1.17x faster); `journalctl` shows `gpu_unlock: unlocked`
    for both cards this boot.

## What this card cannot show

- **The C2 learner's own compute per decision.** It does not exist yet.
- **Supply at a site with raised surfaces.** From power-on without goals, bodies stay on the castle grounds. R030 measured
  1 raised landing in 951 jumps there, against 0.083 in the castle painting room and 0.024 in BoB. The success rate on this
  command is reported but is not C2's base rate.
- **Exact support timing.** On the real-time fleet a telemetry tick can be longer than 0.1 s, so the evaluator's 5-tick
  support is at least 0.5 s here.
