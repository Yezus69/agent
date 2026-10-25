---
id: Q1-C2a-hands
question: Q1
kind: instrument
author: claude-opus-5-5 (session b16d96a9, C2a setup under D013)
charter: e33685e62074
hypothesis: The restored f5_dyn (couch/agent/hands.py on core's live loop, 2245225) plays like the f5_dyn the 10-23 audit evaluated, so it can be C2a's frozen arm and the oracle learner's parent.
falsifier: Over 12 bodies x 20 minutes from power-on on the real-time fleet, thinker off, any of these (audit values in brackets, from runs/audit23/eval_off_frozen). Share of body-ticks planned toward a pointer goal below 0.6 or above 0.95 [0.82]. Pointer point goals per body-minute outside 2.5-10 [5.1]. Arrivals per body-minute outside 0.4-1.8 [0.87]. At most 1 of 12 bodies entering the castle together with none entering the course [castle 4/12, course 3/12]. Jumps from land per body-hour outside 425-1,700 [848]. More than 2% of 10 Hz boundaries held, or capture-to-pad p99 above 100 ms, in any minute from minute 2.
primary: castle and course entries per 12 bodies; share of ticks planned; pointer goals and arrivals per body-minute; jumps from land and raised landings per body-hour; H5 latency
effect: none (an instrument; equivalence with the audit within the bands above)
base_rate: audit23 frozen thinker-off re-scored with scripts/landings.py gives 5 raised landings in 3,391 jumps (0.0015), 848 jumps and 1.25 raised landings per body-hour
base_rate_source: R030 (evaluator); runs/audit23/eval_off_frozen (re-scored)
exposure_body_hours_per_arm: 0
max_hours: 1
codex_budget_pct: 0
arms:
  - name: hands12
    what: frozen f5_dyn through couch.agent.hands, 12 bodies from power-on, real-time fleet at 10 Hz, 20 minutes, seed 23101 (the audit's), thinker off, all bodies filmed
p_success: 0.7
stop: runs to completion (20 minutes plus boot and scoring); stop only for a crash or a constraint breach
trace: the run log under runs/lab/Q1-C2a-hands/
command: |
  set -e
  ~/venvs/gpu/bin/python scripts/drive.py --run ../b12 --envs 12 --minutes 20 --rt 1 --learner /home/yezus/agent/runs/hands/f5/dyn.pt --learner-module couch.agent.hands --frozen 1 --resume 0 --point 0 --judge none --film 12 --gpus 2 --device cuda:0 --seed 23101
  ~/venvs/gpu/bin/python scripts/landings.py ../b12 --hours wall --sheet 12 --seed 3
---

## Why

D013 keeps `f5_dyn` as C2's frozen arm. Its live path was deleted from `core` on 10-24 (1794345); `couch/agent/hands.py`
restores the part the audit ran with the thinker off, about 150 lines instead of the old 630-line loop. Before it can be a
baseline or a parent, it must play like the controller the audit measured.

What the module does each tick:
- The distilled pointer gives a screen point or an edge every 12 s, or after 3 s idle.
- Flow carries the point as the camera moves.
- The Dyn planner picks the best of 256 random chunks toward it.
- A goal ends on arrival, after 20 s (an edge after 1.5 s) or on a camera cut. Idle bodies play random chunks.
- Pads go out one tick after they are decided, as in the old loop.

## Known differences from the audit's run

- **No `--store 0`.** `core`'s live loop always writes a store and computes the HUD reader and harm band.
- **Foot head runs twice per tick:** once in the module, once in the loop for the store.
- **Fleet render GPU:** the PRO 5000 here, the second 4090 in the audit.
- **4090s unlocked** since 10-25.
- **Timing nondeterminism.** The seed matches, but the real-time fleet does not replay exactly, so the bands are wide. With 12
  bodies, castle and course entries are noisy. Under the audit's rates, at most 1 castle entry together with no course entry
  has a probability of about 0.02.
