---
id: Q3-body-trace
question: Q3
kind: instrument
author: claude-opus-5-5 (Q3 build session, started from session 60310eeb)
charter: e33685e62074
hypothesis: The D025 command - the experimenting body (couch.agent.body) under gpt-6.1-terra, 8 learning bodies on cuda:0 and 8 shuffled twin bodies on cuda:1, paced lock-step from power-on - closes every link of one thinker step with learning on (ask, plan, step, decisions with logged candidates and propensities, executed chunk equal to the logged one, own-sensed consequences, reached goals, Terra's grade on the next ask, credit up to at, matured rows, updates, a changed ranking) and measures Terra's price in 10 minutes.
falsifier: As an instrument it fails on a traceback, a thinker step that never reaches a graded label, an executed chunk that differs from the logged candidate, an update that never runs, no ranking change after updates, a call to another model, telemetry read by the agent, or the meter rising more than 3 points. Its meter rise, projected to 4 hours, decides whether the learning card runs within its 30 points.
primary: none (an instrument), so the walked step, decisions, experiments and labelled decisions per body-hour, graded steps per body-hour and Terra's share done, answer age p50 and p90, failed calls, frame-to-pad p99, points per body-hour, and one check row (AUCs, gate) per arm at stop
effect: none
base_rate: none for this module; R065 closed the same kind of trace for the pointing module
base_rate_source: R065
exposure_body_hours_per_arm: 1.33
max_hours: 0.5
codex_budget_pct: 3
arms:
  - name: learn
    what: couch.agent.body from runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt (f5 Dyn, foot and flow and the f5_sol reflex frozen; Terra's time-zero notebook), --goals think, learning on, 8 bodies paced lock-step at 10 Hz on cuda:0 with training on cuda:0, fleet on GPU 2, 10 minutes, seed 36001, the R041 lives head, at most 4 Codex calls in flight across both arms, capped at the meter at launch plus 3 points
  - name: control
    what: the same with --shuffle 1 (every controller training label from a random decision of the same arm in its last 30 game-minutes; its thinker sees true outcomes) and --yoke to learn's gate.json, on cuda:1
p_success: 0.6
stop: runs to completion (about 13 minutes); stop for a crash, a breach or the cap
trace: the run logs under runs/lab/Q3-body-trace/
command: |
  P=/home/yezus/agent/runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  A="--learner $P --learner-module couch.agent.body --goals think --points 3 --lives $L --frozen 0 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 8 --minutes 10 --restart-every 30 --seed 36001"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn $A --device cuda:0 --learner-dev cuda:0 > ../learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/drive.py --run ../twin $A --shuffle 1 --yoke ../learn/body/gate.json --device cuda:1 --learner-dev cuda:1 > ../twin.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/bodyread.py .. --out ../curves.json > ../curves.log 2>&1
  ~/venvs/gpu/bin/python scripts/bodytrace.py ../learn --parent $P --out ../trace.json > ../trace.log 2>&1
---

## What it walks (D025)

- One thinker step end to end in the learn arm: the ask that planned it (frames 15/10/5/0 s), the plan, the step's decisions
  (16 candidates, pick, propensity, experiment or not, executed pads equal to the logged candidate's first 10), own-sensed
  consequences (10 and 20 ticks), reached goals (10-50 ticks), Terra's grade on the next ask with `at`, credit up to `at`, the
  `did` relabel, matured rows, updates, and the head's ranking of that decision's candidates before and after training.
- Terra's price: the meter rise over 10 minutes of 16 bodies, projected to the learning card's 4 hours; the learning card runs
  only if the projection is within its 30 points (or with fewer bodies or a longer gap, said before launch).
