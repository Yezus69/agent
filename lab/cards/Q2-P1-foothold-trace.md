---
id: Q2-P1-foothold-trace
question: Q2
kind: instrument
author: claude-opus-5-5 (builder of the foothold pre-check; the owner approved the offline pre-check only, 10-26)
charter: e33685e62074
hypothesis: scripts/foothold.py, the exact pre-check command of Q2-P1-foothold on a small subset (one store, bodies 0-7, 300 updates per arm), runs end to end on own senses only, and its log walks one real forced chunk from the store to a changed ranking - chunk, label, stored row, update, ranking.
falsifier: A traceback; the walked chunk's store pads differ from the reproduced generator stream or its trace src is not 3 on every tick (shifted by one); its stored chunk, goal patch or tokens differ from the store's rows; the update leaves the pair's ranking unchanged; any gate value missing; a telemetry column read; the sheet (up to 12 rows, one per chunk cluster) shows a goal that is not under a foot that stands again.
primary: none (an instrument), so the trace links, row and pair counts, the gate values on this subset (not read as a result) and minutes per stage
effect: none
base_rate: none (an instrument; R050 was the first run, this one follows the gate (b) weight guard and the reporting fixes)
base_rate_source: none
exposure_body_hours_per_arm: 0
max_hours: 1
codex_budget_pct: 0
arms:
  - name: learn
    what: the foothold critic (InfoNCE, executed chunk vs 63 matched generator draws), seeds 0 and 1
  - name: frozen
    baseline: q2_parent_sol
    what: Dyn's own planner cost on the same 64 candidates
  - name: control
    what: the pad-swapped twin (each executed chunk replaced by one fixed matched draw at the same state) and the one-decision shift arm
p_success: 0.8
stop: runs to completion; stop for a crash
trace: the run log under runs/lab/Q2-P1-foothold-trace/
command: |
  ~/venvs/gpu/bin/python scripts/foothold.py --out .. --stores Q2-C1-trace/20261026-012759/learn --bodies 0-7 --steps 300 --device cuda:0
---

The only differences from Q2-P1-foothold's command are `--stores` (one store), `--bodies 0-7` (held-out bodies 3 and 7,
validation body 2) and `--steps 300` (Q2-P1-foothold runs 4000 with early stopping on validation every 50). No game runs and nothing is written outside the launch directory.
