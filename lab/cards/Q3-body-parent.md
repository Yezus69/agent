---
id: Q3-body-parent
question: Q3
kind: instrument
author: claude-opus-5-5 (Q3 build session, started from session 60310eeb)
charter: e33685e62074
hypothesis: gpt-6.1-terra writes its own time-zero notebook from the brief alone in one REFLECT call (D023 step 1), with the same frozen f5 weights and f5_sol reflex as q3_parent, as the starting notebook of both arms of the D025 run.
falsifier: As an instrument it fails on a traceback, a refused or empty REFLECT answer, a call to another model, or the meter rising more than 1 point. It has no pass bar and changes nothing in lab/baselines.json (no rebind, per the lead session).
primary: none (an instrument), so the notebook's words, the names it uses (course, star, object, by distil.names), and points spent
effect: none
base_rate: none
base_rate_source: R054
exposure_body_hours_per_arm: 0
max_hours: 0.2
codex_budget_pct: 1
arms:
  - name: parent
    what: scripts/parent3.py --model gpt-6.1-terra, the f5 Dyn, foot and flow and the f5_sol reflex head as in q3_parent, one REFLECT call on the brief alone at medium effort, capped at the meter plus 1 point
p_success: 0.9
stop: runs to completion (about 2 minutes); stop for a crash or the cap
trace: the run log under runs/lab/Q3-body-parent/
command: |
  ~/venvs/gpu/bin/python scripts/parent3.py --model gpt-6.1-terra --points 1 --out ../parent > ../parent.log 2>&1
---

## Why

D025 runs the experimenting body under Terra's commands tonight. D023 said Terra writes its own time-zero notebook (one REFLECT on
the brief alone); both arms start from that copy. Sol's R054 notebook stays C0-a's reference.
