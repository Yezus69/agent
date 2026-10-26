---
id: Q3-C0-rebind
question: Q3
kind: instrument
author: claude-opus-5-5 (Q3 build session, started from session 60310eeb)
charter: e33685e62074
hypothesis: scripts/parent3.py --notebook binds R054's time-zero notebook, unchanged and with the same hash, into a q3_parent whose manifest matches the code after the review's fixes (the cadence now holds the camera-turn window), with no Codex call.
falsifier: The notebook's hash differs from R054's (cd42b684...), a Codex call is made, or the checkpoint does not load through couch.agent.two.
primary: none (an instrument), so the notebook hash, the manifest and the parent's sha256
effect: none
base_rate: none
base_rate_source: R054
exposure_body_hours_per_arm: 0
max_hours: 0.1
codex_budget_pct: 0
arms:
  - name: parent
    what: scripts/parent3.py with R054's notebook (runs/lab/Q3-C0-parent/20261026-100300/parent/notebook), f5's Dyn, foot and flow, the f5_sol reflex head, 16 bodies, the adapter's buttons
p_success: 0.95
stop: runs to completion (seconds)
trace: the run log under runs/lab/Q3-C0-rebind/
command: |
  ~/venvs/gpu/bin/python scripts/parent3.py --out ../parent --bodies 16 --notebook /home/yezus/agent/runs/lab/Q3-C0-parent/20261026-100300/parent/notebook > ../parent.log 2>&1
---

## Why

The review of the build (1c578d4) found that the controller's cut detector fires on the hands' own camera turns (about 2
per body-minute on R043's frames, each within 1.2 s of a C-button press) and voided about a third of the answers. A cut
within 1.5 s of an own camera press now counts as a camera turn: Flow carries the target through it, it neither drops an
answer nor ends a try (reflex goals still drop on every cut, exactly as `hands.Hands` does). The window is a cadence
constant, so the parent's manifest changes; the time-zero notebook does not, and R054's is bound again rather than
asking for a new one.
