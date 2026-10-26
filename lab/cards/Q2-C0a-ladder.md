---
id: Q2-C0a-ladder
question: Q2
kind: instrument
author: claude-opus-5-5 (session b16d96a9, Q2 C0'-a)
charter: e33685e62074
hypothesis: scripts/ladder.py (f761dd4) scores the owner's D014 ladder as drive.py's Route stages per body and per life, and on R032 plus audit23 it reproduces R034's counts, giving the f5_dyn reference row.
falsifier: On the two reference runs it disagrees with R034's counts, which are for R032 castle 7 of 12 bodies at any time, 1 before the first death and 10 of 11 deaths on the castle grounds, and for audit23 eval_off_frozen castle 4 of 12, 0 before death and 8 of 9 deaths on the grounds.
primary: per stage (door, castle, painting room, BoB, lawn) bodies reaching it at any time and before the first death, per-life rates by life class with the body-bootstrap design effect, time into the life, the gap after walking into the castle; deaths by level; castle lives that began after a grounds death
effect: none (an instrument; evaluation only)
base_rate: R032 and audit23 (12 bodies x 20 min real time each, f5_dyn thinker off)
base_rate_source: R032
exposure_body_hours_per_arm: 0
max_hours: 1
codex_budget_pct: 0
arms:
  - name: f5_dyn reference
    what: runs/lab/Q1-C2a-hands/20261025-183633/b12 (R032) and runs/audit23/eval_off_frozen, scored separately and pooled
p_success: 0.9
stop: runs to completion (CPU, about a minute)
trace: the run log under runs/lab/Q2-C0a-ladder/
command: |
  ~/venvs/gpu/bin/python scripts/ladder.py /home/yezus/agent/runs/lab/Q1-C2a-hands/20261025-183633/b12 /home/yezus/agent/runs/audit23/eval_off_frozen --hours wall --out ../ladder.json
---

## What the ladder is (lab/QUESTION.md, Q2, "The primary and the evaluator")

The stages are drive.py's Route stages: door (1), castle (2), painting-room area (3), BoB (4), the Chomp's lawn (5). They are
read from telemetry for evaluation only and never reach the agent.

Lives:
- A life ends at a death (health below 0x100 with a nonzero action, the fixed rule of fa974eb) or at a game restart (an
  `events.jsonl` reset after boot).
- A life is a power-on life (the first, or after a restart) or a respawn life (after a death). Q2's pass condition splits on
  these.

Per stage, the scorer reports:
- bodies reaching it at any time and before the first death;
- per-life rates by life class, with a design effect from a body bootstrap;
- the median time into the life;
- the gap from walking into the castle (only lives that entered the castle after they began, so respawns that start inside it
  add no zero gaps).

Also reported: deaths by level, and castle lives that began right after a death on the castle grounds (the drowning warp).

## Limits

- **Restarts:** audit23 ran on the old loop, which kept no `events.jsonl`, so restarts there are taken as none. R032 had none
  after boot.
- **Courtyard:** the courtyard is off the ladder (stage 0). Distinct levels per life are B1's own measure, read in Q2's
  sense rules (C0'-b), not here.
