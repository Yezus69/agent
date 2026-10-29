---
id: Q3-practice5-hybrid
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Q3-practice5's loss of frozen castle reach with a frozen actor (37 -> 25 of 48 at its first checkpoint, goals set on only 9 percent of ticks) comes from the world model that the frozen actor reads continuing to train, not from the hands or the goal engine, so R177's own world model and actor with practice5's trained hands and the same frozen goal memory reach the castle about as often as the start while keeping the course entries.
falsifier: Read with the goal engine (practice5 learn's frozen memory at u79435; presses held at 0.75, no camera buttons, 48 bodies x 6 game-minutes, seed 9001, evaluator telemetry only), the hybrid (R177 learner.pt with hands and gproj from practice5 learn u79435) enters the castle before a first death in fewer than 31 of 48 bodies.
primary: Castle, painting-room and BoB entries before a first death, deaths and water share for the hybrid, beside practice5 learn u79435 (25/18/3) and the start (37/27/0).
base_rate_source: R210
base_rate: 0
effect: Q3-practice5 learn u79435 - castle 25, painting room 18, BoB 3 of 48 against the start's 37, 27, 0.
exposure_body_hours_per_arm: 0
p_success: 0.5
codex_budget_pct: 0
max_hours: 0.25
stop: The cap.
arms:
  - name: learn
    what: the hybrid checkpoint read with practice5 learn's goal memory at u79435
  - name: frozen
    baseline: squirrel_practice_castle
    what: Q3-practice5's start read (not re-read)
command: |
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --ref hybrid_u79435=/home/yezus/agent/runs/lab/Q3-practice5-hybrid/hybrid_u79435.pt@/home/yezus/agent/runs/lab/Q3-practice5-hybrid/practice_u79435.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --no-camera 1 --delay 5
---

**Why.** A frozen actor is a frozen habit only if what it reads is frozen too; practice5's learner keeps training the world model,
so the actor's inputs shift under it. Swapping the world model and actor back to R177's, while keeping the hands and memory the
practice produced, separates the two causes in one read.
