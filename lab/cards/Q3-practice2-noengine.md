---
id: Q3-practice2-noengine
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Q3-practice2's drop in frozen castle reach (37 -> 25-26 of 48 at its first two checkpoints, the shuffled twin 23) comes from running the goal engine at read time, not from what the weights learned, so the same learner checkpoint read with the actor alone reaches the castle about as often as the start.
falsifier: Read with the actor alone (no goal memory; presses held at 0.75, no camera buttons, 48 bodies x 6 game-minutes, seed 9001, evaluator telemetry only), learn u80689 enters the castle before a first death in fewer than 31 of 48 bodies (the start read 37 minus 6).
primary: Castle, painting-room and BoB entries before a first death, deaths and water share for learn u80689 read with the actor alone, beside its engine read (26/21/0) and the start (37/27/0).
base_rate_source: R205
base_rate: 0
effect: Q3-practice2 watch.jsonl - engine reads 25-26 castle of 48 against the start's 37.
exposure_body_hours_per_arm: 0
p_success: 0.6
codex_budget_pct: 0
max_hours: 0.25
stop: The cap.
arms:
  - name: learn
    what: Q3-practice2 learn's checkpoint u80689 read with the actor alone
  - name: frozen
    baseline: squirrel_practice_castle
    what: the start read of Q3-practice2 (same protocol, no memory), not re-read
command: |
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --ref learn_u80689_actor=/home/yezus/agent/runs/lab/Q3-practice2/20261029-072419/learn/ckpt_u80689.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --no-camera 1 --delay 5
---

**Why.** Q3-practice2 measures its primary with the goal engine running at read time; if the engine itself costs castle reach,
the card cannot see what the weights learned. One read of the same checkpoint without the engine separates the two.
