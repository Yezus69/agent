---
id: Q3-hands0-read
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: The early drop in castle reach in every practice run today (Q3-practice, -2, -3) is already present in the weights right after the 3000-update hindsight pre-training of the actor (hands0.pt), before any online practice.
falsifier: Read with the actor alone (48 bodies x 6 game-minutes, seed 9001, no camera buttons, presses held at 0.75), Q3-practice3 learn's hands0.pt enters the castle before a first death in at least 31 of 48 bodies (the start's 34 minus 3), so the pre-training is not the cause.
primary: Castle, painting-room and BoB entries before a first death, deaths and water share for hands0.pt read with the actor alone.
base_rate_source: R205
base_rate: 0
effect: Q3-practice3 first read 26 castle of 48 against the start's 34; Q3-practice2 actor alone 24 (R206).
exposure_body_hours_per_arm: 0
p_success: 0.6
codex_budget_pct: 0
max_hours: 0.25
stop: The cap.
arms:
  - name: learn
    what: Q3-practice3 learn's hands0.pt (after hands_pre, before play) read with the actor alone
  - name: frozen
    baseline: squirrel_practice_castle
    what: the start read of Q3-practice2 (same protocol, no memory), not re-read
command: |
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --ref hands0_actor=/home/yezus/agent/runs/lab/Q3-practice3/20261029-075639/learn/hands0.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --no-camera 1 --delay 5
---

**Why.** Q3-practice2 measures its primary with the goal engine running at read time; if the engine itself costs castle reach,
the card cannot see what the weights learned. One read of the same checkpoint without the engine separates the two.
