---
id: W0-smoke
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The new agent core (couch/agent/world.py - a world model, an actor, two critics and an ensemble, trained end to end) runs on recorded SM64 play - losses fall within 300 updates, nothing is non-finite, and the update rate is known
falsifier: a crash, a non-finite loss, a reconstruction loss that does not fall, under 2 updates a second
primary: updates per second, the losses at 100, 200, 300, per-part gradient norms
base_rate: none - a plumbing pass
base_rate_source: R551
max_hours: 0.2
codex_budget_pct: 0
p_success: 0.7
stop: the planned end; a crash
command: |
  D=/home/yezus/agent/runs/lab/O103-dump/20261110-043217
  ~/venvs/gpu/bin/python scripts/learn.py --tapes $D/b09a --test $D/b09d --out $LAB_RUN/fit --steps 300 --every 100 --device cuda:2
---
11-10, D065 (the owner handed the codebase over; the launcher is used as a tool). A plumbing pass of the new learner on one
recorded arm of frozen play: the recording has a frame every third tick, the model fills the ticks between from its own
prediction. No game is run.
