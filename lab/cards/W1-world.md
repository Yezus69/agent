---
id: W1-world
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The world model learns SM64 from the agent's own recorded play - on a held-out arm, shown eight frames and then only the pads, it predicts the screen 0.3 to 3 s ahead better than assuming nothing changes, and better with the true pads than with another body's pads, and the actor learns to copy the recorded policy's pads
falsifier: at 30,000 updates the predicted frame 3, 6, 15 and 30 ticks ahead is no closer to the true one than the last seen frame; or no closer with the true pads than with shuffled pads at 15 and 30 ticks; or the pad log-loss on the held-out arm stays above 4.5 nats (uniform 8.07); or a non-finite loss or a dead part
primary: held-out open-loop error per token dimension at 3, 6, 15, 30 ticks for the model, the last seen frame, the mean frame, shuffled pads and no frames at all; held-out pad log-loss; reconstruction and KL; per-part gradient and weight norms; updates per second
base_rate: W0-smoke at 300 updates - 15 ticks ahead 0.78 against 0.86 for the last frame, shuffled pads 0.81, pad log-loss 5.08
base_rate_source: R551
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.6
stop: the planned end; a crash
command: |
  D=/home/yezus/agent/runs/lab/O103-dump/20261110-043217
  ~/venvs/gpu/bin/python scripts/learn.py --tapes $D/b09a $D/b09b $D/b33a $D/b67a --test $D/b09d --out $LAB_RUN/fit --steps 30000 --every 2000 --device cuda:2
---
11-10, D065. The first real check of the new learning core: one world-model agent trained end to end (couch/agent/world.py),
fit offline on four arms of the agent's own frozen play recorded this morning (a frame every third tick; the model fills the
ticks between from its own prediction) and read on a fifth. No game is run; no telemetry is used. What it has to show
before any game time is spent on it: that it learns how this world moves and that the pads matter to its predictions.
