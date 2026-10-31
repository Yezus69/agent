---
id: L0-fit
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The new agent's three offline pieces fit from data already on disk - a screen reader for the coin, star and lives counters from about 13,000 frames the thinker labelled earlier, a place sense trained only on which of the agent's own frames are close in time, and a warm-start copy of the old agent's own pad choices from its replay.
falsifier: Held-out exact reads below 0.95 for lives or stars, or below 0.90 for coins while the counter is shown; the place sense no better than chance at telling a frame 1 s later from other frames; warm-start held-out accuracy no better than repeating the previous pad.
primary: none - an instrument; held-out read accuracy, place-pair accuracy and warm-start held-out accuracy in fit.jsonl
p_success: 0.7
max_hours: 1.5
codex_budget_pct: 0
stop: when the three fits finish; earlier only for a crash
command: |
  ~/venvs/gpu/bin/python scripts/lean_fit.py --out $LAB_RUN/fit --device cuda:0 > $LAB_RUN/fit.log 2>&1
---

Owner override D040 (10-31 evening): build a simpler complete agent aimed at all stars. Telemetry is not read anywhere in this card.
The reader is the existing HUD head architecture (couch/agent/hud.py) refit on every labelled frame on disk; the place sense is a
temporal-contrastive net on the q4_pay_learn replay's tokens (positives 0.1-1 s apart in the same life), with its cell radius set
from its own 3-s pair distances; the warm start is behaviour cloning of the old agent's executed pads on the same replay, with a
learned keep-pressing head in place of the fixed 0.75 hold.
