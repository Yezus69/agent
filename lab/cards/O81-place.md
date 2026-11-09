---
id: O81-place
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: A place embedding trained only on the agent's own play (moments 0.1-3 s apart in one life must be closer than moments from other lives and times; InfoNCE on the trunk state) tells the same ground apart from distant ground across different lives and bodies, as R316's quasimetric model did on tokens - so rarity measured in it means new ground, not new camera views
falsifier: on the held-out O72-read windows, place AUC (pairs from different lives or bodies, true distance under 300 units vs over 1,500, telemetry for evaluation only) below 0.85 after 6,000 updates
primary: held-out place AUC; train AUC and loss beside it
base_rate: R316 0.894 on tokens (its run and data are no longer on disk); whole-frame embedding rarity steered nothing in O80's first 30 minutes
base_rate_source: R316
max_hours: 0.5
codex_budget_pct: 0
p_success: 0.5
stop: a crash or NaN loss; otherwise 6,000 updates
command: |
  export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
  R=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/place_fit.py $LAB_RUN/place $R/O68-evolve $R/O72-read $R/O73-learn $R/O74-learn $R/O76-swap --steps 6000 --dev cuda:2 > $LAB_RUN/place.log 2>&1
---
11-09 day, 0 Codex, no teacher, judge or LLM; owner override D061. O80's first 30 minutes: steering by rarity of the
whole-frame view moved no body toward the mountain (time within 5,000 units of the summit 0.2 percent vs 0.7 for the usual
engine), as R193 predicted - views alias places. The agent's LLM-named place head is no anchor either (on the star windows
'White slope' fires at median height 110, 7,600 units from the summit; 'Title screen' fires in the course). The one place
sense in the record that passed across lives is R316's (AUC 0.894), whose run is gone, so it is refit here on the trunk states
saved in the 22 own star windows (66 body columns, about 22 body-h), training on 8 runs and testing on O72-read's.
Trains on the PRO 5000 beside O80 (no timing read).
