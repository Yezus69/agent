---
id: Q3-reference-track
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: A generic forward/back pixel correspondence veto rejects inferred or occluded landmarks while retaining enough short-window labels; development only, fresh held validation remains required.
falsifier: Fewer than22/24 development clips correctly accepted or rejected, accepted geometry precision below0.9, fewer than12usable clips, any accepted absent reference/body projection, or a timing mismatch. Uncertain counts as incorrect. Prompt remains unchanged from R096.
primary: Joint visible-body/landmark geometry precision within approximately12px, acceptance/rejection accuracy and usable supply per24 clips at exact t,t+1,t+3. Nonzero local motion and source-body counts reported.
base_rate: R096 development6/12usable; subsequent1s held run7/24, below12required. Long-window result remains a failed instrument.
base_rate_source: R096
effect: Validate a0.1-0.3s retrospective local motion sense. No contact, task completion or gameplay claim.
max_hours: 0.75
codex_budget_pct: 0
p_success: 0.8
stop: Twenty-four clips answered, integrity/spending failure, or45minutes. No game, training or timing benchmark.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m scripts.outcome_sense /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --source /home/yezus/agent/runs/lab/Q3-motor-sense/20261027-095148/sensors --out ../sensors --count 24 --held --seed 20261029 --points 2 --reference --horizons 0,1,3 --full-only --exclude /home/yezus/agent/runs/lab/Q3-reference-held/20261027-104231/sensors/selection.json --track --reuse /home/yezus/agent/runs/lab/Q3-reference-short/20261027-104834/sensors/labels.jsonl > ../sensors.log 2>&1
---

This changes the sampling horizon and requires original320x240 images. It does not lower the accuracy or supply bar. The sensor prompt/model and geometry parser are unchanged. Exact-image availability is determined before seeded selection and without inspecting pixels or telemetry. The sample excludes all24 original R088 cases and all24 one-second held cases. Frame availability and body counts limit the scope of this validation and are reported; thumbnail or longer-window claims remain invalid. A retrospective landmark cannot become a replacement navigation goal or a future feature in the preceding state.

Raw short-window sense has two HUD-occluded references, rows79/361; they remain failed evidence. This instrument reuses all24 raw answers without new calls, applies one generic pixels-only veto, and preserves original coordinates and outputs. Reject forward/back error over2px, failed min-eigenvalue0.001 track, or discrepancy over8px with the independent visual label on either frame transition. Thresholds are fixed before reading this result. No human coordinates, HUD rectangles, game-specific rule or telemetry. A fresh sample must validate the final composite sensor.

After the first development failure, initialize forward and reverse local pixel searches from the independent per-frame visual points. This changes search initialization, not the2px/8px acceptance thresholds. It addresses the measured large-shift failures; raw labels remain unmodified. Fresh held validation is still required.

The initialized pyramid still returned the same10/24. The next development trace uses full-resolution local refinement (maxLevel0), because independent visual endpoints already locate the matching neighborhood; pyramid coarsening was discarding tiny landmarks. The fixed2px/8px tests and fresh held bar remain unchanged.
