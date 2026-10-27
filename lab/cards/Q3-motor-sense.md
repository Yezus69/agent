---
id: Q3-motor-sense
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The retained visual pointer and foot sense can identify the same target and controlled body before and after a short executed action window, sufficiently accurately to supply local motor-consequence labels.
falsifier: Fewer than 10 of 12 randomly sampled held-out triplets identify the same visible target and body at all three frames, any apparent timing alignment uses a nearest rather than exact frame, or missing/absent targets are silently accepted as valid from confidence alone. Motion-stress cases are reported separately.
primary: Looked-at exact-frame triplets at t, t+4 and t+10, 6 randomized examples per held body, plus 12 largest target-motion cases; correct, wrong, absent and uncertain counts.
base_rate: R085 visible named-point hit within32px was59.27%; absent-target calibration unresolved. R087 found no useful motor-choice contribution and mismatched executed action windows.
base_rate_source: R085, R087
effect: Validate a local visual consequence instrument before any optimizer work, not establish learning or gameplay improvement.
max_hours: 0.1667
codex_budget_pct: 0
p_success: 0.3
stop: Exact extraction and sheets complete, any integrity error, or ten minutes. One GPU for frozen pointer inference only; no optimizer, game, thinker or timing measurement.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m scripts.motor_sense /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --out ../sensors --device cuda:0 > ../sensors.log 2>&1
---

The owner explicitly requested executed-action credit repair and a consequence-to-choice test before another fleet run. The motion label must follow the target as the camera moves. This card tests whether the current pointer supplies that label before fitting it. No feedback from evaluator telemetry is read.

The frozen final published pointer uses later own experience. These reconstructions are a prospective sensor instrument on recorded experience, not a claim about what the historical controller knew. Full-resolution images are used only when recorded at the requested tick; otherwise exact stored thumbnails are marked. Ambiguous thumbnails count as uncertain, not correct. No action or outcome is selected based on the inspection.
