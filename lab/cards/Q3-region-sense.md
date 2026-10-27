---
id: Q3-region-sense
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The asynchronous thinker can measure a visible named target region relative to the controlled body's visible box across exact own-play frames, rejecting absent or ambiguous correspondence instead of treating pointer confidence as truth.
falsifier: Fewer than 10 of 12 development clips have correct acceptance or rejection, fewer than 6 yield usable geometry, any accepted clip changes physical target identity or projects the body onto an invisible surface, or exact-frame provenance is lost. Development results do not validate the sensor; a fresh held card must pass before a fleet.
primary: Independent looked-at joint body and target-region geometry, rejected-clip reasons and usable clips over all 12 selected clips; full-resolution and thumbnail evidence reported separately.
base_rate: R088 at most3/12 joint target/body triplets correct under the old pointer/foot signal.
base_rate_source: R088
effect: Repair outcome-label identity and explicit visibility; screen-relative geometry is not ground contact or gameplay progress.
max_hours: 0.5
codex_budget_pct: 1
p_success: 0.55
stop: Twelve retained clips answered, first integrity or spending failure, or30 minutes. No new game or optimizer updates. Terra medium with two workers, no fallback.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m scripts.outcome_sense /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --source /home/yezus/agent/runs/lab/Q3-motor-sense/20261027-095148/sensors --out ../sensors --count 12 --points 1 --region > ../sensors.log 2>&1
---

Material difference from R088: the intended target region is matched across the clip and its actually visible area is outlined; the controlled body is its visible bounding-box center, including swimming and airborne poses. Null is explicit. This uses the existing permitted thinker on its own experience, without human training labels, routes, coordinates supplied by the developer, or telemetry. Reviewer inspection evaluates the instrument only. The prompt and exact selection are recorded before calls. Future labels must never enter the preceding controller state.

The signal is the screen distance to the visible region, zero inside. It is not physical distance or contact; camera-only changes and zero-distance labels are reported, not called progress. The fixed-point development instrument emitted only2/12 because most targets name extended surfaces. Region identity stays fixed, while the closest point may move as required by a set-distance measure. No developer annotation becomes a label.

No game starts before both the visual sense and complete duration recording are validated. A passed development instrument is insufficient: Q3-outcome-held uses a fixed fresh sample. The current fast pointer/foot and motor choices remain disabled as sources of validated motor labels. Supply, runtime cost and frozen gameplay comparisons remain necessary.
