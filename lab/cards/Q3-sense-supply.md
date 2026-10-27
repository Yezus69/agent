---
id: Q3-sense-supply
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The corrected composite visual sense yields enough verified0.3-1.0s local motion labels from a larger four-body sample, with identical-frame controls bounding invented motion, to support a real own-experience motor test.
falsifier: Fewer than30 usable normal clips, fewer than6 per source body, accepted geometry precision below0.9 in the independent audit, any accepted absent/switched reference or invented body projection, fewer than8 accepted duplicate controls, or any accepted identical-frame control showing more than6px relative-motion change. An integrity or timing mismatch is also broken.
primary: Usable labels over192 normal clips, their body distribution, coarse joint geometry precision and absence/switch errors; relative-motion distributions at0.3/1.0s against12 identical-frame controls. No gameplay rate is claimed.
base_rate: Corrected held24 produced10 usable labels with10/10 plausible geometry, below its planned12; source was one body. Its0.3s median displacement23.04px; only5/10 exceeded24px. Earlier1s sense without correspondence emitted7/24. This card uses those measured yields to size exposure, not lower accuracy.
base_rate_source: R097, R103
effect: Obtain at least30 valid labels at longer measured motion scale across4 bodies, keeping the90%/zero-absent acceptance requirements and final correspondence thresholds fixed. A larger exposure replaces the failed50%-yield hypothesis; no earlier card is reclassified as passed.
max_hours: 1.5
codex_budget_pct: 4
p_success: 0.6
stop: All192 normal and12 identical-frame controls completed; first integrity/spending failure; account meter53 ceiling or90minutes. Two Terra-medium calls in flight; no fallback, game, training or timing benchmark.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m scripts.motor_samples /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --out ../samples --per-body 48 --seed 641031 --exclude /home/yezus/agent/runs/lab/Q3-motor-sense/20261027-095148/sensors/sensor.json --exclude /home/yezus/agent/runs/lab/Q3-reference-held/20261027-104231/sensors/selection.json --exclude /home/yezus/agent/runs/lab/Q3-reference-short/20261027-104834/sensors/selection.json --exclude /home/yezus/agent/runs/lab/Q3-reference-final/20261027-110524/sensors/selection.json > ../samples.log 2>&1 &&
  ~/venvs/gpu/bin/python -m scripts.outcome_sense /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --source ../samples --out ../sensors --count 192 --held --seed 641032 --points 4 --cap 53 --reference --horizons 0,3,10 --full-only --track --duplicates 12 > ../sensors.log 2>&1
---

The192 clips are balanced across bodies0..3, selected from their own randomized actions by fixed seed and exact full-resolution image availability. Every previously inspected/called clip is excluded by body and tick. No telemetry, grades, observed outcome, model confidence or human label selects the source. Source pads at each exact tick are saved, including the already-staged first pad and actual interruptions. Inputs for a future motor trace must come only from the first observation and known staged pad, never future frames.

The final composite is frozen: unchanged local-reference prompt; original-resolution LK initialized from visual endpoints; min eigenvalue0.001, roundtrip<=2px, label discrepancy<=8px, both-direction mean absolute image residual<=20/255. It abstains instead of inventing hidden references. The landmarks are dynamics references, never substituted navigation goals or rewards. All accepted normal clips and all duplicates receive independent visual review; a fixed first12 rejected normal clips are reviewed as a rejection diagnostic. No reviewer geometry enters training.

Identical-frame controls duplicate only the first source image across all three nominal timestamps. They are explicitly marked and never admitted to real motor replay. At most6px false relative motion is allowed in any accepted control; this measures internal consistency, not systematic visual bias. Report normal displacements above6,12,24px; do not erase small changes or select only large effects for learning. At the observed roughly0.29-0.42 yield,192 clips expect56-80 accepted labels, comfortably beyond the30-label floor. These are instrument labels, not independent gameplay events and not a B1 power calculation. Frozen learner testing still requires its own trace and controls.
