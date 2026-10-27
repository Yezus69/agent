---
id: Q3-reference-final
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: At the controller's0.3s replanning horizon, exact full-resolution own frames retain sufficient persistent scene reference and visible body evidence for reliable local motor-consequence labels.
falsifier: Fewer than22/24 fresh clips correctly accepted or rejected, accepted geometry precision below0.9, fewer than12usable clips, any accepted absent reference/body projection, or a timing mismatch. Uncertain counts as incorrect. Prompt and correspondence veto remain unchanged from the development instrument.
primary: Joint visible-body/landmark geometry precision within approximately12px, acceptance/rejection accuracy and usable supply per24 clips at exact t,t+1,t+3. Nonzero local motion and source-body counts reported.
base_rate: R096 development6/12usable; subsequent1s held run7/24, below12required. Long-window result remains a failed instrument.
base_rate_source: R096
effect: Validate a0.1-0.3s retrospective local motion sense. No contact, task completion or gameplay claim.
max_hours: 0.75
codex_budget_pct: 0
p_success: 0.65
stop: Twenty-four clips answered, integrity/spending failure, or45minutes. No game, training or timing benchmark.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m pytest -xq couch/tests/test_action_history.py --basetemp=../pytest --junitxml=../tests.xml > ../tests.log 2>&1 &&
  ~/venvs/gpu/bin/python -m scripts.outcome_sense /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --source /home/yezus/agent/runs/lab/Q3-motor-sense/20261027-095148/sensors --out ../sensors --count 24 --held --seed 20261030 --points 2 --reference --horizons 0,1,3 --full-only --exclude /home/yezus/agent/runs/lab/Q3-reference-held/20261027-104231/sensors/selection.json --track --exclude /home/yezus/agent/runs/lab/Q3-reference-short/20261027-104834/sensors/selection.json --reuse /home/yezus/agent/runs/lab/Q3-reference-track-held/20261027-110107/sensors/labels.jsonl > ../sensors.log 2>&1
---

This changes the sampling horizon and requires original320x240 images. It does not lower the accuracy or supply bar. The sensor prompt/model and geometry parser are unchanged. Exact-image availability is determined before seeded selection and without inspecting pixels or telemetry. The sample excludes all24 original R088 cases and all24 one-second held cases. Frame availability and body counts limit the scope of this validation and are reported; thumbnail or longer-window claims remain invalid. A retrospective landmark cannot become a replacement navigation goal or a future feature in the preceding state.

Fresh sample validates the composite thinker-plus-pixel-correspondence sensor. All72 previously selected clips are excluded before fixed-seed selection. Exact full-resolution availability is the only additional inclusion criterion. Preserve every raw answer, veto residual and rejection. Both accepted and rejected cases receive independent visual review.

The prior held run collected raw labels under a known-broken local pixel veto. Root and reviewer kept its images and answers unseen while a separate synthetic wrong-point/shifted-frame falsifier exposed missing photometric agreement. Corrected code was frozen at b3e7e48 before any held visual review. This card reuses the identical24 raw answers, no new calls, and additionally requires forward and reverse LK mean absolute pixel residual <=20/255. Earlier2px roundtrip/8px displacement/min-eigenvalue0.001 bars are unchanged. This is the first held visual evaluation of the corrected composite; all original outputs remain evidence.
