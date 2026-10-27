---
id: Q3-reference-sense
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The agent's thinker can identify a persistent local scene landmark and visible body across exact own-play clips, supplying local relative-motion labels even when the commanded destination is absent.
falsifier: Fewer than10/12 development clips have correct acceptance or rejection, fewer than6/12 yield usable geometry, an accepted landmark switches identity, or an invented body projection or mismatched frame is admitted.
primary: Independent looked-at precision and usable clips per12; identity of landmark/body and approximate12px localization tolerance at320x240; full-resolution versus thumbnail evidence separated.
base_rate: R093 fixed command-point supply2/12; R095 region supply4/12 with one identity failure. Body boxes plausible34/35 non-null in R093.
base_rate_source: R093, R095
effect: A local dynamics teaching signal, not goal completion. No navigation goal changes and no progress claim.
max_hours: 0.5
codex_budget_pct: 1
p_success: 0.65
stop: Twelve retained clips answered, integrity or spending failure, or30minutes. No game, real-label update or timing run.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m scripts.outcome_sense /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --source /home/yezus/agent/runs/lab/Q3-motor-sense/20261027-095148/sensors --out ../sensors --count 12 --points 1 --reference > ../sensors.log 2>&1
---

Prior tracking search: DIS flow3.6px at0.5s versus DINO matching20px, with longer-window drift; projected Foot and repeated semantic pointer selection failed R088. Material difference: visible body boxes and a visually distinguished stationary local reference chosen from the agent's own frames. The reference is a coordinate system for learning observed local consequences, never a developer-selected game outcome, target replacement or reward. Hindsight label selection cannot enter the predecision state beyond features from the first frame. Held validation follows under an unchanged prompt; future control requires a matched action-conditioned predictor and gameplay test.
