---
id: A0-world4
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: R317's supervised world model with its gap classifier trained only on pairs from the same life (never "other life = far", which taught it to tell lives apart by their HUDs) keeps its time and chunk lines (Spearman 0.897, chunk percentile 0.806) and also matches places across lives, so thinker targets and landmarks from other lives become reachable.
falsifier: On held-out bodies 24-31 of both replays after 20,000 updates - Spearman of the expected gap with true elapsed time inside segments below 0.6; or place AUC near (<300 u) vs far (>1,500 u) across bodies below 0.85 (telemetry for evaluation only); or the executed chunk's mean percentile among 63 random library chunks below 0.75, or below 0.70 within 1,000 u of the Chain Chomp's post.
primary: none - an instrument; the four offline lines above
base_rate_source: R317
base_rate: 0
effect: none - an instrument; R317 Spearman 0.897, chunk percentile 0.806 (post 0.705 on 22 anchors), place AUC 0.546; R316 place AUC 0.894
exposure_body_hours_per_arm: 0
max_hours: 2
codex_budget_pct: 0
p_success: 0.5
stop: a crash, NaN losses, or the 2-hour cap; otherwise 20,000 updates and the evaluations every 2,500
arms:
  - name: world
    what: the World model trained on bodies 0-23 of L8-run's and L9-run's last 17 minutes of stored own play (tokens and pads at 10 Hz), evaluated on bodies 24-31
command: |
  export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
  R=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $R/L8-run/20261101-041921/front,$R/L9-run/20261101-053858/front --out $LAB_RUN/world --steps 20000 --bs 512 --device cuda:0 --eval-every 2500 > $LAB_RUN/world.log 2>&1
---

Step 0 of the Aim build (D047), fourth attempt (R315 broken; R316 quasimetric chunk dynamics collapsed; R317 time and chunks pass,
places across lives fail). The near-post chunk line is now read on up to 800 held-out anchors chosen by evaluation-only telemetry.
