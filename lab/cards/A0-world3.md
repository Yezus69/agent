---
id: A0-world3
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: A world model of three supervised parts on the fixed DINOv3 tokens - a temporal-contrastive place embedding (positives 1.2 s apart), a classifier of the time gap between two own moments (log2 bins to 51 s, and "far"), and chunk dynamics that predict the embedding 1.2 s after a 12-tick own chunk, with the gap classifier also trained on the predicted embeddings - learns what the agent's own chunks do well enough to rank the executed chunk above random library chunks for reaching the real state 1.2 s later, where R316's quasimetric collapsed.
falsifier: On held-out bodies 24-31 of both replays after 20,000 updates - Spearman of the expected gap with true elapsed time inside segments below 0.6; or place AUC near (<300 u) vs far (>1,500 u) across bodies below 0.85 (telemetry for evaluation only); or the executed chunk's mean percentile among 63 random library chunks below 0.75, or below 0.70 within 1,000 u of the Chain Chomp's post.
primary: none - an instrument; the four offline lines above
base_rate_source: R316
base_rate: 0
effect: none - an instrument; R316 Spearman 0.654, chunk percentile 0.486, place AUC 0.894; JEPA v2 executed vs shuffled chunk AUC 0.843 at 1 s (R010)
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

Step 0 of the Aim build (D047), third attempt (R315 broken, R316 quasimetric chunk dynamics collapsed to the identity).
