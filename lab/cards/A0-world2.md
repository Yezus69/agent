---
id: A0-world2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With half its goals drawn from the same trajectory 0.1-30 s ahead and segments cut only at black or white frames, restarts and extreme jumps (R315's two defects fixed), the quasimetric world model on fixed DINOv3 tokens learns the time between own moments and what its own 12-tick chunks do well enough to rank the executed chunk above random library chunks for reaching the real state 1.2 s later - the precondition for searching toward the thinker's targets (lab/proposals/2026-11-01-aim-design.md; rebuilt from R006/A26).
falsifier: On held-out bodies 24-31 of both replays after 20,000 updates - Spearman of d with true elapsed time inside segments below 0.6; or place AUC near (<300 u) vs far (>1,500 u) across bodies below 0.85 (telemetry for evaluation only); or the executed chunk's mean percentile among 63 random library chunks below 0.75, or below 0.70 within 1,000 u of the Chain Chomp's post.
primary: none - an instrument; the four offline lines above
base_rate_source: R315
base_rate: 0
effect: none - an instrument; R315 (defective) Spearman 0.61, chunk percentile 0.51, place AUC 0.74; A26 (09-29) place AUC 0.95/0.89
exposure_body_hours_per_arm: 0
max_hours: 2
codex_budget_pct: 0
p_success: 0.55
stop: a crash, NaN losses, or the 2-hour cap; otherwise 20,000 updates and the evaluations every 2,500
arms:
  - name: world
    what: the World model trained on bodies 0-23 of L8-run's and L9-run's last 17 minutes of stored own play (tokens and pads at 10 Hz), evaluated on bodies 24-31
command: |
  export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
  R=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $R/L8-run/20261101-041921/front,$R/L9-run/20261101-053858/front --out $LAB_RUN/world --steps 20000 --bs 512 --device cuda:0 --eval-every 2500 > $LAB_RUN/world.log 2>&1
---

Step 0 of the Aim build (D047), second attempt after R315. The world model is the search's only scorer, so it is checked offline
before anything plays. The data are the only stored own play with tokens and pads at 10 Hz (50 body-hours).
