---
id: A0-world
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: A quasimetric world model on the fixed DINOv3 tokens (QRL objective, IQE distance, one-pass dynamics of 12-tick own chunks), trained on the agent's own stored play in L8-run and L9-run, learns the time between moments and what its own chunks do well enough to rank the executed chunk above random library chunks for reaching the real state 1.2 s later - the precondition for searching toward the thinker's targets (lab/proposals/2026-11-01-aim-design.md; rebuilt from R006/A26, the one compliant goal-reaching success).
falsifier: On held-out bodies 24-31 of both replays after 20,000 updates - Spearman of d with true elapsed time inside segments below 0.6; or place AUC near (<300 u) vs far (>1,500 u) across bodies below 0.85 (telemetry for evaluation only); or the executed chunk's mean percentile among 63 random library chunks below 0.75, or below 0.70 within 1,000 u of the Chain Chomp's post.
primary: none - an instrument; the four offline lines above
base_rate_source: R006
base_rate: 0
effect: none - an instrument; A26 (09-29) place AUC 0.95/0.89, arrivals 42% vs shuffled 10-12%
exposure_body_hours_per_arm: 0
max_hours: 2
codex_budget_pct: 0
p_success: 0.6
stop: a crash, NaN losses, or the 2-hour cap; otherwise 20,000 updates and the evaluations every 2,500
arms:
  - name: world
    what: the World model trained on bodies 0-23 of L8-run's and L9-run's last 17 minutes of stored own play (tokens and pads at 10 Hz), evaluated on bodies 24-31
command: |
  export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
  R=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $R/L8-run/20261101-041921/front,$R/L9-run/20261101-053858/front --out $LAB_RUN/world --steps 20000 --bs 512 --device cuda:0 --eval-every 2500 > $LAB_RUN/world.log 2>&1
---

Step 0 of the Aim build (D047). The world model is the search's only scorer, so it is checked offline before anything plays.
The data are the only stored own play with tokens and pads at 10 Hz (50 body-hours; the other 240 of L8/L9 have 1-Hz JPEGs only).
Segments are cut at game restarts, sensed deaths and scene jumps (mean token change above 22), so black fades cannot become
wormholes between unrelated places.
