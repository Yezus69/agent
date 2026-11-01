---
id: A0-world5
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: In R318's world model the contrastive negatives come from other lives, so the cheapest cue for them is the HUD (coins, lives), not the place, and cross-life place matching stays at AUC 0.73-0.78; drawing anchors in groups of 8 from one life and contrasting only within the life (time-contrastive), or dropping the contrastive term, removes that cue and lifts cross-life place matching to the 0.85 bar while the time and chunk lines hold.
falsifier: For both arms on held-out bodies 24-31 after 20,000 updates - Spearman of the expected gap with true elapsed time below 0.6; or place AUC near (<300 u) vs far (>1,500 u) across bodies by the expected gap below 0.85 (telemetry for evaluation only); or the executed chunk's mean percentile among 63 random library chunks below 0.75, or below 0.70 within 1,000 u of the post (800 telemetry-chosen held-out anchors). The arm passing more lines is the system's world model; if neither passes place, the near-head probability (R318 0.85-0.87) is used for arrival and the falsifier is recorded as hit.
primary: none - an instrument; the four offline lines for each arm
base_rate_source: R317
base_rate: 0
effect: none - an instrument; R318 (A0-world4) at 7,500 updates Spearman 0.902, chunk 0.795, post 0.688 (526), place 0.732 by gap, 0.847 by near-head
exposure_body_hours_per_arm: 0
max_hours: 2
codex_budget_pct: 0
p_success: 0.45
stop: a crash, NaN losses, or the 2-hour cap; otherwise 20,000 updates per arm and the evaluations every 2,500
arms:
  - name: life
    what: anchors in groups of 8 from one life segment; contrastive negatives only from the same life at least 32 ticks away (cuda:1)
  - name: off
    what: the same without the contrastive term (cuda:2)
command: |
  export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
  R=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $R/L8-run/20261101-041921/front,$R/L9-run/20261101-053858/front --out $LAB_RUN/life --steps 20000 --bs 512 --device cuda:1 --eval-every 2500 --nce life --group 8 > $LAB_RUN/life.log 2>&1 &
  p1=$!
  ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $R/L8-run/20261101-041921/front,$R/L9-run/20261101-053858/front --out $LAB_RUN/off --steps 20000 --bs 512 --device cuda:2 --eval-every 2500 --nce off --group 8 > $LAB_RUN/off.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
---

Step 0 of the Aim build (D047), fifth attempt. Each arm loads both replays (about 34 GB of RAM per arm).
