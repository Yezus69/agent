---
id: A0-world6
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: R319's world model resolves places across lives only coarsely (other-life frames under 100 u from a target read cosine 0.72, 300-600 u read 0.695; cross-life steering correlation 0.16 by the gap head, 0.25 by cosine) because inside a life the screen's counters work as a clock, so its time-gap head separates revisits of one spot by reading them; a world model that ignores the screen's edge bands, where games keep counters (the same crop for every game), keeps its within-life lines and resolves places across lives finely enough to steer.
falsifier: For the better arm on held-out bodies 24-31 after 20,000 updates - fine place AUC across lives (<100 u vs 300-600 u, telemetry for evaluation only) by cosine below 0.70, or cross-life steering below a rank correlation of 0.35 between the predicted change after the executed chunk and the true change in distance to another life's goal frame (R319's model 0.25 by cosine, 0.16 by gap), or the within-life lines below R319's bars (time Spearman 0.6, chunk percentile 0.75).
primary: none - an instrument; fine cross-life place AUC and cross-life steering correlation
base_rate_source: R319
base_rate: 0
effect: none - an instrument; R319 coarse place AUC 0.875, fine cosine ~0.5 (0.72 vs 0.695 medians), steering 0.16/0.25
exposure_body_hours_per_arm: 0
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: a crash, NaN losses, or the 2-hour cap; otherwise 20,000 updates per arm and the evaluations every 5,000
arms:
  - name: top2
    what: the world model with the top 2 token rows (32 of 240 pixels) zeroed at its input (cuda:1)
  - name: top4b1
    what: the top 4 rows and the bottom row zeroed (cuda:0)
command: |
  export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
  R=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $R/L8-run/20261101-041921/front,$R/L9-run/20261101-053858/front --out $LAB_RUN/top2 --steps 20000 --bs 512 --device cuda:1 --eval-every 5000 --nce off --edge-top 2 > $LAB_RUN/top2.log 2>&1 &
  p1=$!
  ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $R/L8-run/20261101-041921/front,$R/L9-run/20261101-053858/front --out $LAB_RUN/top4b1 --steps 20000 --bs 512 --device cuda:0 --eval-every 5000 --nce off --edge-top 4 --edge-bottom 1 > $LAB_RUN/top4b1.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
---

After A2-run showed search toward other lives' frames no better than the habit, this tests the first general cause of the coarse
cross-life place sense. The evaluator now also reports fine cross-life place AUC and cross-life steering (R319's gate only tested
reaching the agent's own future, the easy within-life case).
