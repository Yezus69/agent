---
id: A0-world7
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Contrasting moments against other lives taught the HUD instead of the place while the counters were visible (R317, R318: cross-life place AUC 0.67-0.77); with the screen's top band cropped (A0-world6), the same cross-life contrast can no longer use the counters and has to separate other lives by what they show, so it lifts cross-life place resolution and steering above R319's model (fine cosine 0.766, steering 0.216 by cosine).
falsifier: For the better arm on held-out bodies 24-31 after 20,000 updates - cross-life steering by cosine below 0.35 (rank correlation of the predicted change after the executed chunk with the true change in distance to another life's goal frame), or fine place AUC by cosine (<100 u vs 300-600 u across lives) below 0.80, or the within-life lines below R319's bars (time Spearman 0.6, chunk percentile 0.75).
primary: none - an instrument; cross-life steering and fine place AUC
base_rate_source: R319
base_rate: 0
effect: none - an instrument; R319 under the same evaluator fine cosine 0.766, steering cosine 0.216, gap 0.176
exposure_body_hours_per_arm: 0
max_hours: 2
codex_budget_pct: 0
p_success: 0.25
stop: a crash, NaN losses, or the 2-hour cap; otherwise 20,000 updates per arm and the evaluations every 5,000
arms:
  - name: crop_batch8
    what: top 2 token rows cropped; contrastive term over the whole batch (anchors in groups of 8 from one life) (cuda:1)
  - name: crop_batch1
    what: the same with anchors drawn independently, so nearly every negative comes from another life (cuda:0)
command: |
  export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
  R=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $R/L8-run/20261101-041921/front,$R/L9-run/20261101-053858/front --out $LAB_RUN/crop_batch8 --steps 20000 --bs 512 --device cuda:1 --eval-every 5000 --nce batch --group 8 --edge-top 2 > $LAB_RUN/crop_batch8.log 2>&1 &
  p1=$!
  ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $R/L8-run/20261101-041921/front,$R/L9-run/20261101-053858/front --out $LAB_RUN/crop_batch1 --steps 20000 --bs 512 --device cuda:0 --eval-every 5000 --nce batch --group 1 --edge-top 2 > $LAB_RUN/crop_batch1.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
---

Second test of the cross-life place sense after A2-run (search no better than the habit) and A0-world6 (cropping the counters alone
leaves cross-life lines at R319's level at 5,000 updates).
