---
id: A0-world8
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The Aim world model's place sense fails across lives because it learns place only from time inside one life, so revisits are labelled far and other lives are never labelled at all (R319, R323, R324); giving a share of each batch a goal from a matched moment's own future - matches the agent finds in its own play by token-similarity mutual nearest neighbours whose 1-s neighbourhoods also agree (score >= 0.9 gives 482k matches, 99.0% within 300 u and median 41 u by evaluation-only telemetry, covering half the course keyframes) - teaches cross-life travel time, so cross-life fine place, steering and arrival rise above R319's model while the within-life lines hold, and a control with the matches shuffled does not.
falsifier: For the x50 arm on held-out bodies 24-31 after 20,000 updates - fine place AUC by cosine (<100 u vs 300-600 u across lives) below 0.85, or cross-life steering by cosine (rank correlation of the predicted change after the executed chunk with the true change in distance to another life's goal frame) below 0.5, or time Spearman below 0.6, or chunk percentile below 0.75; or the shuffled control within 0.03 of x50 on both fine place and steering.
primary: none - an instrument; fine place AUC, cross-life steering and arrival precision under scripts/aim_fit.py's evaluator
base_rate_source: R319
base_rate: 0
effect: none - an instrument; R319 under the same evaluator fine cosine 0.766, steering cosine 0.216, distance correlation 0.425
exposure_body_hours_per_arm: 0
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: a crash, NaN losses, or the 2-hour cap; otherwise 20,000 updates per arm and the evaluations every 5,000
arms:
  - name: r319
    what: R319's world model (A0-world5 off arm) re-read with the evaluator's new held-out place and arrival lines (cuda:2, before x25)
  - name: x50
    what: half of each batch takes a goal from a matched moment's own future (matches with score >= 0.9, no contrast) (cuda:0)
  - name: x50s
    what: control - the same with each match's second side taken from another match, so the paired moments are unrelated (cuda:1)
  - name: x25
    what: a quarter of each batch from the matches (cuda:2)
command: |
  export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10
  R=/home/yezus/agent/runs/lab
  RUNS=$R/L8-run/20261101-041921/front,$R/L9-run/20261101-053858/front
  X=$R/aim-closure/20261101/closures_tokens_c0.npz
  ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $RUNS --out $LAB_RUN/x50 --steps 20000 --bs 512 --device cuda:0 --eval-every 5000 --nce off --group 8 --closures $X --x-share 0.5 --x-min 0.9 > $LAB_RUN/x50.log 2>&1 &
  p1=$!
  ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $RUNS --out $LAB_RUN/x50s --steps 20000 --bs 512 --device cuda:1 --eval-every 5000 --nce off --group 8 --closures $X --x-share 0.5 --x-min 0.9 --x-shuffle 1 > $LAB_RUN/x50s.log 2>&1 &
  p2=$!
  ( ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $RUNS --out $LAB_RUN/r319 --device cuda:2 --eval-only $R/A0-world5/20261101-094431/off/world.pt > $LAB_RUN/r319.log 2>&1 ; ~/venvs/gpu/bin/python scripts/aim_fit.py --runs $RUNS --out $LAB_RUN/x25 --steps 20000 --bs 512 --device cuda:2 --eval-every 5000 --nce off --group 8 --closures $X --x-share 0.25 --x-min 0.9 > $LAB_RUN/x25.log 2>&1 ) &
  p3=$!
  wait $p1
  wait $p2
  wait $p3
---

First test of cross-life matches as world-model labels (session 4 of 11-01). The matches come from scripts/aim_closure.py on the
same L8/L9 replays (runs/lab/aim-closure/20261101/closure_tokens_c0.jsonl: per-patch token cosine on 3x4-pooled tokens, mutual
top-8 nearest neighbours outside the moment's own 10 s, then the mean best cosine over offsets -9..+9 ticks with +-3 ticks of slack;
telemetry only scored them). Each fit now reads the replay from its file (one shared page cache) instead of copying 34 GB, so three
fits run at once.
