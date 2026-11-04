---
id: O9-sense
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Trained on Terra's ratings spread over every row of its reviewed lives, instead of only the 64 or so sampled frames per life, the progress sense rises toward the Chain Chomp's post on frames Terra never rated, as Terra's own ratings do within a life; trained on the sampled frames alone, as today, it does not
falsifier: After 20 minutes of fine-tuning from O8-trace3's network on its own replay (bodies 0-27), the median within-visit correlation of the progress sense with distance to the post over all plateau frames of held-out bodies 28-31 (telemetry for evaluation only) is above -0.30 with spread ratings, or is no more negative than with sampled ratings by 0.15. Or a crash, a NaN, no updates
primary: median within-visit correlation of the progress sense with distance to the post on all plateau frames of held-out bodies, spread vs sampled ratings; beside it the same on Terra's rated frames, Terra's own, the value's, the sense's tick-to-tick noise and its level by distance band
max_hours: 1
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only; the planned read is both arms' json after they finish, about 25 minutes after launch
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  TR=/home/yezus/agent/runs/lab/O8-trace3/20261103-235549/learn
  ~/venvs/gpu/bin/python scripts/sense_gate.py --replay $TR/learner_replay.npz --ckpt $TR/net.pt --telem-run $TR --off 74921 --dense 1 --minutes 20 --device cuda:0 --out $LAB_RUN/dense.json --save $LAB_RUN/dense_net.pt > $LAB_RUN/dense.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/sense_gate.py --replay $TR/learner_replay.npz --ckpt $TR/net.pt --telem-run $TR --off 74921 --dense 0 --minutes 20 --device cuda:1 --out $LAB_RUN/sparse.json > $LAB_RUN/sparse.log 2>&1 &
  wait
---

11-04, the owner's "complete the work, solve the core learning problem". Measured on O8-trace3's recorded play: the progress
sense matches Terra on the frames Terra rated (corr 0.98, also inside one review) but within a visit to the Chomp's area it
barely rises toward the post on all frames (corr with distance -0.15; Terra's own -0.67 on the same visits), and the value
rises with distance from the post (+0.81). Pay, the planner's progress term and imagined progress all read the sense on
unrated live frames. This card checks the fix offline before any game time.
