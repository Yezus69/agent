---
id: Q3-ground-trace
question: Q3
kind: instrument
author: claude-opus-5-5 (grounder builder, a subagent of the Q3 build session)
charter: e33685e62074
hypothesis: scripts/ground.py, the exact command of Q3-ground with --trace 1 (fold 0 only, one seed, 200 updates, no cross-run, no 768-d arm), runs end to end on cuda:2 and its log walks one real thinker point from the frame to a changed prediction - frame, stored tokens, phrase embedding, head, predicted point against the thinker's point, loss, one update, changed prediction.
falsifier: A traceback; the walked tile's ask frame matching a film frame other than its own tick (best offset not 0); the store row's tick not equal to the ask tick; the re-encoded film frame's tokens closer to a neighbouring store row than to its own; the walked example's loss or its probability at the labelled cell unchanged by the update; any telemetry read (telem/, RAM values).
primary: none (an instrument), so the walk's links, the data counts, the tile offsets, and the fold-0 numbers (not read as a result)
effect: none
base_rate: none (an instrument)
base_rate_source: none
exposure_body_hours_per_arm: 0
max_hours: 0.5
codex_budget_pct: 0
arms:
  - name: learn
    what: the grounder head (fold 0, seed 0, 200 updates)
  - name: control
    what: the phrase-shuffled head and the mean-heatmap prior on the same fold; STALE and FLOW carry on the same later frames
p_success: 0.8
stop: runs to completion (a few minutes); stop for a crash
trace: the run log under runs/lab/Q3-ground-trace/
command: |
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 19 ~/venvs/gpu/bin/python scripts/ground.py --out .. --device cuda:2 --trace 1 > ../ground_stdout.log 2>&1
---

Runs Q3-ground's exact command with `--trace 1`. No game runs, no Codex call, nothing is written outside the launch directory.
GPU: cuda:2 only (the live learning run holds cuda:0 and cuda:1, its fleet renders on cuda:2), under nice 19 with 8 threads; the
script reads the live run's newest `learn.log` before each stage and waits while its `ftp_p99` is above 50 ms.
