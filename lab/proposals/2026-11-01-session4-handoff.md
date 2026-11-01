# Handoff 2026-11-01 (session 3 -> 4): the Aim system is built, traced and read once

Read first: this file, docs/STATE.md, lab/proposals/2026-11-01-aim-design.md, results R315-R322, lab/cards/A2-run.trace.md.

## What exists (one clean path; the old squirrel driver stays only to read baselines)

- `scripts/aim.py` driver: player on GPU2 (fleet, DINOv3, frozen habit q4_pay_learn, Mind = targets/search/practice, Terra),
  `world_learner` on GPU0, `hands_learner` on GPU1, shared Ring; snapshots `snap_mNNN/` every 30 min; frozen reads through
  `scripts/squirrel_watch.py --driver aim.py --ref name=<run or snapshot dir>` (`--extra "--practice 0"`, `"--search 0"`,
  `"--hands-act 1"` for ablations).
- `couch/agent/aim.py`: World (embedding, same-life time-gap head, normalized 12-tick chunk dynamics), Ring (segment cuts at
  black/white frames, restarts, jumps), Library, Graph (landmarks, relaxation), search, Hands (AWR policy + critic), serve_inputs.
- `scripts/aim_fit.py` (offline fit and the four gates), `aim_surgery.py` (protocol 4), `aim_read.py` (evaluation-only scores),
  `aim_trace.py` (walk arrivals end to end). 20 tests: `couch/tests/test_aim.py`.
- World model of record: runs/lab/A0-world5/20261101-094431/off/world.pt (R319).

## What the evidence says (this session)

- The world model passes its offline gates (R319): time Spearman 0.905; the executed chunk beats random own chunks 0.892 (0.856
  near the post); places across lives AUC 0.875 (cosine 0.963). It keeps improving online (R321 surgery: 0.883 -> 0.921).
- The whole loop runs (R321): ~850-950 env steps/s with search in the loop, all three GPUs busy, Terra names the right spots and
  acts in its own words ("jump onto the stake and ground-pound it"), arrivals pay once per life per target on their own row,
  credit reaches back 10-100 ticks in the hands' critic.
- **The measured bottleneck: arrival precision.** Across lives the embedding cannot tell "on the stake" from "300-600 u away"
  (other-life frames 0-100 u from a stake frame: median cosine 0.72; 300-600 u: 0.695; within a life 1 tick 0.985, 10 ticks 0.81).
  Live, the self-calibrated arrival fired a median 1,100-1,200 u from the target (A2-run, evaluation-only telemetry). Cause: place
  is learned from time inside a life, so a later revisit of the same spot is labelled "far". Raw DINOv3 patch matching is no
  better (AUC 0.52-0.60 at <100 vs 300-600 u). Thinker-labelled on-top senses failed three times in October (FAILED.md).
- A2-run (R322): see its row.

## Next (my judgement, for the owner to choose)

1. **Let the hands play.** They read fixed tokens (no drift by construction), learn from everything executed with advantage
   weights, and credit reaches back. If A2's hands-only read keeps the walk, put the hands in control of some bodies and let the
   frontier pay (Terra's relabel above its bar) move them, as L8/L9 moved the old actor, without the drift that broke L9's walk.
2. **A spatial signal for arrival.** Self-supervised loop closure (mutual nearest neighbours across lives whose temporal
   neighbourhoods also match) as cross-life positives for the embedding; or own visual odometry. Measured gate: AUC for <100 vs
   300-600 u across lives (now 0.52-0.60 by patches, ~0.5 by cosine).
3. **Practice wins from Terra.** Mark the chunk leading into each relabel-paid row as a win (the review's open item), so a
   practice try Terra pays is drawn again at the next practice.

## Small fixes already found, not yet in a run

- Terra-paid practice chunks never become library wins (only arrival rows do).
- Old L-series active-run records need `scripts/lab.py stop` and results (L0-fit ... L9-run).
