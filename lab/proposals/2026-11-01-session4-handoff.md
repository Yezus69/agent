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
- **A2-run (R323, VN):** frozen final state 28/192 frontier lives (parent habit 55, R314 104), 155/192 course entries (parent 182),
  0 pounds near the post; the habit alone through the same driver reproduced the parent, so the search caused the loss. On the course
  its pursuits ended closer in 37% vs 49% for matched habit stretches; it engaged at power-on (the gap head confuses castle frames with
  course targets) and slowed the walk (92-104 s to the course vs 64). Hands alone: 25/48 course, 26 deaths.
- **Cross-life place, measured with the same evaluator** (`scripts/aim_fit.py`: fine AUC <100 vs 300-600 u, steering correlation):
  R319 fine cosine 0.766, steering 0.216; counters cropped (R322) 0.768-0.784, 0.236-0.247; cross-life contrast with the crop (R324)
  0.654-0.684, 0.204-0.240 and distance correlation 0.05 (was 0.43). The HUD is not the cause; time-within-one-life supervision is.

## Next (my judgement, for the owner to choose)

1. **A place sense that holds across lives** - the one blocker the record now points to for thinker-directed play. Candidates,
   none tried here: loop closure across own lives (pairs that are mutual nearest neighbours and whose temporal neighbourhoods also
   align, as positives), temporal cycle-consistency between lives on the same route, own visual odometry. Gate before any run:
   fine cross-life AUC >= 0.85 and cross-life steering >= 0.5 with the evaluator above (now 0.77 and 0.22).
2. **Until then, do not let the search act across lives.** Engage only within the life where the target frame was seen (where the
   model is precise: chunk ranking 0.89-0.94), or switch it off and use the hands with frontier pay.
3. **Let the hands play some bodies** once their frozen read keeps the walk (now 25/48); they cannot drift and credit reaches back.
4. Practice wins from Terra's relabels are implemented (bfaed0c8) but untested in a run.

## Housekeeping

- Old L-series active-run records need `scripts/lab.py stop` (their results exist).
