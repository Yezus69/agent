# FM4 result (2026-09-28 12:30 CDT): forward model v4 = FM3 + the FM3 planner's own films, act attempts oversampled

Verdict: PASS offline, with a limit. FM4 is better than FM3 on every held-out set.
- On the FM3 planner's own play, in-course goal queries at 1 s: b3 10.1 vs 14.0 px, b4 9.4 vs 12.6 px.
- On the old sets it is slightly better, not worse: b2 goal queries 12.0 vs 12.7 px.
- It tells landed from missed acts better (AUC 0.655 vs 0.579, +0.076 [0.018, 0.132], 548 held-out attempts). It also predicts landings for
  fewer misses (0.55 vs 0.62) while catching slightly more real landings (0.75 vs 0.73).

The limit: this says nothing yet about the post. Held-out b3/b4 contain only 7 Sight attempts at the Chain Chomp's post, all pounds fired from
45-189 px away, and none landed. So the key case (does it predict a landing on the post's top when one happens) cannot be measured on these
films. Pounds in general improved only in false positives (20 landed of 180): AUC 0.573 vs 0.564, CI [-0.14, +0.16]. The post-practice films
b6/b7 are the data for that; their fit is runs/s3/fm4/b67 (see the addendum when it exists). No game was run.

Model: runs/s3/fm4/forward.pt (same architecture and cfg as FM3: k 40, GRU 256, so the same planner latency), shuffled control
runs/s3/fm4/shuffled.pt. Trained by

    scripts/forward.py --cache "runs/s3/cache/b4_*.npz" --out runs/s3/fm4/forward.pt \
      --reuse runs/fm3/forward.data.npz,runs/s3/fm4/b3/forward.data.npz,runs/s3/fm4/b5.data.npz --base runs/fm3/forward.pt --act 40 \
      --held c2_e2,p2_e20..23,b3_e20..23,b4_e20..23,b5_e20..23

Data:
- b1+b2: reused unchanged from runs/fm3/forward.data.npz.
- New films: runs/s3/b3 (72 films), runs/s3/b4 (72) and runs/s3/b5 (15), extracted into runs/s3/cache like runs/b2 (r5a tokens, mario_v2 feet, DIS
  flow; runs/s3/fm4/extract.py calls couch/agent/hindsight.py extract; 2-4 workers claim files by lock).
- The same sampler as FM3, plus every tick within +-40 ticks of an active jump/pound goal is an anchor. The goal is a query whenever it is active.
- Train: 2.04M queries (FM3: 1.28M); b3 adds 372k and b4 340k.
- Checkpoint: best validation epoch 24 of 30. Fit 10 min on a 4090 beside a live fleet.
- FM4-b3 (b3 only; runs/s3/fm4/b3/) is reported in the attempts table as fm4b3.
- b5 has no held-out films (its envs 20-23 finished no episode before it was stopped).

## Median error of the avatar-to-point offset (px), 1 / 2 / 3 / 4 s, held-out films, all sampled queries

| set | queries | FM4 | shuffled control | FM3 |
|---|---|---|---|---|
| b1 (babble) | 76,499 | 15.4 / 23.6 / 30.6 / 36.7 | 26.4 / 37.9 / 46.1 / 52.2 | 16.0 / 24.3 / 30.7 / 37.0 |
| b1 >100 px | 22,763 | 16.3 / 24.6 / 31.4 / 38.6 | 27.1 / 37.8 / 45.5 / 51.3 | 16.9 / 25.2 / 31.7 / 38.7 |
| b2 (fm2 planner) | 46,657 | 9.9 / 14.5 / 19.7 / 24.5 | 21.9 / 33.3 / 40.4 / 45.3 | 10.4 / 15.3 / 20.8 / 25.6 |
| b2 >100 px | 13,580 | 10.4 / 15.0 / 20.6 / 25.8 | 22.5 / 33.2 / 40.6 / 45.1 | 11.4 / 16.2 / 22.1 / 27.4 |
| b3 (FM3 planner, Sight) | 85,116 | 12.0 / 18.9 / 24.4 / 29.8 | 27.5 / 40.6 / 47.3 / 52.6 | 14.9 / 23.2 / 29.9 / 36.0 |
| b3 >100 px | 23,846 | 13.2 / 20.5 / 26.7 / 32.1 | 28.8 / 41.8 / 48.2 / 53.0 | 16.2 / 24.6 / 32.0 / 37.9 |
| b4 (practice, --explore-act 0.3) | 83,211 | 10.1 / 16.8 / 22.2 / 28.1 | 29.1 / 42.4 / 47.7 / 52.3 | 13.1 / 21.4 / 27.9 / 33.0 |
| b4 >100 px | 22,743 | 11.3 / 18.4 / 24.7 / 30.8 | 30.2 / 43.9 / 48.7 / 54.1 | 14.1 / 23.1 / 29.6 / 35.4 |

Aim, the played chunk's rank among it and the 51 single programs, top-1 at 1 s / 2 s (chance 1.9%):

| set | FM4 | shuffled | FM3 |
|---|---|---|---|
| b1 | 23.4% / 21.4% | 12.9% / 12.3% | 23.2% / 21.1% |
| b2 | 32.4% / 35.3% | 11.2% / 11.6% | 31.8% / 34.2% |
| b3 | 30.6% / 31.7% | 11.6% / 11.5% | 25.3% / 27.0% |
| b4 | 37.6% / 40.1% | 11.4% / 13.1% | 31.5% / 34.7% |

## The planner's own goal as the query (runs/s3/fm4/goals.py, stride 2, in-course ticks with a goal)

| held-out set | queries | FM4 | shuffled control | FM3 | aim top-1 1 s FM4 / FM3 |
|---|---|---|---|---|---|
| b2 all goals | 4,657 | 12.0 / 19.5 / 26.8 / 31.9 | 36.0 / 46.0 / 51.3 / 54.8 | 12.7 / 20.0 / 27.1 / 32.4 | 46.9% / 46.2% |
| b2 jump/pound goals | 2,501 | 11.7 / 19.1 / 26.4 / 31.9 | 34.9 / 43.4 / 48.1 / 54.3 | 12.3 / 19.8 / 27.2 / 31.9 | 46.7% / 44.4% |
| b3 all goals | 6,025 | 10.1 / 16.8 / 22.2 / 27.6 | 27.0 / 40.3 / 46.1 / 52.5 | 14.0 / 22.9 / 29.5 / 35.0 | 33.5% / 25.4% |
| b3 jump/pound goals | 3,026 | 8.7 / 13.9 / 17.9 / 22.8 | 21.4 / 34.7 / 42.1 / 49.5 | 12.5 / 20.6 / 26.3 / 31.6 | 31.9% / 23.8% |
| b3 goals >100 px | 526 | 14.3 / 22.8 / 29.2 / 36.8 | 32.1 / 53.3 / 56.8 / 59.4 | 18.2 / 29.0 / 34.7 / 42.0 | |
| b4 all goals | 7,032 | 9.4 / 15.8 / 20.8 / 26.9 | 28.9 / 41.2 / 45.9 / 51.7 | 12.6 / 21.5 / 28.1 / 33.5 | 39.5% / 31.8% |
| b4 jump/pound goals | 3,288 | 8.7 / 14.4 / 19.5 / 24.1 | 26.4 / 38.8 / 44.0 / 49.2 | 11.4 / 19.1 / 24.7 / 30.6 | 41.0% / 32.3% |
| b4 goals >100 px | 588 | 15.6 / 24.8 / 32.4 / 36.3 | 36.5 / 50.7 / 56.6 / 62.6 | 18.4 / 31.4 / 40.1 / 45.7 | |

## The key new measure: act attempts on held-out b3/b4 (runs/s3/fm4/attempts.py)

Definitions:
- An attempt is an A press edge while a jump or pound goal is active.
- Landed means the feet came within 20 px of the flow-tracked goal point, in the planner's metric hypot(du, 2 dv), on a grounded tick 13-40
  ticks after the press.
- Predicted landing means the model's planner score for the played chunk is below 20. The score is the minimum predicted hypot(du, 2 dv) over
  ticks 13-40, which is exactly the planner's act score with --land 20.

Each cell gives P(predicted landing | landed) / P(predicted landing | not landed) / AUC. AUC is the probability that a landed attempt scores
lower than a missed one.

| subset | attempts | landed | FM4 | FM3 | FM4-b3 | FM4 shuffled |
|---|---|---|---|---|---|---|
| all | 548 | 162 | 0.747 / 0.549 / 0.655 | 0.728 / 0.622 / 0.579 | 0.778 / 0.544 / 0.672 | 0.358 / 0.280 / 0.568 |
| pound | 180 | 20 | 0.700 / 0.544 / 0.573 | 0.750 / 0.681 / 0.564 | 0.600 / 0.556 / 0.556 | 0.150 / 0.256 / 0.554 |
| jump | 368 | 142 | 0.754 / 0.553 / 0.667 | 0.725 / 0.580 / 0.605 | 0.803 / 0.535 / 0.707 | 0.387 / 0.296 / 0.556 |
| goal within 60 px at the press | 361 | 117 | 0.821 / 0.578 / 0.698 | 0.778 / 0.656 / 0.591 | 0.829 / 0.566 / 0.692 | 0.436 / 0.361 / 0.578 |
| b3 | 204 | 77 | 0.714 / 0.496 / 0.642 | 0.766 / 0.677 / 0.561 | 0.740 / 0.504 / 0.656 | 0.351 / 0.291 / 0.531 |
| b4 | 344 | 85 | 0.776 / 0.575 / 0.669 | 0.694 / 0.595 / 0.583 | 0.812 / 0.564 / 0.688 | 0.365 / 0.274 / 0.596 |
| Sight (the post) | 7 | 0 | - / 0.00 / - | - / 0.14 / - | - / 0.29 / - | - / 0.14 / - |

Paired bootstrap of the AUC difference, FM4 - FM3, 2,000 resamples:
- all: +0.076 [+0.018, +0.132]
- b4: +0.086 [+0.019, +0.155]
- b3: +0.081 [-0.021, +0.182]
- pound: +0.008 [-0.144, +0.160]

Pre-registered attempts claim: FM4's AUC above FM3's, and P(predicted | landed) higher at a P(predicted | not landed) no higher. Met on the
pooled set (0.747 vs 0.728 at 0.549 vs 0.622). Not met on b3 alone, where FM4 catches fewer landings (0.714 vs 0.766) at far fewer false
landings. The Sight row counts 7 pounds fired 45-189 px from the post, all missed. FM4 predicted a landing for none of them; FM3 predicted one
(score 11 at 45 px).

## Look (runs/s3/fm4/look_attempts.png, b3/look_attempts.png)
Markers: goal (yellow, flow-tracked), feet (green), FM4 prediction (red), FM3 prediction (magenta) at +0/6/13/20/30/40 ticks after the press.
- Both Sight attempts at the post show the problem the data must fix. In one, Mario runs at the post and the Chain Chomp lunges, knocks him down
  and eats him. In the other, he is far from the post when the Chomp comes. No pound reaches the top.
- The b3/b4 attempts are mostly hops and pounds in the elevator pit and on the grass, with the goal near the feet. Landed rate 30%; the median
  goal distance at the press is 31 px for landed attempts vs 51 px for misses.
- Label noise is visible: a goal point on the moving elevator platform is carried by flow, so "landed" is unreliable near moving objects.
  Stunned landings (stars) count as misses.

## Default rule (pre-registered)
Rule: FM4 must be no worse than FM3 by more than 1 px at 1 s on held-out b2 goal queries, and better on b3.
- b2: 12.0 vs 12.7. PASS.
- b3: 10.1 vs 14.0. PASS.
So FM4 (runs/s3/fm4/forward.pt) is the recommended planner model. Same architecture, so the planner loads it unchanged
(couch/agent/planner.py takes k from cfg).

Expected outcome, from the pre-registration:
- Within 0.5 px of FM3 on b1/b2: better. PASS.
- Better on b3/b4 goal queries: PASS.
- Attempts: pooled PASS (odds given 50%). Pounds: no gain. The post: not measurable here.

## Caveats
- Labels are optical-flow tracks, so the 3-4 s errors include tracking drift.
- b3/b4 were made by the FM3 planner. Their held-out films are the distribution FM3's planner produces, and FM4 trained on the same
  distribution.
- Attempts are defined from the films (A edges during act goals), not from the planner's own decisions, so r5a's jumps during act goals are
  included.
- The Sight subset of b3 is joined from drill.jsonl by env, episode and tick; b6/b7 have only Sight goals.
- Nothing here shows better goal arrival or a landed pound on the post. Only the game can show that.

## Code
- couch/agent/forward.py:
  - samples(act=...): the +-40-tick oversampling.
  - box/flow_at: the same outputs, 1.9x faster. Checked identical on 60,000 random flow_at calls (NaN points included), 40,000 box calls and a
    full samples() slice. The planner imports flow_at, so its plans are unchanged and its CPU context build is faster.
- scripts/forward.py: --act, --reuse (merge the sets of earlier data files), glob cache entries whose held set is named by the file prefix.
- runs/s3/fm4: extract.py/extract.sh (lock-claiming extraction), prebuild.py/prebuild.sh (per-file sample parts built while extraction runs,
  then assembled into a data file), attempts.py, goals.py, look.py, tables.py, fit_b3.sh, fit_mid.sh, fit_b67.sh.
- Data files (not committed): runs/s3/fm4/b3/forward.data.npz (b3), runs/s3/fm4/forward.data.npz (b4), runs/s3/fm4/b5.data.npz, parts/.

## Addendum 13:05 CDT: FM4 + b6/b7 (runs/s3/fm4/b67/forward.pt, shuffled.pt; 20 epochs; 2.48M train queries)
b6 (96 films) and b7 (69) are post-practice collections: no self goals, practice only near the post's ground point, the Sight bug fixed at
~12:00. Both were added with the same sampler, and envs 20-23 were held out. Tables are in runs/s3/fm4/b67/fit.log and attempts.json.

Held-out errors at 1 / 2 / 3 / 4 s (all queries), FM4+b6/b7 vs FM3:

| set | FM4+b6/b7 | FM3 |
|---|---|---|
| b1 | 14.9 / 23.1 / 30.2 / 36.0 | 16.0 / 24.3 / 30.7 / 37.0 |
| b2 | 9.7 / 14.4 / 19.3 / 24.3 | 10.4 / 15.3 / 20.8 / 25.6 |
| b3 | 12.0 / 18.6 / 24.3 / 29.9 | 14.9 / 23.2 / 29.9 / 36.0 |
| b4 | 10.2 / 16.8 / 22.6 / 27.6 | 13.1 / 21.4 / 27.9 / 33.0 |
| b6 | 10.5 / 14.2 / 18.2 / 23.0 | 12.3 / 16.6 / 21.2 / 25.8 |
| b7 | 11.7 / 17.1 / 21.6 / 26.4 | 14.9 / 21.1 / 25.7 / 30.1 |

Shuffled control on b6: 18.9 / 27.5 / 33.5 / 39.1. FM4 alone on b3/b4 was 12.0 / 18.9 and 10.1 / 16.8.

Act attempts on held-out b3/b4/b6/b7. Each cell gives P(predicted landing | landed) / P(predicted landing | not) / AUC:

| subset | attempts | landed | FM4+b6/b7 | FM4 | FM3 |
|---|---|---|---|---|---|
| all | 559 | 162 | 0.833 / 0.542 / 0.689 | 0.747 / 0.549 / 0.654 | 0.728 / 0.622 / 0.579 |
| pound | 191 | 20 | 0.800 / 0.503 / 0.678 | 0.700 / 0.544 / 0.568 | 0.750 / 0.678 / 0.565 |
| pound, Z 6 ticks after A | 173 | 18 | 0.778 / 0.529 / 0.653 | 0.722 / 0.568 / 0.562 | 0.778 / 0.723 / 0.530 |
| Sight (post) pounds | 18 | 0 | - / 0.22 / - | - / 0.33 / - | - / 0.44 / - |
| b6+b7 Sight pounds | 11 | 0 | 4 of 11 predicted | 6 of 11 | 7 of 11 |

Paired bootstrap of the AUC difference:
- all, vs FM3: +0.110 [+0.050, +0.169]
- all, vs FM4: +0.035 [-0.007, +0.079]
- pound, vs FM4: +0.109 [+0.007, +0.210]

Reading:
- Adding the post-practice films improves how well the model separates landed from missed pounds. Pound AUC is 0.68 vs 0.57 for both FM4 and
  FM3. It also predicts fewer false landings on the post: 4 of 11 held-out Sight pounds vs 6 for FM4 and 7 for FM3.
- The held-out b6/b7 Sight pounds were all fired from 100-180 px (planner metric) below the post's top point, i.e. from the base. None landed
  within 20 px of the top; the closest came to 82 px. So there is still no positive example of a landing on the post top in held-out data.
- 173 of the 191 held-out pounds pressed Z 6 ticks after A (the planner's program); the rest were r5a's own or other timings. The split by Z
  delay needs b8/b9.
- Goal queries (runs/s3/fm4/b67/goals.json; the reference there is FM4, not FM3): at 1 s FM4+b6/b7 equals FM4 on b2/b3/b4 (12.0 vs 12.0,
  10.2 vs 10.1, 9.5 vs 9.4). On the few held-out b6/b7 Sight goals (123 and 108 queries, all near the post and the Chain Chomp) errors are large
  for both, and lower for the new model: 25.4 vs 29.6 and 23.2 vs 27.3 px. No look sheet was made for this variant.

Recommendation: use runs/s3/fm4/b67/forward.pt for the planner. It is within 0.4 px of FM4 on b3/b4 (better on b1/b2), better on pounds, and trained on
the post area. Same architecture and latency. The pre-registered default rule is met on the all-query sets (b2 9.7 vs 10.4; b3 12.0 vs 14.9).

## Status at stop (13:06 CDT)
The owner stopped all runs. FM5 (b8/b9 pound Z-timing practice, runs/s3/fm5/PREREG.md) was NOT fitted: its chain was killed by PID during b8/b9
extraction, and partial cache files were removed (3 complete b8 and 3 complete b9 cache files remain in runs/s3/cache). The Z-delay split of the
attempt table therefore has only Z = 6 data (plus a few r5a pounds). FM4 and FM4+b6/b7 above are complete.
