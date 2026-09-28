# FM3 result (2026-09-28 10:15 CDT): forward model v3, 4-s horizon, trained on babble + the planner's own films

Verdict: PASS, offline only. v3 is better than fm2 on both held-out sets at 1 s and 2 s. The biggest gain is on the planner's own in-course play: 12.7 px vs 24.4 px at 1 s. Real stays well below the action-shuffled control at every horizon. The kill rule did not trigger. No game was run, so nobody knows yet whether the 4-s planner reaches or acts on goals better. The next test is a pre-registered MPC run: fm3 vs fm2, with a decoy control.

Model: runs/fm3/forward.pt (couch/agent/forward.py Forward, cfg k=40, GRU 256). It was trained by `scripts/forward.py --out runs/fm3/forward.pt` on runs/b1/cache + runs/b2/cache: 320 files, 301,612 anchor ticks, 1,283,333 queries. Queries per anchor: 2 in fm2's box, 2 uniform over the screen, plus the planner's goal when one was active. Distance from the feet: median 76 px, 30% beyond 100 px, 99th percentile 205 px. Only 1.3% are beyond 200 px, because from the feet the screen rarely extends further. The checkpoint was chosen on a separate validation split (_e11_ files). Held out: b1 c2_e2* (16 files) and b2 p2_e20..23 (12 files). Control: the same network trained on action chunks shuffled across samples (runs/fm3/shuffled.pt). fm2 = runs/b1/fm2/forward.pt, which has a 2-s horizon, so it is evaluated at 1-2 s only. Build 35 min (CPU, beside live game runs); fit 6 min on one 4090.

## Median error of the predicted avatar-to-point offset (px), at 1 / 2 / 3 / 4 s

Held-out anchors, all sampled queries (b1: 76,499 queries; b2: 46,657):

| set | queries | v3 | shuffled control | fm2 |
|---|---|---|---|---|
| b1-held | all | 16.0 / 24.3 / 30.7 / 37.0 | 26.1 / 38.3 / 46.5 / 52.4 | 17.3 / 26.7 |
| b1-held | >100 px from the feet | 16.9 / 25.2 / 31.7 / 38.7 | 26.9 / 38.2 / 46.5 / 52.0 | 19.9 / 30.5 |
| b1-held | inside fm2's box | 15.5 / 23.6 / 30.0 / 36.2 | 25.5 / 37.8 / 45.8 / 51.9 | 16.0 / 24.8 |
| b2-held | all | 10.4 / 15.3 / 20.8 / 25.7 | 21.6 / 33.0 / 40.4 / 45.6 | 15.1 / 23.1 |
| b2-held | >100 px | 11.4 / 16.3 / 22.1 / 27.4 | 22.9 / 33.5 / 41.3 / 46.3 | 17.4 / 26.0 |
| b2-held | inside fm2's box | 10.1 / 14.8 / 19.9 / 24.7 | 20.9 / 32.2 / 39.7 / 45.1 | 13.8 / 21.3 |

In-course ticks only, with the planner's actual goal as the query (the case the planner faces; runs/fm3/goals.py, stride 2; b1: 9,596 queries, b2: 4,657):

| set | queries | v3 | shuffled control | fm2 |
|---|---|---|---|---|
| b1-held | goal | 19.3 / 30.9 / 39.0 / 43.4 | 31.3 / 44.8 / 52.5 / 58.2 | 20.5 / 32.2 |
| b1-held | goal >100 px (1,740) | 21.3 / 33.8 / 40.7 / 45.8 | 31.2 / 43.6 / 52.1 / 58.2 | 25.5 / 35.1 |
| b2-held | goal | 12.7 / 20.0 / 27.1 / 32.4 | 33.3 / 44.9 / 50.7 / 54.5 | 24.4 / 36.5 |
| b2-held | goal >100 px (404) | 16.8 / 26.2 / 30.1 / 37.9 | 37.3 / 52.1 / 59.9 / 63.0 | 27.6 / 37.2 |

On its own goal-directed play, fm2 misses by twice as much as v3. The planner's programs (stick held, jumps, pounds) were outside fm2's training data (r5a plus babble). Training on the planner's own films (DAgger) fixes this. On the all-query b2 set, fm2 looks better (15 px) because that set is mostly castle-chain ticks driven by r5a (see the look sheet).

## Aiming: rank of the played chunk among it and the 51 single programs (chance 1.9%)

| set | v3 top-1 at 1 s / 2 s | shuffled control | fm2 |
|---|---|---|---|
| b1-held, all queries | 23.2% / 21.1% | 7.5% / 7.8% | 21.2% / 18.4% |
| b2-held, all queries | 31.8% / 34.2% | 5.8% / 6.6% | 27.4% / 26.6% |
| b1-held, in-course goal | 22.1% / 19.9% | 9.9% / 8.6% | 21.2% / 19.9% |
| b2-held, in-course goal | 46.2% / 49.7% | 9.7% / 7.7% | 38.0% / 38.4% |

## Capacity variant (pre-registered amendment): GRU 512, 40 epochs, runs/fm3/g512/forward.pt

- Validation error is lower: sum 98.9 vs 100.6.
- Held out, all queries: b1 15.3 / 23.7 / 30.8 / 36.8 and b2 9.7 / 14.5 / 19.7 / 24.5.
- In-course goal queries: b1 18.5 / 29.8 / 38.2 / 43.8 and b2 12.0 / 19.9 / 27.7 / 32.1.
- Aim on in-course b2 goal queries: 47.1% / 48.5%.

It is better by up to 0.8 px on the all-query sets and by 0.1-1.2 px at 1-2 s on the in-course goal queries, but worse by 0.3-0.6 px at 3-4 s in places. It also needs 18.8 ms for 24 envs against 13.0 ms for g256. The planner default is therefore g256. The PREREG amendment states that the two pre-registered rules conflicted here.

## Planner (couch/agent/planner.py) and latency

The horizon is the model's cfg k. fm2 has no k, so it runs as k=20: same 51 programs, same scoring, act programs commit for 8 ticks. On 960 random planner states, fm2's plans were identical to the old planner's.

For k=40 there are 371 programs:
- 17 single walks.
- 64 walk-then-turn programs: walk 1 or 2 s, then turn 45 degrees.
- 34 single acts. The stick is held for 8 ticks and then released, and the act is scored from 12 ticks after it starts, where Mario lands and rests. Before, an act counted wherever he passed in the air, or wherever he walked on to after landing.
- 256 walk-then-act programs: walk 1 or 2 s in one of 16 directions, then jump or pound in the same direction, a neighbouring one, or in place.

Only the relevant programs are evaluated for each goal verb: go 115, jump 226, pound 226.

Decision rule:
1. Act now if an immediate act is predicted to land within 12 px. It commits for 12 ticks.
2. Otherwise, if a walk-then-act program lands within 12 px, take one walk tick and replan.
3. Otherwise, walk with the best walk program and replan every tick.

Rule 1 comes first so the planner cannot keep putting off the act.

Latency for 24 envs (8 go, 8 jump and 8 pound goals) on a 4090 was measured beside two live game runs, with CPU at 56-90%, so these numbers are upper bounds:

| model | candidates | model time p50 (p10) | full planner call |
|---|---|---|---|
| fm2 | 952 | 7.3 ms (5.4) | 30-48 ms |
| v3 g256 | 4,536 | 13.0 ms (11.0) | 42-44 ms |
| v3 g512 | 4,536 | 18.8 ms (18.0) | 58 ms |

The full call is dominated by building the per-env context on the CPU: three flow_at calls per env, about 17 ms, the same for every model. It was not optimized here. It will count once the planner runs in real time. (runs/fm3/latency.py, runs/fm3/netlat.py)

## Look

runs/fm3/look_b2held.png shows 12 held-out b2 anchors at t, +1, +2, +3 and +4 s. Colours: the tracked query (yellow), the real feet (green), the v3 prediction (red), the shuffled control (blue) and fm2 up to 2 s (magenta). The red marks mostly sit near the feet up to 2 s and drift by tens of px at 4 s. Many held-out anchors are outside the course (castle grounds, moat, star doors), which is why I report the in-course goal subset separately.

## Caveats

- Labels are optical-flow tracks of the query point, so the 3-4 s numbers include tracking drift.
- b2 films were made by the fm2 planner, so the b2-held set is exactly the distribution that fm2's planner produces, not what v3's planner will produce.
- Goals beyond 200 px are thin in the data.
- Nothing here shows better goal arrival or a landed act. Only the game can show that.

## Files

- Code: couch/agent/forward.py, couch/agent/planner.py, scripts/forward.py.
- Evaluation: runs/fm3/goals.py, look.py, latency.py, netlat.py.
- Logs: runs/fm3/fit.log, g512/fit.log, goals_g256.json, goals_g512.json.
- Data: runs/fm3/forward.data.npz (4.3 GB, cached samples; g512/forward.data.npz is a hard link to it).

Other changes, all with identical outputs:
- flow_at uses slices instead of full-grid masks. It matched the old version on 20,000 random calls.
- Forward splits its head matmul, so the constant part is computed once per env instead of once per candidate.
