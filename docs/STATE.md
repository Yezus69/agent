# State (core, 2026-11-04 14:00): survival and the commute are much better and Terra verifies pounds, but pounds have not risen; O10-trace12 (v9.10, 90 min) is the measurement

- **Distance to the bar:** 0 of 120 stars. Pounds on the Chain Chomp's post: about 2 in 2.6 live hours of today's v9 traces
  (about 0.4 per 30 minutes; v8 had about 1.25), never two in one life. Q4 [B1] closes 11-06. Codex meter about 10%.
- **Running:** O10-trace12 (v9.10, 90 live minutes from O10-trace11's state), read at about 15:20 by post_read.py's 30-minute
  windows, check_read.py, window_read.py and the surgery.
- **Odds of a first star in a 10-h run as built: about 5-10%.** Basis: pounds are not rising, a stake-top stand becomes a pound
  about 3% of the time today (v8 17%; small numbers), no two-pound life, a pit traps 15-20% of course time. No 10-h run.

## What works now (measured; telemetry for evaluation only)

- Survival and the commute: course share of body time 50-61% (v8 40%); castle-grounds lives reaching the course 70-86%
  (v8 46%), drowning 14-31% (33-46%); the 80 game overs per 30 minutes restart after 25 s, not 60 s.
- Credit: actions before a pay became more likely (+0.013, R381; v8 -0.03).
- Terra's full-resolution checks of the agent's own tries: every clip checked (4-10 s each); 1 pound verified end to end and
  paid (R385, body 18 climbed, stood on top, A then Z); no false pound claim in about 3,000 checks.
- The frontier milestone holds (ladder vote); stake-top stands about 15 per 30 minutes (v8 8).

## What still blocks (measured)

- The act: on the stake top bodies backflip (Z then A from Terra's advice), jump without Z, or are bitten; Terra's advice mixes
  moves for beside and on top; per-spot practice learns slowly from rare pays.
- The pit at about (-2500..-1000, -3250..-1000), floor y 0, walls 700-1,000 u, one exit ramp: bodies fall in and cannot find
  the way out; giving up goals, random escapes and reachable steps did not help (R389-R391); it was 1.4% in v8 and grew with
  the death cost, which makes any safe place look good to the critic.
- A uniform death cost taught avoidance of the Chomp (R385); deaths near the frontier now cost 0.2.

## v9 to v9.10 (code: couch/agent/one.py, scripts/one.py; tests couch/tests/test_one.py 93 pass)

- Death cost 1.0 (D032), 0.2 within 10 s of being near Terra's frontier spot (pay, search, dreams; ring.hot), repriced into
  resumed replays (reprice skips priced deaths; old frontier deaths by Terra's rating before them).
- Terra's checks: clips around the agent's own presses near the frontier spot, 16 frames at 320x240, Terra's milestone ladder,
  per-frame ratings; verified steps pay 3.0, label the event sense with hard negatives, keep the life, pin the spot.
- The frontier milestone: the furthest step along the star's ladder that 3 of the last 24 reviews name (mile_hist.json).
- Practice: Terra's advice weighted by how often it gave it (trust 0.8), quick tempo (A, then Z 0.3 s later), a verified move
  becomes its milestone's first advice and over 60% of practice (proven.json; never yet triggered in a run).
- Goals: kept to the current star; other milestones' picks are waypoints; a body whose view barely changes for 20 s gives up its
  goal and plays 3 s of random pads; a Terra goal only when reachable (else the best reachable step); far travel scored by the
  critic plus the goal head's reach.

## Record 11-04 afternoon: R381-R391 in lab/results.jsonl (R381 PP, R382-R383 BR vote, R384 PP, R385 BR first verified pound,
R386-R391 BR travel and repricing). docs/STATE.md, memory project-v9-checks-2026-11-04.

## The owner's direction (unchanged)

- One complete system learning together in the run, only DINOv3 frozen, Terra inside; no staged builds; code not documents;
  first-star odds over 50% before a long run; judge by gameplay; no brittle per-scene logic.
