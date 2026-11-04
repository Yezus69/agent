# State (core, 2026-11-04 07:00): one v8 built on v7; offline gate R376 VN; O9-trace (30 live min) running; no long run yet

- **Distance to the bar:** 0 of 120 stars. No learned pound on the Chain Chomp's post in v7's three traces (R373-R375). Q4 [B1] closes 11-06.
- **Running:** O9-trace (launched 06:46, read about 07:35). Codex meter about 5%; a 30-min trace costs about 1%.

## What this session found under R373-R375 (O8-trace3's recorded play; telemetry for evaluation only)

- The progress sense memorised Terra's sampled frames: it matched them at corr 0.98 (also inside one review), but over all frames of a
  visit to the Chomp's area it barely rose toward the post (-0.15; Terra's own -0.67 on the same visits). Pay, the planner's progress
  term and imagined progress all read it on unrated live frames. Surgery's progress check scores training rows only, so it missed this.
- With no sensed positive at the post, the critic learned survival: value rises with distance from the post inside a visit (+0.81);
  the death sense gives 43% within 6 s at 300-600 u. Bodies reach the Chomp's area (43% of course time 1,000-2,000 u) and hover at
  its edge, bitten about every 13 s.
- Milestone places mixed every milestone Terra named (title screen, castle terrace, elevator, stake); arrival accepted a coarse place
  match (Terra's "Chain Chomp enclosure" frames lie 575-2,176 u from the post); a still-stick move from beside the post jumps in place.
- The moat: holding the stick forward under water dives; 46% of castle-grounds lives drown (not addressed in v8).
- R376 (O9-sense, offline, VN): spreading Terra's ratings over every row of its reviewed lives lifts the held-out sense only to -0.29
  (sampled ratings -0.26); Terra's own ceiling on those visits is -0.43, about 4 rating points over the last 2,000 u.

## v8 (code is the source of truth: couch/agent/one.py, scripts/one.py; tests couch/tests/test_one.py 66 pass)

- Terra's labels cover every row of a reviewed life (spread/densify; place names label the rows nearest each frame; close-ups label
  event negatives on every row); the resumed replay is densified at load.
- Terra picks practice spots: every 4 min it compares up to 24 recent peak and advised moments of reviewed lives at the current
  milestone and names the ones where the move must be made (Thinker.tournament/crown); the picks become the milestone's goals with 3x
  practice (Frontier.pin, tgw, decaying by half per pick).
- Milestone places only from the current milestone; a place-name match alone is no longer arrival; practice proposes half its sticks
  from the goal-conditioned policy toward the spot; practice ends after a 2.0 rise of the sense since arriving (--moved).
- Terra's rating wording: a frame with Mario right at the spot where the next step's move is made rates clearly above its area.
- Readers: scripts/sense_gate.py (sense vs distance, held-out), window_read.py terra_picks (where Terra's picks really are).

## v7's three traces (30 live min each, 32 bodies, about 31 body-hours each)

| first-window check | O7 (v6) | R373 | R374 | R375 | bar |
|---|---|---|---|---|---|
| castle-grounds lives reaching the course | 33.9% | 37.9% | 35.9% | 39.7% | 60% |
| in-course practice within 300 u of the post | 0.4% | 0.35% | 0.92% | 0.89% | 4% |
| stake-top decisions with the stick still | 0/16 | 7/17 | 15/23 | 13/17 | > 0 |
| pounds on the post | 0 | 0 | 0 | 0 | >= 1 |

- R372 SP: the rebuilt world model beats "nothing changes" at every horizon (o8_start). R375: 2 stake-top episodes in 31 body-hours.

## The owner's direction

- 11-02: a complete system is every part learning together by backprop in the run; only DINOv3 frozen; Terra inside. Search in training
  (MuZero/AlphaZero), practice at the frontier, precise acts need planning, past + future info, all stars with infinite compute.
- 11-03: no 4-hour run ("i dont think it will learn a new skill in 4 hr or get a star", R367 NR); "without terra why isnt agent learning
  and just make random action at frontier, a human would never do that"; read the whole code, think from first principles, complete
  the system for every star; judge by gameplay, not losses or deaths. Memory: feedback-unified-learning-system-2026-11-02.
- 11-03 evening: first-star odds over 50% for a long run; no staged builds; the complete system is built by sessions, in code, not
  documents; "Build it all". Memory: feedback-complete-build-no-stages-2026-11-03.

## Record since 11-03 morning (details in lab/results.jsonl)

- R367 NR (the 4-h run declined); R368 SP and R369 PP (v5 practice share 23.7% -> 47.6%, 0 pounds on the post); R370 SP (v6 traced);
  R371 NR (O7-learn retired); R372 SP (v7's world model); R373-R375 PP (v7's three traces, above); R376 VN (O9-sense, above).
- Courses reset on death, so chains inside one visit (three pounds, three throws) must be done in one life.

## Repo and data

- Python about 13,500 lines without tests (tag pre-core-trim-2026-11-02 holds what was removed). squirrel stays (L9 teacher pass,
  baseline reads).
- runs/core holds what the system loads and the record keeps (baselines hash-verified in lab/baselines.json, L8/L9 replays, readers,
  token projection, Terra's notebook, bar and places, saves). Deleting the rest of runs/ waits for the owner's override naming the paths.
- Films: runs/lab/O3-run/20261102-160902/film_s9001_bodies0-3.mp4; runs/lab/O5-trace3/20261103-003945/film_at_post.mp4.
