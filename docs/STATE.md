# State (core, 2026-11-04 08:25): v8's first window passes all three checks (R379); no star, no pound twice in a life; no long run yet

- **Distance to the bar:** 0 of 120 stars. 3 learned pounds on the Chain Chomp's post in two 30-min traces (R378 1, R379 2), each in a
  different life; a star needs three in one life, then the grab behind the gate. Q4 [B1] closes 11-06. **Nothing is running.**
- **R379 (O9-trace3, from O9-trace2's state):** pounds 2; in-course practice within 300 u of the post 4.91% (bar 4%; R378 2.84%,
  R375 0.89%); Terra's frontier picks a median 280 u from the post (67% within 300 u); stake-top episodes 19 (12.1 s); Z in the air
  above the top 12; course lives reaching 300 u 32.6%. Castle-grounds lives reaching the course 47.8% (drowned 38.2%), unchanged.
- **The pounds** are Terra's practice moves at Terra's picked spot: "Z then A then Z, stick still" = crouch-slide, long jump from
  about 300 u, Z above the post (R378: tick 32409 body 26; R379: ticks 13385 body 20, 29607 body 3, in each run's archive).
- **Next blockers, measured:**
  - Nothing senses the pound: Terra reviewed one of the two pound lives and named only "collected the red coin above the stake";
    the other was never reviewed. So no pay, no event label, no credit; the pound rate can only stay flat. Fix: Terra looks closely
    at practice at the frontier spot (review frames and a close-up placed on the practice stretches, not uniform over the life).
  - Repetition: after a pound the Chomp bites Mario off; the lives went on 43 s and 73 s without a second pound. It needs the
    pound sensed at once (event head trained on Terra's named pounds, then the bandit repeats the move that paid).
  - The commute: the pick rotation spent picks on other stars' steps (elevator red coin, mountain) and never on the castle door.
    Rotate only over the frontier star's own milestones.
- **Odds of a first star in a 10-h run of v8 as it is: about 12% (8-20%).** Basis: about 1 pound per 7 course body-hours, about 40
  in 10 h if flat; 0 of 3 pound lives made a second; the pound is never credited; the walk to the star is untested.

## What 11-04's session found under R373-R375 (O8-trace3's recorded play; telemetry for evaluation only)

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

## v8 (code is the source of truth: couch/agent/one.py, scripts/one.py; tests couch/tests/test_one.py 70 pass)

- Terra's labels cover every row of a reviewed life (spread/densify; place names label the rows nearest each frame; close-ups label
  event negatives on every row); the resumed replay is densified at load.
- Terra picks practice spots: every 4 min it compares up to 24 recent best-rated moments of reviewed lives for one milestone (the
  frontier one every other round) and names where the move must be made (Thinker.tournament/crown); picks become goals with 3x
  practice and keep Terra's level (Frontier.pin, tgw, halved per newer pick of the same milestone); each body heads for the next
  picked step by reach and progress gain; at the frontier spot practice starts once the sense reaches a typical life's peak.
- Milestone places only from the current milestone; a place-name match alone is no longer arrival; practice proposes half its sticks
  from the goal-conditioned policy toward the spot; practice ends after a 2.0 rise of the sense since arriving (--moved).
- Terra's rating wording: a frame with Mario right at the spot where the next step's move is made rates clearly above its area.
- The current milestone is the one the furthest-reaching reviewed lives work on (R377 BR: the most common one sent the picks to
  the castle door); Terra compares the best-rated lit moment of each life.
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
  R371 NR (O7-learn retired); R372 SP (v7's world model); R373-R375 PP (v7's three traces, above); R376 VN (O9-sense), R377 BR (O9-trace), R378 PP (O9-trace2), R379 SP (O9-trace3), above. Courses reset on death: three pounds must come in one life.

## Repo and data

- Python about 13,600 lines without tests (tag pre-core-trim-2026-11-02 holds what was removed); squirrel stays (L9 teacher, reads).
- runs/core holds what the system loads and the record keeps (baselines hash-verified in lab/baselines.json, L8/L9 replays, readers,
  token projection, Terra's notebook, bar and places, saves). Deleting the rest of runs/ waits for the owner's override naming the paths.
