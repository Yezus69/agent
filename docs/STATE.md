# State (core, 2026-11-04 00:50): one v7 is built and traced three times (R372-R375); no pound on the post, so no long run; the owner picks the next step

- **Distance to the bar:** 0 of 120 stars. In v7's traces 36-40% of castle-grounds lives reach Bob-omb Battlefield (46% drown in the
  moat first), 18% of course lives pass within 300 u of the Chain Chomp's post, and no pound has landed on it. Q4 [B1] closes 11-06.
- **Nothing is running. Codex meter about 4% (11-04 00:50);** a 30-min trace costs about 1%.

## v7 (the code is the source of truth: couch/agent/one.py, scripts/one.py; tests couch/tests/test_one.py 62 pass)

- World model: consistency is the main dynamics loss (weight 20, discounted over 5.1 s); the presses enter every dynamics block;
  a fresh model predicts no change; two dynamics models, and the planner reads the worse; an inverse-dynamics head on the frame
  encoder. Progress, policy, event, damage and place heads also train on imagined states without moving the dynamics.
- Pay (D046): a life is paid for each rise of its best progress above recent lives' peaks, weighted by how many it beats. The event
  head pays only when sure (p 0.95, 0.5 per firing, at most 3 per life). Terra never pays the same moment twice. Damage is a label,
  never pay. Death is learned as "within 6 s".
- Credit and memory: a practice try that does no better than its spot's baseline teaches no presses. A try scores its own rows'
  pay. The replay is 1.8M rows. A success store (events, stars) trains the value. A dreamer on cuda:0 re-analyses stored decisions
  and rehearses from imagined states.
- Getting there: a goal is the best next step from here (progress gain over the body's own progress, times the goal head's reach).
  Arrival is by the goal's frame, the goal head or Terra's place. The anchor stays at the goal; timeouts pick a new goal.
- Practice: moves carry a stick mode (still or the planner's), tails hold still, a quarter of the candidates hold still. Spots at
  the places Terra names for its milestones get half the goals and 3x the practice time.
- Terra: reviews also return the star, its next milestone, the frames where the advised move belongs ("at"), "still" and the place.
  Place names train a place head through Terra's own canonical places (scripts/places.py, runs/core/places).
- Run safety: saves before shutdown, atomic periodic saves, --resume-from, retry of a game that fails to restart, non-finite updates
  skipped, an alert at Terra's weekly cap. First-window reader: scripts/window_read.py.

## The three traces (30 live min each, 32 bodies, about 31 body-hours each; telemetry for evaluation only)

| first-window check | O7 (v6) | R373 | R374 | R375 | bar |
|---|---|---|---|---|---|
| castle-grounds lives reaching the course | 33.9% | 37.9% | 35.9% | 39.7% | 60% |
| in-course practice within 300 u of the post | 0.4% | 0.35% | 0.92% | 0.89% | 4% |
| stake-top decisions with the stick still | 0/16 | 7/17 | 15/23 | 13/17 | > 0 |
| pounds on the post | 0 | 0 | 0 | 0 | >= 1 |

- R372 SP: the rebuilt world model beats "nothing changes" at every horizon and tells presses from their opposites (o8_start).
- Each trace fixed what the one before found (R373: arrival, Terra's "at" frames, the progress gain, imagined heads; R374: an event
  head firing 2,534 times beside 33 events, 239 in R375), and each time a different link decided the result.
- Still broken after R375 (digs: runs/lab/audit-2026-11-03/me/trace3_dig.py, presence_dig.py):
  - Presence: milestone goals spread over 304 spots at every place Terra has named for a milestone. The stake has 2 spots (126
    tries), the barred gate 133 (1,543 tries). Course lives pass the post (18% within 300 u) but stay 0.5% of course time there:
    2 stake-top episodes (4.9 s) in 31 body-hours, 1 Z in the air above the top.
  - The moat: 46% of castle-grounds lives drown; a quarter of all body time is swimming.
  - The gate area kills: 258 deaths 1,000-2,000 u from the post, all after hits that emptied health, 207 after a fall over 800 u.
- Odds of a first star in a 10-h run of v7 now: about 2%. Basis: 0 pounds in about 42 course body-hours; the best day so far
  (11-01) gave 5 pounds in about 400 course body-hours, never two in a life; a star needs three in one life, then the grab.
- Next, the owner's choice (asked 11-04 00:50): a fourth build session on presence by place, the moat and the act on the top, then
  one 30-min trace with the same bar; or the 10-h run of v7 now, read as a curve. No long run before he picks.

## Audit 11-03 (runs/lab/audit-2026-11-03, audit.json)

- On v6: no long run; 33 blocker/major findings, none refuted. v7 answers each in code; the table above is how far that got.
  lab/proposals/2026-11-03-before-the-long-run.md is the record; the owner rejected its staged plan.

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
  R371 NR (O7-learn retired); R372 SP (v7's world model); R373-R375 PP (v7's three traces, above).
- Courses reset on death, so chains inside one visit (three pounds, three throws) must be done in one life.

## Repo and data

- Python about 13,500 lines without tests (tag pre-core-trim-2026-11-02 holds what was removed). squirrel stays (L9 teacher pass,
  baseline reads).
- runs/core holds what the system loads and the record keeps (baselines hash-verified in lab/baselines.json, L8/L9 replays, readers,
  token projection, Terra's notebook, bar and places, saves). Deleting the rest of runs/ waits for the owner's override naming the paths.
- Films: runs/lab/O3-run/20261102-160902/film_s9001_bodies0-3.mp4; runs/lab/O5-trace3/20261103-003945/film_at_post.mp4.
