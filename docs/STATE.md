# State (core, 2026-11-03 night): one v7 = the complete build of every 11-03 audit fix (owner: "Build it all"); next O8-fit (warm start), then O8-trace (30-min go/no-go), then the long run

## v7 (the code is the source of truth: couch/agent/one.py, scripts/one.py; tests couch/tests/test_one.py 58 pass)

- World model: consistency is the main dynamics loss (weight 20, discounted over 5.1 s); the presses enter every dynamics block;
  a fresh model predicts no change; two dynamics models, and the planner reads the worse; an inverse-dynamics head on the frame
  encoder. Progress, policy, event, damage and place heads also train on imagined states.
- Pay (D046): only progress above the agent's own frontier level (the 0.8 quantile of recent lives' peaks) pays, once per life.
  The event head pays at the frame it fires, and Terra never pays the same moment twice. Damage is a label, never pay. Death is
  learned as "within 6 s".
- Credit and memory: a practice try that does no better than its spot's baseline teaches no presses. A try scores its own rows'
  pay. The replay is 1.8M rows. A success store (events, stars) trains the value. A dreamer on cuda:0 re-analyses stored decisions
  and rehearses from imagined states.
- Getting there: far returns travel by progress. Arrival is by the goal's frame, the goal head or Terra's place, never by progress
  level. The anchor stays at the goal, and timeouts pick a new goal.
- Practice: moves carry a stick mode (still or the planner's), tails hold still, and a quarter of the candidates hold still. Goals
  favour spots whose tries pay, and spots Terra names for its milestone get half the goals and 3x the practice time.
- Terra: reviews also return the star, its next milestone, the frames where the advised move belongs ("at") and "still". Advice is
  filed there. Place names train a place head through Terra's own canonical places (scripts/places.py, runs/core/places).
  Close-ups go to milestone practice.
- Run safety: saves before shutdown, atomic periodic saves, --resume-from, retry of a game that fails to restart, non-finite
  updates skipped, an alert at Terra's weekly cap.
- First-window reader: scripts/window_read.py. Baseline O7: grounds lives reaching the course 33.9%, practice within 300 u 0.4%,
  stake-top still decisions 0, pounds on the post 0.

## Audit 11-03 (read first; data and scripts in runs/lab/audit-2026-11-03, audit.json)

- Verdict: do not start a long run on v6. Six lenses plus three skeptics; 33 blocker/major findings, none refuted. O7-learn as
  carded would test a system that cannot make the act, and its Terra-off arm still trains on the reserve's Terra labels.
- The moat: 26% of all time is spent swimming. Of grounds lives, 34% reach the course and 61% drown first (O3-run's free play: 66%
  reach). Cause: v4's long returns planned 3 s ahead. The fix is to travel by progress and arrive by goal.
- The gate: 69% of in-course practice is 1,000-2,000 u from the post, at the barred star gate; 0.4% is within 300 u. Arrival by
  progress level, practice anywhere within 1.0 of it and practice after a timeout all put it there (scripts/one.py:1038-1061).
- The act: on the stake top (median 0.1 s), 0 of 16 decisions held the stick still and 0 pressed Z in the air above it. Practice
  fixes only A/B/Z.
- Sense: own pay (0.5 steps of a 10-s median) cannot see a pound or the gate-to-post rise. The event head is read nowhere at play
  time. All 42 of Terra's events were red coins.
- Credit: the practice button target copies the presses whatever the outcome. Try outcomes are lag-contaminated. 46% of the AWR
  weight sits on reserve rows paid under old pay schemes.
- Search: prog and pi are never trained on imagined states (one.py:270-285 vs 507-515). The imagined latent is worse than
  "nothing changes" for the first ~1 s.
- D046: v6's own pay re-pays the commute (67.5% of up-pay), against the owner's D046.
- The previous session's pieces: imagination practice and re-analysis come after the act exists. A place sense from Terra's names,
  plus Terra's "where and what", come now.
- Odds of a first star: about 0.5% in 10 h now. About 10% in 10 h and 25% in 30 h after stages A-C, if stage A's trace shows
  pounds on the post.

- **Distance to the bar:** 0 of 120 stars. Frozen Mario walks into Bob-omb Battlefield and reaches the Chain Chomp's area in about a
  third of lives from power-on; no pound on the post and no climb above 1,600 on the mountain in any recent read. Q4 [B1] closes 11-06.
- **Codex meter about 1% (11-03 night)**; a 20-min trace costs about 1%. v6's record: R370 (O7-trace SP); O7-learn retired as R371 NR.

## The owner's direction

- 11-02: a complete system is every part learning together by backprop in the run; only DINOv3 frozen; Terra inside. Search in training
  (MuZero/AlphaZero), practice at the frontier, precise acts need planning, past + future info, all stars with infinite compute.
- 11-03: no 4-hour run ("i dont think it will learn a new skill in 4 hr or get a star", R367 NR); "without terra why isnt agent learning
  and just make random action at frontier, a human would never do that"; read the whole code, think from first principles, complete
  the system for every star; judge by gameplay, not losses or deaths. Memory: feedback-unified-learning-system-2026-11-02.

## Record since 11-03 morning (details in lab/results.jsonl)

- R367 NR (the 4-h run declined); R368 SP and R369 PP (v5 practice share 23.7% -> 47.6%, 0 pounds on the post); R370 SP (v6 traced).
- Courses reset on death, so chains inside one visit (three pounds, three throws) must be done in one life.

## Repo and data

- Python about 13,600 lines (tag pre-core-trim-2026-11-02 holds what was removed). squirrel stays (L9 teacher pass, baseline reads).
- runs/core holds what the system loads and the record keeps (baselines hash-verified in lab/baselines.json, L8/L9 replays, readers,
  token projection, Terra's notebook and bar, saves). Deleting the rest of runs/ waits for the owner's override naming the paths.
- Films: runs/lab/O3-run/20261102-160902/film_s9001_bodies0-3.mp4; runs/lab/O5-trace3/20261103-003945/film_at_post.mp4.
