# State (core, 2026-11-03 08:15 CST): one v6 (Terra teaches, the agent pays itself) built and traced (R370); O7-learn (1 h, Terra on vs off) ready, waiting on the owner's go

- **Distance to the bar:** 0 of 120 stars. Frozen Mario walks into Bob-omb Battlefield and reaches the Chain Chomp's area in about a
  third of lives from power-on; no pound on the post and no climb above 1,600 on the mountain in any recent read. Q4 [B1] closes 11-06.
- **Codex meter reset by the owner at 11:20 (0%)**; a 20-min trace costs about 1%.
- **v6 (lab/proposals/2026-11-03-one-v6.md, ff181d83):** the agent pays itself by its own progress sense's change (10-s median, steps of
  0.5); Terra pays no progress, rates frames, labels events in every review and advises moves; an event sense (weight 0.1) and an advice
  head learn Terra's answers; Terra reviews the lives that claimed most progress, then new places, then random; finished lives train at
  once. R370 (O7-trace SP): judged rows 90% (66%), rows with pay 0.40% (0.12%), value corr 0.35 -> 0.96, progress rank 0.29 -> 0.60,
  credit before own pay +0.140 vs +0.029; stake tops 13, pounds within 1,000 u 81, none on the post. O7-learn (lab/cards/O7-learn.md,
  baseline o7_start): 1 live hour, learn (Terra on) vs control (Terra off), 24 bodies each, frozen reads from power-on after.

## The owner's direction

- 11-02: a complete system is every part learning together by backprop in the run; only DINOv3 frozen; Terra inside. Search in training
  (MuZero/AlphaZero), practice at the frontier, precise acts need planning, past + future info, all stars with infinite compute.
- 11-03: no 4-hour run ("i dont think it will learn a new skill in 4 hr or get a star", R367 NR); "without terra why isnt agent learning
  and just make random action at frontier, a human would never do that"; read the whole code, think from first principles, complete
  the system for every star; judge by gameplay, not losses or deaths. Memory: feedback-unified-learning-system-2026-11-02.

## The system: one v5 (lab/proposals/2026-11-03-one-v5.md; v4 and v3 proposals beside it)

- couch/agent/one.py: frozen DINOv3 tokens -> conv encoder -> causal transformer over 25.6 s (ALiBi) -> heads: choice, two values
  cross-fitted by body parity, pay, death, pain, Terra's progress, senses, goal heads (time-to-goal + goal policy by hindsight);
  0.3-s dynamics trained by unrolling 5.1 s; decoder. Frontier memory of places (best moment per place by stars then progress).
- Planner: 64 candidates imagined 3 s, scored by imagined pay + end value + the largest imagined rise of the progress sense (Terra's
  judgment in the weights, --pw 1); returns score discounted reach to the goal frame.
- Practice (v5): at a spot (the remembered place nearest to where a try starts) a move of up to three presses of A, B, Z is chosen
  by PUCT - Q = real outcome of the last tries of that move there (progress rise + every pay the rows got, late Terra pay included),
  P = half Terra's advice for the spot (or the nearest advised spot within 10 s of travel, else its latest advice), half the network's
  own habit, floor on one-press moves; the timing comes from imagination, the stick is re-planned every 0.3 s with the presses fixed;
  a hit ends a try. The policy's stored lesson at try rows presses what was pressed, so the habit takes up the practised moves.
- Getting there: goals weighted by predicted reach; practice anywhere in the spot's 10-s travel area; a return that times out
  practises where it ends; no random pads. Terra's button answer is attached to the spot its life practised at, and each review shows
  Terra what was tried there (tries, best rise) - its notebook.
- scripts/one.py live loop, learner process, Terra reviews/relabel/zoom/events; scripts/post_read.py (evaluation only) now also gives
  in-course decision shares by kind. Tests: couch/tests 39 in test_one.py; whole suite 320+ passed, 3 skipped.

## Record since 11-03 morning

- Dig of O5-trace3 (R367 NR on the 4-h run): life 164 s median (77% end in death); 88% of in-course decisions steered toward a
  remembered moment or back to it, 8% practised; returns arrived within 3 min 42% of the time; the frontier's best moments sit about
  970 u from the post, so post visits were pass-throughs (0.7 s; 73% walk away, 20% Chomp hit).
- R368 (O6-trace SP, v5 first cut): practice 23.7% of in-course decisions (10.1%), no random pads; 4,581 tries at 240 spots, Terra
  advised 155, ~72% of tries took its move; pounds within 300 u of the post 5 (2), none on it. Bodies walked back to an exact view
  after every try and half the returns timed out into a new far goal.
- R369 (O6-trace2 PP): area practice + nearest-spot filing + timeouts that practise: practice 47.6% (target >50%), 16,686 tries at
  2,386 spots, 250 advised, 85-95% of tries per minute from Terra's advice once it answered; pounds within 300 u 8, on the post 0; no
  life above 1,600 on the mountain; practice sits 1,000-2,000 u from the post where Terra rates highest. 20 min shows no new skill;
  47.6% is near the ceiling a 164-s life with a 65-s walk allows. Credit before Terra's pay +0.139 vs random +0.025.
- After R369, untraced: a spot without advice borrows the nearest advised spot's within its 10-s travel area.

## Open

- A learning test of v5 (does a new act appear and repeat - a climb above 1,600, a pound on the post - in frozen play from power-on
  with Terra off, against its start) needs Terra's budget and the owner's word on run length.
- Lives (164 s) and the walk back (65 s) cap practice near half the course time; both improve only as the network learns.
- Courses reset on death, so chains inside one visit (three pounds, three throws) must be done in one life.

## Repo and data

- Python about 13,600 lines (tag pre-core-trim-2026-11-02 holds what was removed). squirrel stays (L9 teacher pass, baseline reads).
- runs/core holds what the system loads and the record keeps (baselines hash-verified in lab/baselines.json, L8/L9 replays, readers,
  token projection, Terra's notebook and bar, saves). Deleting the rest of runs/ waits for the owner's override naming the paths.
- Films: runs/lab/O3-run/20261102-160902/film_s9001_bodies0-3.mp4; runs/lab/O5-trace3/20261103-003945/film_at_post.mp4.
