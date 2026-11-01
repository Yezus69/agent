# Handoff 2026-11-01: raise the odds of a star (D046)

Read first: this file, docs/STATE.md, D042-D046 in lab/decisions.jsonl, results R303-R307.

## The owner's direction (D046, his words)

> "Records reset at every 6-minute restart, so the commute pays again each time doesnt make sense. paying agent for repeating the
> commute it already does well is waste of time, compute, resource, and drowns out real frontier learning signals that agent
> currently lacks. Also Terra should spend most of its budget judging or grading frontier progress or new ground ... learning same
> route over and over is not learning but overfitting. we should also enable --judge-zoom live too ... We need to provide all tools
> to Terra to increase our odds but without cheating. remember end goal is to build a learning agent that keeps on learning given
> enough compute, time and experience ... we can not just run days of continuous training without some proof on tiny runs that shows
> sign of life before more compute is given. Next session needs to complete the full system and increase the odds of star
> significantly."

The verdict of every run is progress toward stars, never survival (D043):
- the climb toward the King Bob-omb star (Q4's primary);
- lives near the Chain Chomp's post;
- the summit approach, coins and stars.

## Where things stand (all committed on core, nothing running)

- **The full build (36f485d2, 59251269).** Every part is behind a switch that defaults off. With all switches off it trains and plays
  bit-identically to 68586e07. The flags are in lab/cards/L6-run2.md.
  - **Memory:** the player's state is stored per replay row and training windows start from it (`--burn-in 16`).
  - **Senses as world-model inputs:** health, lives, coins, stars, the paid level and its gap to the record, and the session clock
    enter with each frame and are rebuilt from the state (`--use-sc`).
  - **Senses that shape the state:** pain, death and 3-s danger are predicted with gradient into the world model (`--wm-senses`); the
    progress sense's loss joins the world model's (`--ps-wm`).
  - **Imagination:** predicted pain and progress form their own value stream (`--sense-adv`); predicted death ends the return
    (`--cont-im`).
  - **Replay and bookkeeping:** event-centred replay on deaths and pain only (`--live-focus`, `--focus-harm`); deaths booked at the
    fade's start (`--death-at a`).
  - **Off:** curiosity and hindsight goals.
- **Measured.**
  - R303: the learner is kernel-bound; the PRO 5000 is no faster than a 4090.
  - R304: Luna cannot replace Terra as the reviewer (within-life order 0.71 vs 0.946).
  - R305 (L6-trace, 15 min): the progress sense drives 19 percent of the world model's step. Frontier imagination no longer drifts
    (+0.02 vs -2.12 sense units in 15 steps). The pain head foresees hits at AUC 0.84. But imagination is only 5.5 percent of the
    actor's step, and frozen play has not improved.
  - R306 (L6-run, stopped at 25 minutes): self-imitation tripled on the commute.
  - R307 (L6-run2, stopped at 10 minutes): `--focus-harm` and `--sense-adv` held self-imitation at 0.17.
- **Parent q4_pay_learn** (runs/lab/Q4-pay/20261031-035531/learn/learner.pt), read with today's code on seed 9001 (48 lives):
  course before a first death 46, deaths 8, within 5,000 of the summit 27, within 300 of the post 6, within 1,000 of the post 12,
  coins 1.06 per life, climbs above 1,600 on the path 0. Always re-read the parent with current code: its read differs from R300's
  for reasons that predate the build.
- **Codex.** The meter is at 62 of the 80 cap until 11-04 19:11. The account shows two free full-reset credits. They are the
  owner's - ask before using one.

## Why the odds of a star are low (measured, docs/SYSTEM.md)

1. **Pay goes to the commute.** Records reset at every 6-minute restart, so the castle-to-course walk is paid again each session:
   about 6.5 units per session, 98.5 percent of all pay. The mountain earns 1.5 percent. The critic values the castle at 1.64 and
   the mountain at 0.12, and self-imitation copies the commute. Terra's relabel does the same: for restart-born lives `relabel()`
   pays rises from the life's first rating, so the commute is paid again there too.
2. **Terra's budget goes to the commute too.** Every review spreads its 96 frames over the whole life, and about a third of each life
   is the commute. Terra sees one frame per 1-4 s, so it rates places, never acts like a pound.
3. **No act is credited.** Pounding the post 3 times - Terra's own way to the nearest star - has never been seen near the post. The
   parent passes within 300 units of the post in 6 of 48 frozen lives and never pounds it.
4. **Imagination barely moves the actor** (5.5 percent of its step) even now that it is trustworthy at the frontier.

## The plan, in order, each step gated

### Step 0 - offline, no game time, about 2 hours

Choose the pay rule on stored play, before any run.

Recompute, on stored replays (L6-trace's and Q4-pay's, with their stored payments and evaluation-only zones), what each candidate
rule would pay in each zone: castle grounds, castle, commute, lower battlefield, mountain path, white slope, Chain Chomp area, post.
The rule must use only the agent's own senses (the progress-sense level and its own history), never positions (H1).

The candidates:
- **(a) today:** session records that reset at every restart;
- **(b) lifetime record:** the record carries over every restart;
- **(c) competence-relative record:** pay only levels above the agent's own recent typical peak (for example the 75th percentile of
  its session peaks over the last hour, per body or pooled). The commute never pays, a lucky one-off does not raise the bar forever,
  and the bar rises as the agent improves. This is the owner's "pay only what it does not yet do", and it carries to any game;
- **(d)** (c) plus a small anchor for the commute (a KL to the slow actor, `--kl-actor`, or a higher gamma such as 0.999, so
  frontier pay flows back to the walk that leads there).

Apply the same rule to `relabel()` and `repay_records()` in scripts/squirrel.py, not only to `Progress` (they now pay the commute
too). The relabel's Terra ratings drift about 3 points between reviews (R233), so cross-session records should run on the progress
sense's scale.

Pass (set before computing):
- frontier zones (path, slope, Chain Chomp area, post) get at least half the pay;
- the commute gets at most a fifth;
- gross over net stays near 1, so view flicker is not paid (R250);
- the dead-end hillside is not paid above the path (R254).

Prior art: R179/R180 (a familiarity-discounted place reward still paid the familiar castle grounds - check for the same failure),
R230 (paying a held best paid view noise). Write a test that fails if the commute is paid again after a restart.

### Step 1 - Terra on the frontier, built and traced on stored lives

- **Which lives:** most reviews go to lives whose progress-sense peak beat the agent's recent typical peak - the frontier. Keep about
  1 in 5 at random so the sense stays calibrated everywhere and the control can be shuffled.
- **Which frames:** a review covers the life from the course entry, or from where the sense first passed the agent's usual level, to
  its end. It does not cover the whole life.
- **`--judge-zoom` live** (built in 7ce88c1c, never run live; test `test_zoom_rerates_the_biggest_rise...`): Terra re-rates the
  stretch with the biggest rise at about 3 frames a second, so getting on top of the post and the post sinking become rated steps.
- **Terra's tools, without cheating:**
  - its own notebook per star, written by Terra from the brief and its own knowledge (D009). For each star it writes its own
    milestones - for the gate, reach the post, get on top, pound, post lower, three times, gate open, star. Every frame is rated
    against the next milestone, so the frontier gets fine steps;
  - the review schema's `next` field (couch/agent/judge.py REVIEW_NEXT) for the lesson of each life, kept in the notebook;
  - never positions, telemetry, developer routes or placement (H1, H2, H4).
- **Budget:** about 3 percent of the weekly cap per arm-hour at 20 reviews per 2 minutes. Spend it on the frontier and zoom.

Check on stored lives (scripts/terra_review.py) that frontier-only reviews and zoom rate the right moments - for example Mario on
top of the post above Mario beside it. Do this before any live run.

### Step 2 - complete system, short live runs with sign-of-life gates (the owner's correction: no long run without proof)

- **Trace:** 15 minutes, the exact command, both arms - the full system with the new pay rule, frontier reviews and zoom, against
  L3's system. The template is lab/cards/L6-run2.md; scripts/l6_watchdog.py checks the stop rules. The first window checks:
  - pay by zone;
  - review frames by zone;
  - zoom calls answered;
  - self-imitation weight, presses and entropy steady;
  - no hack meters above 0.3;
  - D038 surgery: scripts/surgery.py reads the senses before hits and deaths and imagination drift.
- **Sign of life:** 1 hour, frozen reads at 30 and 60 minutes. Set the bars before running. For example, at least 3 of these:
  - frontier zones earn most of the pay;
  - training visits (per Bob-omb visit, never per tick) that reach the post area or the mountain path at least double from the
    first 15 minutes to the last;
  - any ground pound within 300 units of the post (evaluation telemetry);
  - Terra's per-life peak rating rising;
  - frozen course entries at least 0.9 times the parent's.
- **Then 3 hours, then longer** (the owner's reset credits), only after the hour shows sign of life.

## Odds (calibrated - keep them, update only on evidence)

- **Today's system:** a star in a 3-hour run, under 5 percent; Q4's climb bar, about 12 percent.
- **With the plan done well:**
  - sign of life in Step 2's hour, about 35 percent;
  - a first learned star within about 3 days of gated runs, about 10 percent.

The owner asked for 20-30 percent; I could not give that honestly. What would raise it is Step 2 showing pounds near the post or
visits to the post area doubling.

Basis: no learned policy here has ever taken a star, and the post has never been pounded. But the parent already reaches the post
area in 1 of 8 lives, and every piece above addresses a measured cause.

## Lessons from this session (do not repeat)

- Count per visit or per life, never ticks per hour (R302). Judge by star progress, never deaths (D043).
- Card values must not contain a colon followed by a space; `lab.py decide` must not contain `;`, `(` or `)`.
- Run lab.py on its own command.
- Telemetry may never promote or roll back a checkpoint (H1).
- `scripts/surgery.py` was broken from 65cb9e4a to fca0eb00 (a deleted buffer) - run surgery on every new build's trace.
- New code goes behind switches. Check bit-identity with them off (the old-vs-new update comparison, and the frozen-play equivalence
  on the parent). Inject bugs to prove the tests catch them.
