# State (core, 2026-11-08 14:30): no teacher, judge or LLM - a star sense learned in one shot from the agent's own star + an innate stick reflex: 13 stars in 435 body-h, 12 of 15 Chomp releases converted in ~1.5 min (R479-R482; reflex off 2 stars in 160 body-h); the walk is not yet learned into the weights (R481)

## Where the system stands (the truth, with sources)

- **Distance to the bar:** 1 of 120 stars ('Behind Chain Chomp's Gate'). Frozen weights, no LLM: 8 real-time stars in 946 body-h
  (R407 2, R410, R412 2, R424, R426, R430). Training with Terra: 9 in 1,187 body-h. No rung passed.
- **No second kind of star** yet; holders never above y 1,601 (summit 4,193).

## Why it never improves: the learning rule (11-07 morning, 0 Codex)

- **Not the eyes.** The stored 64-number tokens read on-post-top vs beside at AUC 0.97 and airborne vs standing on the top at 0.91
  (R431); the network's own state keeps on-top (0.99) but airborne only at 0.62 and its A press 2-3 ticks ago at 0.73 (R432).
- **Gradient learning on shared weights drowns rare successes and rewrites what the agent knows.** Own-play learning rewrote the
  trunk and lost the route in 10-20 min (R453-R456); with the trunk frozen the heads still unlearned the pound (R456: 0 vs 12
  landings; 27 verified rows in memory, 0 in batches by the end). A self-made event sense trained on 27 positives fired on pounds
  anywhere 2,169 times and its pay wrecked play (R457/R458).
- Offline (11-07): writing outcomes into a whitened linear layer on the state is local (+0.52 at the post top, +0.02 elsewhere);
  successes alone teach where, never when - failures must be written too; outcomes independent of the action cancel.

## The learner since 11-07 09:30 (commit 6956fcda): closed-form actor-critic in the fast layer

- Replaces the 3-s outcome writer. No gradient step, no LLM; the start network stays frozen, only buffers fast_w / fast_w2 change.
  Critic: LSTD(lambda 0.95) of every own pay on the whitened state + bias (prior 10 rows per weight). Every decision is graded by
  its GAE advantage (lambda 0.9); the actor statistics are linear in the critic weights (B = Bc + T w), so each solve re-grades
  the whole lifetime with the current critic. Natural-gradient ridge solve over the state and 2,048 random ReLU features of it,
  per-state change squashed at 4 nats, RMS change capped at --write-cap 1.0. --write-shuffle 1: decisions credited with another
  body's pays and TD errors. Costs ~7 ms per tick (random features inside the planner).
- **R468 SP (O50-oracle, quarantined, death cost 0):** oracle pound pay, pounds 30-60 15 vs 2 (CI 2.1-39x): the learner learns
  the pound in 30 min when paid the outcome and not afraid (R467 with -1 per death: 4 vs 8).
- **R469 VN (O51):** own HUD pays at --write 100: the fast layer moved no more than its control; from O52 on --write 1000.
- Offline on O39 control keys (scratchpad off/poundsense.py, 9 post landings, small): after a pound on the post vs one on open
  ground the value sense FALLS (AUC 0.16-0.25), progress and event senses ~chance (0.45-0.64); 2-s scene change 0.85 (place-confounded).
  R195: a world-model button-contingency sense fires on jumps, not interactions. Only Terra's close-up check has named the pound (R385).

- **R474 SP (O56-three, seed 9604):** three learners x 55 min from the 4-h statistics, merged (13.25 M rows, ~380 body-h): frozen
  copy 29.98 coins per body-h vs start 21.55 (+39, CI +21..+61); 3-h copy +31 again; shuffled copy -3; merged vs 3-h copy +6
  (CI -8..+24): the coin curve flattens near 30. Pounds 0.48 vs 0.48, stars 0 vs 1 (the start network).
- **Why stars did not move:** without the reflex the star came 6-22 min after the pounds (bodies kept pounding the stump).

- **R475 BR (O57-rt):** real time needs at most 24 bodies and two arms (32 x 3: 10-11 percent late decisions).
- **R476 PP (O58-rt, real time, seed 9701, 39.4 body-h per arm):** merged copy 26.05 coins per body-h vs start 21.95 (+18.5,
  CI +4..+35, P <= +10 percent 0.13): the gain survives real time at half its lock-step size. Late decisions 0.6 / 0.4 percent,
  frame-to-pad p50 53 ms, p95 109 ms. Deaths equal, stars 0 / 0, post pounds 14 vs 4 (lock-step R474 26 vs 26: not shown).
  lives.jsonl now records coins per life (since R476) so coin reads can be bootstrapped over bodies.

## Star sense and reflex (11-08, commits 2ff62c3b..d7fd2b51; memory project-closed-form-actor-critic-2026-11-08-star.md)

- R477: after the Chomp's release the star is on screen; bodies kept pounding the stump for minutes (habit), star 6-26 min later.
- Key = the DINOv3 768 patch that VANISHED when the HUD star count rose (scripts/star_key.py, one own star, kept in net.fast_star).
  64-d tokens, whole-frame gemb and the planner's reach head do not find the star (R477 numbers, scratchpad off/*.py).
- StarSense (scripts/one.py): per-position running mean removed (HUD icon never fires), 98th-percentile bar, steady 5-of-8
  frames at one spot (sparkles out, R478), habituation to chased shapes that never pay (v3, tested). Reflex: stick only, toward
  the sighting, 2 s; decisions go to the writer, so star pay credits them. --star-reflex 1.
- R479/R480 PP (O60, O61): 10 of 10 finished releases with the reflex became stars, median 68.5 s (vs 18 of 41 without,
  P 0.001); extra pounds came from the reflex itself, not star credit; v3 mean bug fixed 61636f7b.
- R481 UP (O62, seed 9811): reflex-learned weights with the reflex OFF 2 stars vs 0, but 11-13 min after release: the walk
  to the star was NOT learned into the weights; same weights pounded 38 (off) vs 13 (on): per-arm pounds are noise.
- R482 PP (O64): three reflex learners 3 stars in 154 body-h, 2 of 5 releases (3 cut by restarts, two 'lives unreadable'),
  merged 20.8 M rows (runs/lab/O64-three/20261108-132400/merged). DAY TALLY: reflex on 13 stars / 435 body-h, 12 of 15
  finished releases, median 86 s to the touch; reflex off 2 stars / 160 body-h, 2 of 5 (11-13 min). Script: scratchpad tally.py.
- R483 UP (O63-rt, real time): no release in 39.5 body-h per arm; timing clean (0.42 percent late). Sizing: ~7 h at 24 bodies.
- Owner 11-08 16:20: SM64 stays the game; the same code must take every star and beat it (and carry to Bloodborne), so a
  hand-written behaviour is not the mechanism. Since 3f382a7a the sense's view (3x4 cells + seen) is an INPUT of the learned
  layer and its critic (--star-sense); star pays teach the pushes; the reflex is a training scaffold; claims read reflex OFF.
- R484 VN (O65-sense): sense as input + reflex scaffold: 1 star in 145 body-h; the learned map pushes down-right in every
  cell (no direction toward the star): ~1 star per learner-hour cannot teach a skill. R485 NR (O66 stopped, premise failed).
- Lesson: rare pays only choose; skills must come from dense own experience. Candidates: a sense of persistent world changes
  the agent causes (post sinks, Chomp leaves, gate breaks; R477: release visible in own tokens AUC 0.99) to pay and credit the
  steps toward a star; hindsight 'reach what I see' learned from all own motion (prior: learned stick servo 58-60 percent).

## Still true

- Post funnel (deep diagnosis 11-06): near the post 7,452 lives -> on top 342 -> pound 105 -> release 11 -> star 5; on top 62%
  of decisions press nothing; the Chomp knocks Mario off within 0.2-0.4 s. No own sense values the pound.
- Myopia: gamma 0.997 = 33-s horizon (ONE_GAMMA, untested). Imagination ignores presses (R449-R452).
- Frozen-read noise ~30% at ~24 body-h; keep frozen reads on the 4090s (PRO 5000: 6-7% late pads).

## Code and tools

- Start network: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt. Flags: --write* (11-07), --oracle-pound (D004
  quarantined), --cf, --cf-hard, --re, --opt, --awr-pos, --ent-floor, --train-only; ONE_GAMMA. Tests run inside cards.
- The owner's direction (11-05..11-07): learn to play any game from own experience, better over time; Terra teaches in training
  only (H7) and calls must fall; simple beats complex; no more runs that hope for a miracle; solve the core learning problem.
