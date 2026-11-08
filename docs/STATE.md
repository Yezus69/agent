# State (core, 2026-11-08 05:40): with NO teacher, judge or LLM the agent learns to collect coins from its own HUD pays - frozen copies +26 (R473) and +39 percent (R474, merged 3 learners) in lock-step, +18.5 percent in REAL TIME (R476 PP); pounds and stars do not improve

## Where the system stands (the truth, with sources)

- **Distance to the bar:** 1 of 120 stars ('Behind Chain Chomp's Gate'). Frozen weights, no LLM: 8 real-time stars in 946 body-h
  (R407 2, R410, R412 2, R424, R426, R430). Training with Terra: 9 in 1,187 body-h. No rung passed.
- **No second star** in 161.5 holder body-h; holders never above y 1,601 (summit 4,193). No online run has made frozen play better (R432, R453-R458).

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
- Offline on O39's control replay (scratchpad off/*.py, session 79f8067c): critic r 0.80 on held-out 33-s returns, death in
  10 s AUC 0.98; solved actor held-out r 0.07 vs 0.00 shuffled (old writer -0.001). Leverage novelty (AUC 0.64) and per-button
  uncertainty are not usable drives. The critic from own pays with the -1 per death values the post area -0.41..-0.49.
- **R466 VN / R467 BR (11-07):** with D032's -1 per death the learner learns caution (deaths -33 percent, coins -29) and avoids
  the Chomp even when an oracle pays the pound.

- **R468 SP (O50-oracle, quarantined, death cost 0):** oracle pound pay, pounds 30-60 15 vs 2 (CI 2.1-39x): the learner learns
  the pound in 30 min when paid the outcome and not afraid (R467 with -1 per death: 4 vs 8).
- **R469 VN (O51-hud0, own HUD pays only, death cost 0):** coins 23.2 vs 23.9 (-3 percent, CI -21..+19), pounds 2 vs 9; the fast
  layer moved no more than its control (logit change 0.057 vs 0.051): coins at 0.1 each are too weak a pay, R466's change came
  from the -1 per death.
- Offline on O39 control keys (scratchpad off/poundsense.py, 9 post landings, small): after a pound on the post vs one on open
  ground the value sense FALLS (AUC 0.16-0.25), progress and event senses ~chance (0.45-0.64); 2-s scene change 0.85 (place-confounded).
  R195: a world-model button-contingency sense fires on jumps, not interactions. Only Terra's close-up check has named the pound (R385).

- **R473 SP (O55, pre-registered, seed 9494):** 3-h frozen copy +26 percent coins vs start (CI +10..+44), shuffled copy -6.
- **R474 SP (O56-three, seed 9604):** three learners x 55 min from the 4-h statistics, merged (13.25 M rows, ~380 body-h): frozen
  copy 29.98 coins per body-h vs start 21.55 (+39, CI +21..+61); 3-h copy +31 again; shuffled copy -3; merged vs 3-h copy +6
  (CI -8..+24): the coin curve flattens near 30. Pounds 0.48 vs 0.48, stars 0 vs 1 (the start network).
- **Why stars do not move:** in every star life the star came 5.7-22 min after the third pound; the critic's horizon is 33 s
  (gamma 0.997), so a star can never credit the pounds or the release, and from the release the bodies wander for minutes.

- **R475 BR (O57-rt):** real-time read with 32 bodies and three arms: 10-11 percent late decisions in every arm (the planner now
  costs 18 ms vs 13 on 11-05). With 24 bodies and two arms (O58-rt) late decisions are 0.5 percent.
- **R476 PP (O58-rt, real time, seed 9701, 39.4 body-h per arm):** merged copy 26.05 coins per body-h vs start 21.95 (+18.5,
  CI +4..+35, P <= +10 percent 0.13): the gain survives real time at half its lock-step size. Late decisions 0.6 / 0.4 percent,
  frame-to-pad p50 53 ms, p95 109 ms. Deaths equal, stars 0 / 0, post pounds 14 vs 4 (lock-step R474 26 vs 26: not shown).
  lives.jsonl now records coins per life (since R476) so coin reads can be bootstrapped over bodies.

## Next, in order (the owner, 11-08 06:00: "more coins doesn't show progress, a star does"; several stars, no LLM, no judge)

- **R477 [analysis]:** after a release the star is ON SCREEN a short walk away; bodies took it 26 min later or never (3 of 4).
  If the agent walked to the star it sees, the star would follow the pounds within ~30 s and the present 33-s credit would
  pay all three pounds (a burst of 3-4 s): no long horizon needed. The release is visible in own tokens (AUC 0.99, 3 lives).
1. Offline, no fleet: a star memory from the agent's own star moments (frames before the HUD star count rose = what it
   touched); test it lights on the star in post-release frames and not on coins or the HUD's star icon. Prior art: approach
   bonuses taught camera spinning and idling (09-21..09-30), so approach must come from the star pay, not a bonus.
2. Card: merged learner + the star memory as the planner's goal; primary release-to-star time and stars per release.
- **Odds:** several Chomp stars from frozen weights via this chain about 10 percent; different stars under 5.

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
