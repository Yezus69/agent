# State (core, 2026-11-07 08:40): first gameplay gain from the agent's own outcomes, no gradient step, no LLM (R463 PP: HUD outcomes + deaths written into a fast policy layer, coins +17%, post pounds 17 vs 7, a star; one seed); sealed frozen read O46 and replication O47 read about 10:10-10:25

## Where the system stands (the truth, with sources)

- **Distance to the bar:** 1 of 120 stars ('Behind Chain Chomp's Gate'). Frozen weights, no LLM: 8 real-time stars in 946 body-h
  (R407 2, R410, R412 2, R424, R426, R430). Training with Terra: 9 in 1,187 body-h. No rung passed.
- **No second star** in 161.5 holder body-h; holders never above y 1,601 (summit 4,193).
- **No online run has ever made frozen play better** (R432, again R453-R458).

## Why it never improves: the learning rule (11-07 morning, 0 Codex)

- **Not the eyes.** The stored 64-number tokens read on-post-top vs beside at AUC 0.97 and airborne vs standing on the top at 0.91
  (R431); the network's own state keeps on-top (0.99) but airborne only at 0.62 and its A press 2-3 ticks ago at 0.73 (R432).
- **Gradient learning on shared weights drowns rare successes and rewrites what the agent knows.** Own-play learning rewrote the
  trunk and lost the route in 10-20 min (R453-R456); with the trunk frozen the heads still unlearned the pound (R456: 0 vs 12
  landings; 27 verified rows in memory, 0 in batches by the end). A self-made event sense trained on 27 positives fired on pounds
  anywhere 2,169 times and its pay wrecked play (R457/R458).
- **Writing an outcome directly into weights is local.** Offline (scratchpad keys.py / write_test.py, three replays O39 control,
  O38 heads, O18-dense, 24 real pound landings, telemetry for evaluation only): a closed-form write of the 16 pounds of two replays
  into a linear layer on the policy's state, with the agent's own typical states as the prior, lifts P(Z) airborne above the post
  top on the third replay 0.27 -> 0.79 while airborne elsewhere moves +0.01 and the background +0.02 (AUC top-air vs elsewhere
  0.71 -> 0.97). Unwhitened writes spill (+0.13 background).
- **Successes alone cannot teach timing.** The same writes lift Z standing on the top as much (AUC airborne vs standing 0.44-0.52
  for every key: state, per-frame view, motion, raw centre tokens). With failures written too, the difference is there: the state
  separates them at 0.83, state + per-frame view + motion at 0.90 (held-out replay, ridge). Self-imitation and positive-only labels
  learn where, never when.
- Writes whose outcome does not depend on the action cancel: the target (executed action - policy) has zero mean when the outcome
  is independent of the choice, so noisy general outcomes (progress, novelty) cannot bias it, only add noise.

## Outcome writes (built 11-07, commits 5eaecbd1, 862f0150)

- Net: buffers fast_w (32 x 768), fast_mu, fast_sd; act() adds ((h - mu) / sd) @ fast_w.T. Zero at start: identical play.
- Driver --write B: every pay through ring.reward with a sign (coin, star, progress record +; death -; not lost restarts) credits
  the lit decisions of the 30 ticks before it (decay 10 ticks) with target B * sign * (executed pad - policy probs); A += x x', B +=
  y x'; every 100 ticks fast_w = B (A + prior * d * C + eps)^-1, C = covariance of the first 20,000 decisions' states. Keeps 240
  ticks of decisions (a sensed death arrives ~6 s after the fade; R461). --write-shuffle 1 credits random decisions (control).
- Test: couch/tests/test_one.py::test_outcome_writes_credit_only_the_decisions_before_an_outcome_and_stay_local fails if a
  decision after the outcome is credited or if a 10-s-late death cannot reach its decision.
- **O44-write R462 VN:** 60 lock-step min, coins 22.9 vs 21.5 per body-h (shuffled), deaths 17.7 vs 16.1, flat curve. 98% of
  outcomes were progress records ("keep moving"): the policy moved little and the same everywhere (KL 0.05, P(still) -0.1).
  Defects found in the reading, both fixed with failing-first tests (commit 0aa59a04): the target compared the move with the
  policy, not with the planner/practice distribution it was drawn from (writes copied the planner's habits); the control credited
  held ticks. --write-progress 0 writes only HUD outcomes (coins, stars) and deaths.
- **O45-hud R463 PP:** fixed writer, HUD outcomes (coin, star +) and deaths (-) only, 60 lock-step min, seed 9191: coins 26.1 vs
  22.4 per body-h in minutes 30-60 for shuffled writes (+17%, bootstrap over minutes CI +0.5..+36.5), post pound landings 17 (10
  bodies) vs 7 (6), body-clustered p 0.047, 91 vs 64.5 s on the post top, one star (body 5) vs none. Partial: one seed, deaths
  unchanged, and the policy moved the same way everywhere (press A more, +0.10..+0.19; KL 0.11-0.15), not place by place.
- **Running (08:35):** O46-read - O45's written net vs the start network, frozen, real time, seed 9301, 90 min (4090s).
  O47-hud2 - O45 repeated on seed 9301 for 105 min, both arms lock-step on the PRO 5000. O47 stops if O46 shows late pads > 5%.

## Next, in order

1. Read O46 (frozen: does it stay in the weights) and O47 (does it replicate and keep rising).
2. The pound needs an outcome the agent does not sense itself. Owner's pick pending: Terra checks the tries on the post top and
   each verified pound (+) and checked failure (-) is written once (contrast teaches when; Codex ~1-2% of the meter per hour;
   needs check targeting), or the quarantined oracle (D004) as a zero-cost B0 test of this learner first.
3. Then long runs where writes accumulate, with novelty (new frontier states) as a positive outcome for directed exploration.
- **Odds (calibrated):** several different stars from a long run started now: under 5%. O45 shows a coin curve: about 25%.

## Still true

- Post funnel (deep diagnosis 11-06): near the post 7,452 lives -> on top 342 -> pound 105 -> release 11 -> star 5; on top 62%
  of decisions press nothing; the Chomp knocks Mario off within 0.2-0.4 s. No own sense values the pound.
- Myopia: gamma 0.997 = 33-s horizon (ONE_GAMMA, untested). Imagination ignores presses (R449-R452); the planner's ranking of
  same-state alternatives carries no information about realised outcomes (R432) - the writes bypass it.
- Frozen-read noise ~30% at ~24 body-h; keep frozen reads on the 4090s (PRO 5000: 6-7% late pads).

## Code and tools

- Start network: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt. Flags: --write* (11-07), --oracle-pound (D004
  quarantined), --cf, --cf-hard, --re, --opt, --awr-pos, --ent-floor, --train-only; ONE_GAMMA. Tests run inside cards.
- The owner's direction (11-05..11-07): learn to play any game from own experience, better over time; Terra teaches in training
  only (H7) and calls must fall; simple beats complex; no more runs that hope for a miracle; solve the core learning problem.
