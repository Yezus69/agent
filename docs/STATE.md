# State (core, 2026-11-07 12:00): the closed-form actor-critic learns caution from the -1 per death (R466 VN, R467 BR): it leaves the Chomp even when an oracle pays the pound; without that fixed cost the critic rates the post area above the course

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

## The learner since 11-07 09:30 (commit 6956fcda): closed-form actor-critic in the fast layer

- Replaces the 3-s outcome writer. No gradient step, no LLM; the start network stays frozen, only buffers fast_w / fast_w2 change.
  Critic: LSTD(lambda 0.95) of every own pay on the whitened state + bias (prior 10 rows per weight). Every decision is graded by
  its GAE advantage (lambda 0.9); the actor statistics are linear in the critic weights (B = Bc + T w), so each solve re-grades
  the whole lifetime with the current critic. Natural-gradient ridge solve over the state and 2,048 random ReLU features of it,
  per-state change squashed at 4 nats, RMS change capped at --write-cap 1.0. --write-shuffle 1: decisions credited with another
  body's pays and TD errors. Costs ~7 ms per tick (random features inside the planner).
- Offline on O39's control replay (22 bodies fit, 10 held out; scratchpad off/*.py, session 79f8067c): state encodes airborne
  (AUC 0.98) and an A press in the last 0.3 s (0.86); the critic predicts held-out 33-s returns at r 0.80 (0.78 HUD + deaths
  only) and death in 10 s at AUC 0.98; the solved actor predicts held-out advantage at r 0.068-0.070 vs 0.00 shuffled; the old
  writer on the same data -0.001 (it credited 4,718 of 173,993 decisions). Random features 0 -> 2,048 -> 6,144: 0.061 -> 0.069 ->
  0.071 (data-limited: train 0.15-0.3). A prior proportional to the data covariance never regularizes the direction.
- Two negative findings: (1) leverage novelty x'S^-1x in the state finds new places at AUC only 0.64, per-button uncertainty on
  the post top is only ~20 percent above elsewhere - neither is a usable drive; (2) the critic from own pays values the post area
  at -0.41..-0.49 against -0.05 elsewhere in the course: learning from HUD and deaths alone steers away from the Chomp. The post
  top gets 111 decisions in 25 body-h (A pressed 48 percent, Z 23): exposure and an outcome sense for the pound limit it.
- **R466 VN (O48-solve):** minutes 30-60 solve vs shuffled: deaths 12.9 vs 19.2 per body-h (-33 percent, CI -43..-21; solve falls
  15.1 -> 12.9 -> 12.4 -> 13.4 while the control rises 16.8 -> 20.2), coins 18.2 vs 25.6 (-29 percent, CI -41..-15, the primary),
  pounds 17 vs 22, time within 1,000 u of the post 9.9 vs 17.1 percent, still share 0.47 vs 0.38, stars 0 vs 1. The rule
  optimises; the objective (death -1, coin +0.1) buys safety, as the offline critic predicted.
- Cleanup D058: 186 replay files deleted (2,367 GB), runs/lab/CLEANUP_2026-11-07_replays.txt; 2.3 TB free.

- **R467 BR (O49-oracle, quarantined):** with a telemetry oracle paying 3.0 per pound landing, the learner got 9 oracle pays (card
  needed 10; control 15) and pounded 4 vs 8 in minutes 30-60; deaths -44 percent, half the time near the post. Fear from the
  fixed -1 per death beats a true +3 per pound. Offline, the HUD-only critic (a death only ends the life) rates the post top 0.028,
  beside 0.022, 1,000-3,000 u away 0.018: the death zone comes from D032's -1, not from the game.

## Next, in order

1. Owner's call on D032 (a death costs -1 even before any progress): B0 again with --death-cost 0 (a death costs only the life,
   its coins and the walk back), oracle on, same seed. Pounds rise -> the learner learns the act once fear is not hand-set.
2. Then an outcome the agent senses for the pound (teacher-checked tries written into the critic during training).
- **Odds (calibrated):** several different stars from a long run started now: under 5 percent. B0 with death cost 0: about 45.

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
