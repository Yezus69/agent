# State (core, 2026-11-07 22:25): no teacher from here (owner 11-07 night). The closed-form actor-critic learns the pound in 30 min when told the outcome (R468, quarantined); on its own HUD pays one hour moves coins nothing over plain play (R469, R470) but doubled post pounds unpaid (R470, P~0.06); O53 continues its statistics for a second hour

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
- **R466 VN (O48-solve):** minutes 30-60 solve vs shuffled: deaths 12.9 vs 19.2 per body-h (-33 percent, CI -43..-21; solve falls
  15.1 -> 12.9 -> 12.4 -> 13.4 while the control rises 16.8 -> 20.2), coins 18.2 vs 25.6 (-29 percent, CI -41..-15, the primary),
  pounds 17 vs 22, time within 1,000 u of the post 9.9 vs 17.1 percent, still share 0.47 vs 0.38, stars 0 vs 1. The rule
  optimises; the objective (death -1, coin +0.1) buys safety, as the offline critic predicted.

- **R467 BR (O49-oracle, quarantined):** with a telemetry oracle paying 3.0 per pound landing, the learner got 9 oracle pays (card
  needed 10; control 15) and pounded 4 vs 8 in minutes 30-60; deaths -44 percent, half the time near the post. Fear from the
  fixed -1 per death beats a true +3 per pound. Offline, the HUD-only critic (a death only ends the life) rates the post top 0.028,
  beside 0.022, 1,000-3,000 u away 0.018: the death zone comes from D032's -1, not from the game.

- **R468 SP (O50-oracle, quarantined, D059 death cost 0):** oracle 3.0 per pound landing, minutes 30-60 solve 15 pounds on 10
  bodies vs shuffled 2 on 2 (bootstrap over bodies CI 2.1-39x, P <= 1.3x 0.003); oracle pays by 15 min 5,2,7,8 vs 2,7,2,0;
  lives with 2+ pounds 6 vs 2, with 3 1 vs 1; deaths 18.7 vs 18.2, coins 26.7 vs 25.0; stars 0 vs 1. B0 answered for this
  learner: the outcome sense blocks the pound, not the learner, once the fixed death cost is off.
- **R469 VN (O51-hud0, own HUD pays only, death cost 0):** coins 23.2 vs 23.9 (-3 percent, CI -21..+19), pounds 2 vs 9; the fast
  layer moved no more than its control (logit change 0.057 vs 0.051): coins at 0.1 each are too weak a pay, R466's change came
  from the -1 per death.
- Offline on O39 control keys (scratchpad off/poundsense.py, 9 post landings, small): after a pound on the post vs one on open
  ground the value sense FALLS (AUC 0.16-0.25), progress and event senses ~chance (0.45-0.64); 2-s scene change 0.85 (place-confounded).
  R195: a world-model button-contingency sense fires on jumps, not interactions. Only Terra's close-up check has named the pound (R385).

- **R470 VN (O52-coins, own HUD pays, --write 1000, death cost 0, vs shuffled and the frozen start network):** coins 30-60
  25.2 vs frozen 24.4 (+3 percent, CI -13..+22), shuffled 18.1 (random writes of that size hurt play); deaths -25 percent vs
  frozen but the shuffled arm's fell too; unpaid pounds on the post 20 vs 10 vs 10 (P ratio <= 1 ~0.06), lives with 2+ pounds 8/4/2.
- Offline (scratchpad off/actor_hud.py, O39 control keys): HUD-only actor held-out r 0.054 vs shuffled 0.010 - coins carry a
  move signal, too weak to show in one hour. Kept replays hold no star inside their windows.

## Next, in order (the owner, 11-07 night: improve with no judge or teacher; "humans figure it out on their own")

1. O53-hour2 (running 22:20-23:21): writers continue O52's statistics (--write-from, 8770d79e) on seed 9292; primary pounds,
   continuing solve vs frozen start; the learner frozen after hour 1 is the frozen point of the curve. Read with
   /tmp/claude-1000/-home-yezus-agent/79f8067c-a316-410e-947f-3a5ec68aab98/scratchpad/{pounds,curve,boot52}.py.
2. If pounds replicate: keep accumulating hour by hour, each hour a frozen point beside the start network (the learning curve).
   If not: the own HUD pays are too sparse for the act; the next lever is an own sense of world change for the pound.
- **Odds (calibrated):** several different stars from a long run started now: under 5 percent. O53 pounds >1.3x frozen: 35.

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
