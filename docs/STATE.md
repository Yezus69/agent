# State (core, 2026-11-06 00:50): the agent gets better from its own play (R412); tonight's chain of Terra-sparse runs toward a new star: bodies 21, 19 and 4 took their first (Chomp) stars (R419-R421); three false stars from the screen counter (fixed: a star counts after 30 s of steady screen reads); time near the post is falling; link 4 from 00:43, link 5 ~02:30, then a frozen read with no LLM (O17-curve, ~04:20)

## Where the system stands (the truth, with sources)

- **Distance to the bar:** 1 of 120 stars ('Behind Chain Chomp's Gate'). Taken 5 times in training with Terra in the loop
  (R402-R405, R411) and 3 times by frozen weights with no LLM (R407 2, R410 1). No rung passed; every run is an instrument card.
- **H7 (D054, 11-05):** every claim of skill is read from frozen weights, from power-on, no LLM, nothing carried over that holds
  an LLM's labels; LLM calls per body-hour must fall in training.
- **Legitimate (audit 11-05, 6 runs, 16,900 lives, telemetry for evaluation only):** every restart is a power-on on the castle
  grounds, every course death goes back to the castle, every course entry is through the painting. Stars are read from the screen.
  Differences from one player at a TV: 32 consoles and saves sharing one network; training runs lock-step at about 1.8x; Terra's
  steps for the star come from what the language model knows of SM64 (a prior, H2).

## Frozen reads today (no LLM, real time, power-on, new saves, 32 bodies x 100 min per arm)

- **R407/R410:** blind practice under-read the weights (final 5 pounds); with own pay reaching practice: v12 refit 24 pounds and a
  star, final 21, control 11 (v12 > control p 0.02).
- **R411 (O13-train, v12 in-run, Terra on, 105 min):** 45 pounds (13 per 30 min), 5 releases, 1 star; 23.9 Terra calls per body-h.
- **R412 (O13-curve SP, seed 9104, ~52.6 body-h per arm):** pounds on the post start (20:52) 6 / final (06:52) 13 / O13-train end 17
  (end vs start p 0.017); lives on the post top 55 / 71 / 93 (p 0.0013); within 300 u 11.3 / 12.7 / 13.1 per body-h; release and star
  1 each for final and end; castle reach flat (21.5 / 23.5 / 20.7). Stays on the top 28 / 35 / 46: landing share 0.14 / 0.29 / 0.24,
  crouch-first share 0.29 / 0.14 / 0.15 (small numbers). R407's start-over-final verdict reverses under own pay.

## Without Terra the system broke (R416, O15-off BR, 17:21-19:03, Terra off, 0 Codex)

- Once the 47-minute replay held no Terra-rated moment of current play (minute ~45), the progress sense lost its scale: median on
  the run's own rows 1 -> -13,000 (45 -> 100 min); own pay 6 -> 24,487 per minute; the stick held still 92%; end weights unusable.
- Cause: v7's imagination term trained the progress head on imagined states toward its own real-state value; nothing anchored that
  value on unrated rows, so it drifted at the optimiser's step size (end: its only pull, 1095). Deleted (a4c6af6c, test fails on the
  old code); the rated imagination term stays. Surgery now reports the progress spread; every card checks own pay per minute.
- Audit of every other learned target: all are labels, returns or bounded probabilities anchored on the same rows.

## Why the agent does not get better from its own successes (11-05 afternoon; O13-train telemetry and pads, evaluation only)

- **The decisive act is rare:** 130 stays on the post top in 65 course body-h (2 per course body-h), 28 landed a pound.
- **The first press decides the stay:** A first 83 (25 landed), Z first 31 (3 - Z on the ground crouches); most misses press Z
  too early or late. The policy head cannot tell standing from airborne on the top (P(Z) AUC 0.49, O13-train end).
- **Retries are cut by the Chomp:** after 77% of failed tries Mario is beyond 300 u within a median 0.7 s (68% after a hit).
- **R413 (O14-refit VN):** v13 (imitation shaping the trunk) left the Z read at AUC 0.494 and cost the world model 20% consistency.
- **Built 11-05:** --mem (D055, a gated recurrent memory per body, R415); --task (a star head, a training signal only);
  star progression (D056: milestones keyed by canonical star names, each body's held stars in runs/core/saves/o8/held.json, left
  out of what Terra is shown, never checked). v13 removed (R413).
- **Other games (not built, B4):** SM64-trained token compressor and HUD readers, a fixed pad, 0.1-s ticks, a deterministic world
  model, an SM64-wired runner; the learning parts are game-agnostic. Kept lives from before --mem carry an empty memory.

## Tonight (the owner 19:58-20:12: "get me another star. no cheating pure learning", "only use terra when it is actually needed")

- R417 (O15-trace2 SP): star progression in play - names not letters, held stars never checked, 11.6 Terra calls per body-h.
- R418 (O15-on UP): stopped at 46 min for Terra spend (23.7 calls per body-h); 14 pounds (windows 2, 5, 7), no star. lab.py stop
  SIGTERMs the group, so the replay ring and net.pt were lost (45-min checkpoint kept): end a live run early by touching its STOP.
- Built: per-body star targets (b80ae283) - a body holding stars votes its own milestone among stars it does not hold, picks its
  goals by it and gets Terra's spot picks; milestone ids stay unique (175824d4: O15-on's file had id 25 twice). No save copied
  between consoles: each earns its own stars. In O15-on the 5 holders' reviews already named the slide's 1-star door, Koopa's race,
  the summit and Whomp's Fortress (body 20 entered it).
- Chain O16-1..5 (20:30-~05:30, 100 min each, from O15-on's 45-min checkpoint): Terra at about half - 6 reviews per 5 min, checks
  at most 6 per minute, 1 zoom per round, spot picks every 5 min, live looks every 2. Codex meter 69% at 20:25.
- R419 (O16-1 PP): body 21 (no star before) released the Chomp and took its first star at minute 78 (6 bodies now hold it); 23
  pounds (0.47 per course body-h, not rising; O15-on 0.56); Terra 6.9 calls per body-h (O15-on 23.7), 10.8M tokens (checks 62%),
  meter 70%. The holders' milestone sat 35 min on 'enter the castle' with no spots (fixed for link 2, 7c738057), then King
  Bob-omb's 'cross the battlefield' and 'enter Bob-omb Battlefield'. Link 2 (O16-2) from 22:17 logs goals per holder.
- R420 (O16-2 PP): body 19 took its first star (3 pounds in one life); body 3's star was FALSE (screen counter misread for 5 frames
  on the castle grounds, true count 0; paid 50) - fixed for link 4: the counter returns to a lower count the screen shows steadily
  for 30 s and held names are cut to it. Pounds 12 (0.23 per course body-h; stays on top 112, landing share 0.08 vs 0.14).
- R421 (O16-3 BR, stopped at min 32 by STOP): bodies 19 and 0 had false stars (true counts 1 and 0); body 4's star was true. A star
  now counts only after 30 s of steady screen reads, paid at the change (e36a7a7c). Non-holders' time within 300 u of the post:
  4.0% / 3.8% / 1.9% of course time in links 1/2/3; their goals still 73-79% at Chomp's milestone; goals reached 31/29/22%.
- Then O17-curve (no LLM, real time, power-on, new saves, seed 9105): the chain's end vs its middle (O16-3) vs its start.

## Earlier (R400-R409)

- Last night (O11-1..6): pounds 39/27/40/50/40/18, releases 3/1/5/4/2/2, stars 0/0/1/1/1/1; meter 34 -> 67%. v12 put credit in
  the progress sense (R409). Learned state tonight: the latest runs/lab/O16-*/*/learn.
- Tools: one.py --frozen 1 --rt 1, frozen_read.py, post_read.py, top_read.py, ceiling.py, refit.py, one_surgery.py.

## The owner's direction (11-05)

- The agent must learn to play and beat any game from its own experience, efficiently, gaining capability over time until it
  surpasses humans - learning is the heart of the problem. Terra teaches during training; the trained network plays alone
  (H7, D054); every call to Terra costs money, so dependence must fall. One complete system learning together in the run, only
  DINOv3 frozen; simple beats complex; no brittle per-scene logic; no new bugs; judge by gameplay.
