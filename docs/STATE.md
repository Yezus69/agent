# State (core, 2026-11-06 04:25): frozen with no LLM, the night's Terra-sparse chain made a much WORSE player (R424: pounds on the post end 2 / mid 5 / start 16, castle reach 8.7 / 9.2 / 22.2 per body-h); the chain's start took a star with no LLM; link 5 cancelled; O18-dense (04:22) reruns link 1 at O15-on's Terra rates, then O18-curve (~06:15-08:00) reads it frozen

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

- **R407/R410:** with own pay reaching practice, v12 refit 24 pounds and a star, final 21, control 11 (p 0.02).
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

- R417 (O15-trace2 SP) star progression in play. R418 (O15-on UP): stopped at 46 min for spend (23.7 Terra calls per body-h), 14
  pounds; lab.py stop lost its replay ring and net.pt - end a live run early by touching its STOP.
- Built: per-body star targets (b80ae283; a body holding stars votes, picks goals and gets spot picks for one it does not hold);
  unique milestone ids (175824d4). No save copied between consoles: each earns its own stars.
- Chain O16-1..4 (20:30-02:25, 100 min each, from O15-on's 45-min checkpoint with an empty replay; Terra at about a third: 6
  reviews per 5 min, checks <= 6 per min, 1 zoom, spot picks every 5 min, live looks every 2; 6.7-7.4 calls per body-h, ~10.5M
  tokens and ~1 meter point per link). First Chomp stars for bodies 21 (R419), 19 (R420) and 4 (R421); 8 bodies hold it (telemetry).
  Pounds per course body-h fell 0.47 / 0.23 / 0.16 / 0.10 (R419-R422); course entries per course body-h 36 / 30 / 18 / 20.
- Three false stars (screen counter misreads, R420/R421) fixed: a star counts after 30 s of steady reads, paid at the change
  (e36a7a7c); held names follow the steady count (4682e4a7); each body votes its milestone from same-stage reviews (bac05236).
- Holders rate the post area ~30 vs non-holders ~45 but give only 0-10% of near-post rated frames - not the slide's main cause.
- R423 (O17-curve BR): every frozen arm crashed at start - play()'s local 'live' shadowed the helper that turns the memory on (the
  frozen path of a memory-trained network had never run; fixed 8d00ef82).
- R424 (O17-curve2 VN, frozen, no LLM, seed 9105, ~52 body-h per arm): end O16-4 / mid O16-2 / start O15-on-45min: pounds 2 / 5 / 16
  (start > end p 0.0006), post top 10 / 19 / 86 lives, castle reach 8.7 / 9.2 / 22.2 per body-h, deaths 365 / 403 / 899, coins
  296 / 297 / 1201, still 0.49 / 0.59 / 0.41 - the end is passive. The start took a star: body 3, three pounds in 5.6 s, the star at
  484 s (telemetry 0 -> 1; runs/lab/O17-curve2/20261106-023610/start_star_b3.png). Link 5 cancelled (pre-registered).
- O18-dense (04:22): link 1 rerun from the same start (empty replay, as O16-1) at O15-on's Terra rates, the one variable; about 2
  meter points (73% at 04:20; weekly reset Tue 11-10 07:20). Then O18-curve: dense end vs start vs O16-1's end, frozen, seed 9106.
  Minutes 5-19: the whole fleet stood on the castle grounds jumping and pounding in place (still 0.83, course share 0.03; O16-1
  0.4 and 0.5), restarted as lost 20-34 per minute; recovered by minute 23 (still 0.5, course 0.3). Cause not found: Terra's picks
  were near the post, check reverts are pay-neutral, learner losses match O16-1's.

## Earlier (R400-R409)

- O11-1..6 (11-04 night): pounds 39/27/40/50/40/18, releases 3/1/5/4/2/2, stars 0/0/1/1/1/1; v12 credit in the progress sense (R409).
  Learned state: the latest runs/lab/O16-*/*/learn. Tools: frozen_read.py, post_read.py, top_read.py, refit.py, one_surgery.py.

## The owner's direction (11-05)

- The agent must learn to play and beat any game from its own experience, efficiently, gaining capability over time until it
  surpasses humans - learning is the heart of the problem. Terra teaches during training; the trained network plays alone
  (H7, D054); every call to Terra costs money, so dependence must fall. One complete system learning together in the run, only
  DINOv3 frozen; simple beats complex; no brittle per-scene logic; no new bugs; judge by gameplay.
