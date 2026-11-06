# State (core, 2026-11-05 20:45): the agent gets better from its own play (R412); without Terra its progress sense drifted (R416, fixed); tonight a chain of five 100-min Terra-sparse runs (O16-1..5, from 20:30) toward a new star - each body holding a star works toward one it does not hold - then a frozen read with no LLM (~06:10)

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

- **R407:** final 5 pounds, mid 16, start 17; practice was blind (frozen play wrote no pay), so this under-read the weights.
- **R410:** with own pay reaching practice: v12 refit 24 pounds and a star, final 21, control continuation 11 (v12 > control p 0.02;
  v12 vs final p 0.41). The same final weights: 21 pounds vs 5 in R407 (p 0.001).
- **R411 (O13-train, v12 in-run, Terra on, 105 min):** 45 pounds (13 per 30 min, no trend across windows), 5 releases, 1 star.
  Terra calls did not fall: 23.9 per body-h vs 24.0 (O11-6) - the check-rate cap binds, so screening only shortened the queue.
- **R412 (O13-curve SP, seed 9104, ~52.6 body-h per arm):** pounds on the post start (20:52) 6 / final (06:52) 13 / O13-train end 17
  (end vs start p 0.017); lives on the post top 55 / 71 / 93 (p 0.0013); within 300 u 11.3 / 12.7 / 13.1 per body-h; release and star
  1 each for final and end; castle reach flat (21.5 / 23.5 / 20.7). Stays on the top 28 / 35 / 46: landing share 0.14 / 0.29 / 0.24,
  crouch-first share 0.29 / 0.14 / 0.15 (small numbers). R407's start-over-final verdict reverses under own pay.

## Without Terra the system broke (R416, O15-off BR, 17:21-19:03, Terra off, 0 Codex)

- Once the 47-minute replay held no Terra-rated moment of current play (minute ~45), the progress sense lost its scale: median on
  the run's own rows 1 -> 12 -> -350 -> -13,000 (45, 60, 100 min); own pay 6 -> 24,487 per minute; planner gain 0.18 -> 535; the
  stick held still 92% of ticks in minutes 41-47; 1444 lost restarts. 19 pounds on the post (5.7 per 30 min); end weights unusable.
- Cause: v7's imagination term trained the progress head on imagined states toward its own real-state value; nothing anchored that
  value on unrated rows, so it drifted at the optimiser's step size (end: its only pull, 1095). Deleted (a4c6af6c, test fails on the
  old code); the rated imagination term stays. Surgery now reports the progress spread; every card checks own pay per minute.
- Audit of every other learned target: all are labels, returns or bounded probabilities anchored on the same rows; this was the
  only head trained toward itself. Diagnostic only: on its own play the off arm's policy P(Z) airborne vs standing rose 0.48 -> 0.67.

## Why the agent does not get better from its own successes (11-05 afternoon; O13-train telemetry and pads, evaluation only)

- **The decisive act is rare:** 130 stays on the post top in 65 course body-h (2 per course body-h), 28 landed a pound.
- **The first press decides the stay:** A first 83 (25 landed), Z first 31 (3 - Z on the ground crouches), stick or none 16 (0).
  After A, most misses press Z too early or too late (35 of 58; landed: Z 0.3 s after A, misses 0.6 s). Speed is 0 in both.
- **The policy head makes these presses** and cannot tell standing from airborne on the top: P(Z) standing 0.25, airborne 0.27,
  AUC 0.49 (O13-train end). What it imitates is right (Z in 41% of airborne rows before verified steps, 9% of standing).
- **Retries are cut by the Chomp:** after a failed try 77% of the time Mario is beyond 300 u before trying again, median 0.7 s,
  68% of those after a hit or knockback; 20% retry within 1.7 s.
- **R413 (O14-refit VN):** letting self-imitation and inverse dynamics shape the trunk (v13) left the Z read at AUC 0.494 vs 0.493
  and cost the world model 20% consistency (memorised the vault). Queued: an efference copy of own presses as a policy input.
- **Built today (suite 261 pass):** --mem (D055, a gated recurrent memory per body beyond the 25.6-s window, stored in the replay,
  one fused GRU call per learner window, R415); --task (a star head taught by the thinker's milestone star, a training signal only);
  star progression (D056: milestones keyed by canonical star names, each body's held stars in runs/core/saves/o8/held.json - bodies
  9, 12, 14, 20, 28 hold the Chomp star - left out of what Terra is shown, never checked). v13 removed (R413).
- **Other games (not built, the B4 port):** the token compressor and HUD readers are SM64-trained; the pad is a 25-way stick + 7
  buttons; time constants are in 0.1-s ticks; the world model is deterministic; the runner is wired to the SM64 fleet. The learning
  parts (progress sense, inverse dynamics, memory, star head) are game-agnostic. Kept lives from before --mem carry an empty memory.

## Tonight (the owner 19:58-20:12: "get me another star. no cheating pure learning", "only use terra when it is actually needed")

- R417 (O15-trace2 SP): star progression in play - names not letters, held stars never checked, 11.6 Terra calls per body-h.
- R418 (O15-on UP): stopped at 46 min for Terra spend (23.7 calls per body-h); 14 pounds (windows 2, 5, 7), no star. lab.py stop
  SIGTERMs the group, so the replay ring and net.pt were lost (45-min checkpoint kept): end a live run early by touching its STOP.
- Built: per-body star targets (b80ae283) - a body holding stars votes its own milestone among stars it does not hold, picks its
  goals by it and gets Terra's spot picks; milestone ids stay unique (175824d4: O15-on's file had id 25 twice). No save copied
  between consoles: each earns its own stars. In O15-on the 5 holders' reviews already named the slide's 1-star door, Koopa's race,
  the summit and Whomp's Fortress (body 20 entered it).
- Chain O16-1..5 (20:30-~06:00, 100 min each, from O15-on's 45-min checkpoint): Terra at about half - 6 reviews per 5 min, checks
  at most 6 per minute, 1 zoom per round, spot picks every 5 min, live looks every 2. Codex meter 69% at 20:25. Then a frozen read
  with no LLM, from power-on: the chain's end network vs O13-train's end (pounds, releases, stars).

## Earlier (R400-R409)

- Last night (O11-1..6): pounds 39/27/40/50/40/18, releases 3/1/5/4/2/2, stars 0/0/1/1/1/1; Codex weekly meter 34 -> 67%. v12
  (e28479f1) put credit in the progress sense (R409). Learned state: runs/lab/O13-train/20261105-122530/learn (latest).
- Tools: one.py --frozen 1 --rt 1, frozen_read.py, post_read.py, top_read.py, ceiling.py, refit.py, one_surgery.py.

## The owner's direction (11-05)

- The agent must learn to play and beat any game from its own experience, efficiently, gaining capability over time until it
  surpasses humans - learning is the heart of the problem. Terra teaches during training; the trained network plays alone
  (H7, D054); every call to Terra costs money, so dependence must fall. One complete system learning together in the run, only
  DINOv3 frozen; simple beats complex; no brittle per-scene logic; no new bugs; judge by gameplay.
