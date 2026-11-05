# State (core, 2026-11-05 16:05): the agent gets better from its own play - frozen, no LLM, pounds 6 -> 13 -> 17 from last night's start to today's end (R412, p 0.017); the policy still cannot tell standing on the post top from flying above it (v13 refit reading 16:45); the goal build (one network for every star) is built and tested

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
  The end network's progress sense rises 1.41 across this run's steps (in sample) but the start's only 0.27 (out of sample).
  Terra calls did not fall: 23.9 per body-h vs 24.0 (O11-6) - the check-rate cap (20 per live minute) binds, so screening 3,533
  tries only shortened the queue. Screening missed 1 step in 571 audited tries; the live rise separates steps from nothing at AUC 0.80.
- **R412 (O13-curve SP, seed 9104, ~52.6 body-h per arm):** pounds on the post start (20:52) 6 / final (06:52) 13 / O13-train end 17
  (end vs start p 0.017); lives on the post top 55 / 71 / 93 (p 0.0013); within 300 u 11.3 / 12.7 / 13.1 per body-h; release and star
  1 each for final and end; castle reach flat (21.5 / 23.5 / 20.7). Stays on the top 28 / 35 / 46: landing share 0.14 / 0.29 / 0.24,
  crouch-first share 0.29 / 0.14 / 0.15 (small numbers). R407's start-over-final verdict reverses under own pay.

## Why the agent does not get better from its own successes (11-05 afternoon; O13-train telemetry and pads, evaluation only)

- **The decisive act is rare:** 130 stays on the post top in 65 course body-h (2 per course body-h), 28 landed a pound.
- **The first press decides the stay:** A first 83 (25 landed), Z first 31 (3 - Z on the ground crouches), stick or none 16 (0).
  After A, most misses press Z too early or too late (35 of 58; landed: Z 0.3 s after A, misses 0.6 s). Speed is 0 in both.
- **The policy head makes these presses** (58 of 74 first presses in the replay window) and cannot tell standing from airborne on
  the top: P(Z) standing 0.25, airborne 0.27, AUC 0.49 (O13-train end). Learning raised Z in both: P(Z) standing 0.18 (start of
  last night), 0.19 (final), 0.17 (v12 refit), 0.25 (O13-train end). Credit from each pound spreads to the look-alike state where Z fails.
- **What it imitates is right:** before verified steps Z is in 41% of airborne rows and 9% of standing rows. But every policy loss
  reads a detached trunk, and the trunk barely holds the difference (held-out centroid AUC 0.63, best unit 0.80; frame encoder 0.74).
  No trunk loss needs it: the world model, value and advice heads are the same for both states.
- **Retries are cut by the Chomp:** after a failed try 77% of the time Mario is beyond 300 u before trying again, median 0.7 s,
  68% of those after a hit or knockback; 20% retry within 1.7 s.
- **v13 (ebefa41f):** --sil-trunk 0.5 lets self-imitation of own verified steps shape the trunk; --inv-trunk 0.25 makes the
  inverse-dynamics loss read the trunk state (which never sees the pads it must name). Both off = the system unchanged (tests, suite
  242 pass). scripts/top_read.py reads post-top stays and the policy's Z wish.
- **Goal build (e3378eec, --task):** each body's star (the thinker's milestone's star in training) enters the network through an
  embedding that starts at zero, and a head learns to name the star from the agent's own state - one network can hold every star,
  and frozen play uses its own estimate (H7). Only a teacher's star is written to the replay. Suite 247 pass; the play loop is not
  yet traced. Not built: memory beyond the 25.6-s context, practice statistics that transfer across places, a runner that is not
  wired to SM64 (B4).
- **Next:** O14-refit (v13 vs control, 40 min each on O13-train's state, read on O11-6's replay: P(Z) AUC airborne vs standing must
  rise by 0.10, no damage to the world model), then O14-frozen (gameplay, no LLM). Then Terra calls by need, not by the clock.

## Earlier today (R408-R409)

- Credit for last night's ~214 pounds landed in Terra-dependent places and memorised moments: the progress sense read +0.08 after a
  real pound; imagination could not see it; the post's state is weakly in the trunk (AUC 0.74 vs 0.78 raw tokens, R408).
- v12 (e28479f1): verified steps rank the progress sense, half the imagined roll-outs start before events, frozen play writes its own
  pay, LLM calls per body-hour logged. R409: rise across steps 1.80 vs 0.95 control (in sample).

## Last night's chain (O11-1..O11-6, instrument cards, Terra in the loop)

- Pounds 39/27/40/50/40/18, releases 3/1/5/4/2/2, stars 0/0/1/1/1/1 (R400-R405); Codex weekly meter 34 -> 64% (67% after R411).
- Credit: the value discounts 0.997 a tick (a reward halves every 23 s); a star touched 147 s after the release was worth 0.6 of its
  50 at the release, nothing at the pounds; steps were paid only by Terra's checks (3 each).
- Tools: one.py --frozen 1 --rt 1, frozen_read.py, post_read.py, top_read.py, ceiling.py, refit.py, one_surgery.py (steps read).
  Learned state: runs/lab/O13-train/20261105-122530/learn (latest), runs/lab/O11-6/20261105-060124/learn.

## The owner's direction (11-05)

- The agent must learn to play and beat any game from its own experience, efficiently, gaining capability over time until it
  surpasses humans - learning is the heart of the problem. Terra teaches during training; the trained network plays alone
  (H7, D054); every call to Terra costs money, so dependence must fall. Learn what to do now and what to do next - not copy.
- One complete system learning together in the run, only DINOv3 frozen; no staged builds; code not documents; judge by
  gameplay; no brittle per-scene logic; no new bugs or unnecessary code.
