# State (core, 2026-11-05 18:00): the agent gets better from its own play (R412); v13 failed and is removed (R413); the complete system - memory, a learned star head, per-body star progression, cheaper Terra checks - is built and traced (R414, R415; star progression's trace next); O15-off (no LLM) runs, then O15-on and the frozen read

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
  the top: P(Z) standing 0.25, airborne 0.27, AUC 0.49 (O13-train end). Its per-tick Z rose with training on its own replay
  (0.17-0.19 to 0.25), but in frozen play the whole agent crouched first less after the night (29% to 15% of stays, small numbers).
- **What it imitates is right:** before verified steps Z is in 41% of airborne rows and 9% of standing rows; every policy loss reads
  a detached trunk that barely holds the difference (held-out centroid AUC 0.63 on the top, 0.73 on random moments of all play).
- **Retries are cut by the Chomp:** after a failed try 77% of the time Mario is beyond 300 u before trying again, median 0.7 s,
  68% of those after a hit or knockback; 20% retry within 1.7 s.
- **R413 (O14-refit VN):** letting self-imitation and inverse dynamics shape the trunk (v13) left the Z read at AUC 0.494 vs 0.493
  on never-imitated moments and cost the world model 20% consistency - the trunk memorised the vault's ~120 step windows. Queued:
  an efference copy of the agent's own presses as a policy input (the same cue in every instance; 12 call sites, its own test).
- **Built today (suite 258 pass):** --mem (D055) - each body's gated recurrent memory beyond the 25.6-s window, stored in the
  replay and unrolled by one fused GRU call per learner window (learner 294 updates/min, R415), read out through a layer that
  starts at zero; --task - a head that learns from the agent's own state and memory which star the body works toward, taught by
  the thinker's milestone star (a training signal only); star progression (D056, no flag) - milestones keyed by canonical star
  names (Terra names one star differently in different plans, and O13-train's file mixed two plans' letters), each body's held
  stars (runs/core/saves/o8/held.json: bodies 9, 12, 14, 20, 28 hold the Chomp star) left out of what Terra is shown and named in
  its plan requests, and tries toward a held star never sent to Terra. v13 removed (R413).
- **Other games (not built, the B4 port):** the 64-d token compressor and the HUD readers were trained on SM64 frames; the pad is
  a 25-way stick + 7 buttons and practice moves use A/B/Z; time constants are in 0.1-s ticks; the world model is deterministic (it
  averages random futures); the runner is wired to the SM64 fleet and brief. The learning parts (own progress sense, inverse
  dynamics, memory, star head) are game-agnostic.
- **Tonight:** O15-off (Terra off, 17:21, reads ~19:10), O15-trace2 (star progression in play, 12 min), O15-on (Terra on, cheaper
  checks, 100 min), O15-curve (frozen, no LLM, both ends vs O13-train's end). Terra checks: audits 5%, only tries whose own progress
  rose 0.8 or whose event sense fired, never toward a held star (trace: 12-18 calls per body-h vs 23.9).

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
