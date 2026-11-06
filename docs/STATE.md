# State (core, 2026-11-06 afternoon): audit says no long run on 4c0b87d0; core-learn built; 0-Codex checks O23-*; long run = owner's go

## Where the system stands (the truth, with sources)

- **Distance to the bar:** 1 of 120 stars ('Behind Chain Chomp's Gate'). Frozen weights, no LLM: 8 real-time stars in 946 body-h
  (R407 2, R410, R412 2, R424, R426, R430; the audit recount adds R412's two). Training with Terra: 9 in 1,187 body-h. No rung passed.
- **No second star** in 161.5 holder body-h; holders never above y 1,601 (summit 4,193).
- **H7 (D054):** skill is read from frozen weights from power-on, no LLM; LLM calls per body-hour must fall in training.

## The 11-06 independent audit (six auditors, each re-checked by a skeptic: runs/lab/audit-2026-11-06/audit_and_verify.json)

- **Training never improved frozen play after the O11 night.** Four runs ended clearly worse (post-top lives 86 -> 10-56,
  R424/R426). R412's "17 vs 6" compared O13-train's end with the wrong start; against v12 (R410) it is flat.
- **The decisive act never moved:** P(pound | post top) = 0.118 in all 18 frozen arms (p 0.64), 0.129 in training.
- **Causes, measured:**
  - 70-86% of the policy's gradient copied its planner.
  - The planner's ranking of same-state alternatives has no signal (Spearman -0.01..0.03 against realised 3-s advantage).
  - The dreamer injected forced-still picks (about 50%).
  - The goal head, trained by plain imitation, proposes "still" 41-53% of the time and supplies half of all travel candidates.
  - The critic memorised its own returns (0.97 in sample, 0.68-0.83 out of sample).
  - One star set AWR's scale for 48 minutes.
  - Own pay, a place rater, is 83-96% of reward. Terra's events are 93-98% red coins.
  - 66-80% of training goals were Terra-steered, a regime frozen play never sees.
  - Far-travel P(still): start 0.256, dense end 0.347 (scripts/still_read.py).
- **Eyes vs network (my probes, same dir):** the policy's input reads on-post-top at 0.987, but airborne at 0.616 and "A pressed
  2-3 ticks ago" at 0.73. P(Z) is lower in the air (0.275) than standing (0.312).
- **Practice:** moves at a spot are indistinguishable by their outcome (F 0.69-0.74).
- **Reliable frozen metrics:** post-top lives per body-h and 300-u lives per life. Pounds vary 2.5-3.2x Poisson between repeat
  reads. Doubling the star rate needs about 2,300 frozen body-h per arm.
- **STATE corrections:** R412's start was v12, not O10-trace18; O16-2..4 resumed their replays; 8 frozen stars; v12 read
  higher than the start network.

## core-learn (branch core-learn -> core; design lab/proposals/2026-11-06-core-learning.md)

- **Credit:** lambda returns at train time (0.98, the r[t+1] convention), continuing through deaths. Advantages are GAE against
  the play-time value stored per row (vp), with a MAD-robust AWR scale.
- **Policy:**
  - The planner copy is off by default (--kl 0, 2599cfb7), but that made the drift worse (R437): far-travel P(still)
    0.218 -> 0.419 in 15 minutes against 0.236 -> 0.321 with it on. R435's causal reading was wrong; the copy slowed the
    drift. With the start network the planner itself does not lean still (target 0.248 vs pi 0.262).
  - The dreamer is deleted.
  - Goal imitation is weighted by reach advantage.
  - The event head learns Terra-checked steps only.
- **Precise acts:** an efference copy of the last 8 presses feeds the policy (zero-initialised) in play and in imagination.
- **One behaviour:** Terra teaches only through labels (ratings, checked steps, advice). Its runtime steering is deleted; training
  plays as frozen play does. Travel uses no forced still candidates.
- **Second star:** own pay, the lost rule, frontier tries and check anchors use lives of bodies holding as many stars.
- **Fixes:** the lost clock resets at every life; every stored death costs the full price; a frozen read refuses training
  memory; a capped Codex meter is re-read every 30 min; SIGTERM saves the replay (lab.py's 10-s stop wait still kills the
  save and needs the owner's decision).
- **Size and tests:** scripts/one.py 2,637 -> about 2,090 lines; 357 tests pass.

## Checks (0 Codex)

- **O23-refit (R433 VN):** offline the new learner still drifted toward standing still on O18-dense's passive play.
- **O23-trace (R434 PP):** the command runs end to end; practice tries flooded (fixed in 74fbc8a8); drift 0.252 -> 0.317.
- **O23-trace2 (R436 SP):** every check passes, tries 0-25 per minute; drift repeats with the copy on, 0.236 -> 0.321;
  the critic tracks long returns 0.862 -> 0.966; the progress sense's within-life rank fell 0.656 -> 0.531 with Terra off.
- **O23-trace3 (R437 VN):** with the copy off the policy collapsed toward still, 0.218 -> 0.419, entropy 1.49 -> 0.95;
  log-probability of executed actions on random rows -1.23 nats.
- **O23-ablate (R438):** offline on O23-trace3's play, far-travel P(still) from 0.218: current 0.469; no imagination
  consistency 0.076; no pre-verified-step imitation 0.689; zero-mean advantage weights 0.990 (negative-weighted likelihood
  pours mass into the mode). The cause was the term that trained the policy head on imagined states toward its own detached
  output on real states; it is deleted (e05dd2f3) and a test keeps imagination off the policy head.
- **O23-trace4 (R439 SP):** live without the term the drift is gone: far-travel P(still) 0.225 -> 0.132, entropy 1.33 -> 1.30.
- **The pound's timing is still not learned:** P(Z) airborne vs standing on post-top moments reads AUC 0.47-0.50 in every
  network (top_read.py). Fixing the drift was necessary; the decisive act needs its own signal.
- **O25-learn (running 14:40-16:40) -> O25-frozen (to about 18:40):** 2 h from own play, Terra off, 0 Codex, then start vs end
  frozen (no LLM, real time, new saves) plus a uniform-pick arm. The first test since the O11 night of whether training makes
  the frozen agent better. Not a long run.
- **O23-plan:** frozen planner vs uniform pick vs policy alone (start network, seed 9106); not run yet.
- **The owner, 11-06 13:44:** no long run until the system's odds of several different stars pass 50%. Today they are
  below 5% (no run has improved frozen play since the O11 night, the policy drifts toward still in every trace).
- **Known limit:** the advantage weights barely move the policy (scale floor 0.5 against a typical advantage of 0.02, weights
  about 1 +- 0.04). A lower floor would copy the executed mix, which stands still 88% of practice rows, unless the weights
  are re-centred to mean zero.

## The long run (needs the owner's go; Codex meter about 76%, about 12 h of dense Terra before Tue 11-10 07:20)

core-learn from the start network with its replay, Terra at O18-dense's rate, o8 saves (9 bodies hold the star), 8-10 h. Frozen
reads from power-on on new saves (post-top per body-h, P(pound | top)) and from the o8 saves (holders toward a new star), plus a
retention read (grounds lives reaching the castle).

## Earlier and learned state

- The start network: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt.
- Bridge arms for frozen reads: O11-6 net.pt and O13-refit v12.
- Tools: frozen_read.py, post_read.py, top_read.py, still_read.py, one_surgery.py (value_corr now against lambda returns).
- Not solved here: search that ranks same-state alternatives (action-contrastive training on same-state variants, options
  scored by paid outcomes); Terra calls falling by construction; the Frontier's dead pin and advice code.

## The owner's direction (11-05, 11-06)

The agent must learn to play and beat any game from its own experience, getting better over time; learning is the heart. Terra
teaches during training; the trained network plays alone (H7); dependence must fall. One complete system learning together; only
DINOv3 frozen; simple beats complex; no brittle per-scene logic; after one star, the same system gets another.
