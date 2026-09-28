# H1: does hindsight goal-conditioning on diverse own play make System 1 commandable? (pre-registered 2026-09-27 23:20 CDT, before the data exists)

Why: D1b/D1c (goal-conditioned PPO on self-set drills) were killed at 30 min: the goal input was ignored (stick toward the
goal at chance, ~25% within 45 deg, before and after). RL from zero-initialised goal weights with a ~1% hit rate is too slow,
and the parent's play lacks action variety (runs/fm1: stick repeated on 87% of ticks, Z once in 26.5k course ticks). The
forward model on the same films was identifiable (0.63x shuffled error) but data-limited.

Data: runs/b1/c1, c2 (GPU 1 and 2, seeds 14001/14002, 24 envs each, 40 min): r5a drives from power-on; inside the course
(HUD latch) the pad is babbled on ~70% of 2-s segments (stick every ~5 ticks over all 25 cells, A/B/Z/C taps and holds);
all envs filmed every tick. Plus the r5a evaluation films and the D1b/D1c films (policy-driven).
Labels (couch/agent/hindsight.py, pixels only): DINOv3 PCA tokens, the feet (mario_v2), backward DIS flow as 8x8-px block
medians. A segment ends at a grounded tick t1 (feet seen, >= 10 ticks after the last A press edge, >= 8 after the last Z
edge) and starts k = 5-40 ticks earlier; the goal is the feet at t1 carried back to every earlier tick by the flow with
both avatar boxes masked (dropped if it leaves the view or crosses a black frame; dropped if it starts < 15 px from the
feet); the verb is relabelled from what happened (pound: Z edge 2-12 ticks after an A edge; jump: an A edge; else go).
Training (scripts/hindsight.py fit): the one network (r5a grown with the goal map and vector), 16 warm-up ticks without a
goal (KL 1.0 to r5a there, so the castle-to-course skill is kept), then the goal ticks: maximum likelihood of the played
pad. Held out: c2 envs 20-23.

Label check (telemetry, evaluation only): the carried-back goal vs the projection of Mario's world position at t1 into
each earlier frame; expected median <= 8 px.
Offline test (held-out segments): action NLL with the real goal vs a decoy goal (another segment's track); "toward" = the
argmax stick within 45 deg of the goal direction on screen. Expected: real NLL < decoy NLL by >= 0.05 nats per tick;
toward(real) >= toward(decoy) + 0.15.
Online test (frozen, runs/d1/eval.sh protocol, seed 13100, 48 x 4,500 ticks, drills on, no learning): H1 REAL vs H1 with
decoy goals (SHUFFLED) vs BASE (r5a). Primary: telemetry arrival (Mario within 100 units of the goal's ground point during
the goal, goals starting >= 100 units away; BASE was 11.7% in smoke2). Pass: REAL - BASE >= +0.08 and REAL - SHUFFLED >=
+0.08, episode-bootstrap CIs excluding 0. Secondary: self-measured hits per verb; pounds on pound goals vs other goals;
course entries (REAL >= 80% of BASE).
My odds: offline pass 60%; online primary 40%.
Kill: label check median > 15 px -> fix labels before training; offline toward gap < 0.05 after training -> do not run
the online test; report.

## Result (2026-09-28 01:03 CDT): offline test FAILED; not run online
Data: 201 babble episode files (runs/b1/c1, c2; 11 GB of stride-1 films) extracted to runs/b1/cache (plus 17 D1b files).
Label check (runs/b1/labelcheck.py, telemetry only): carried-back goal vs the projection of Mario at t1 into the earlier
frame, median 7.6 px (p75 20, p90 42); the feet at t1 2.7 px. PASS.
Training (runs/b1/h1/fit.log, 3,000 steps, 383k train landings, 34k held out): held-out action NLL with the real goal
1.372 vs a decoy goal 1.436 (gap 0.064, bar 0.05: met); argmax stick within 45 deg of the goal 0.444 vs 0.436 with a decoy
(bar +0.15: FAILED); on ticks where the stick changes (runs/b1/changeeval.py at step 500) NLL 7.87 vs 7.89. Train NLL
0.67 vs held-out 1.37 (overfitting after ~1,000 steps). Reading: with random babble the landing point constrains any single
action only weakly and 'repeat the previous action' explains most of the likelihood; imitation of hindsight-relabelled
actions learns the data's habits, as the design panel predicted. Pivot: the forward model + planner (PREREG_mpc.md).
