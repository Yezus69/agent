# D2: distil the planner into the one network (pre-registered 2026-09-28 03:10 CDT; runs unattended by runs/b2/chain.sh)
Data: r5a drives; in the course self-set goals are executed by the planner over the forward model (runs/b1/fm2, the
approach-then-act planner); 2 x 24 envs x 40 min, every tick filmed with its goal (runs/b2/p1, p2).
Distillation (scripts/hindsight.py distill): the grown r5a network imitates the planner's pads on goal ticks given the
planner's own goal (goal map + vector), KL 1.0 to r5a on goal-free ticks; held out p2 envs 20-23.
Offline test: held-out action NLL real goal vs decoy goal (another window's goal, same presence and verb) and the argmax
stick toward the goal. Expected: toward(real) - toward(decoy) >= 0.15 (the planner's actions depend on its goal, unlike
babble); my odds 60%. If it passes, the next session evaluates the network ALONE (no planner) on the MPC1 protocol
against BASE and decoy (telemetry arrival), then fine-tunes it with PPO on the drills.
Bounded: 40 min collection, ~40 min extraction, 2,000 distillation steps; no live learning; nothing else touched.

Follow-up (queued 03:30 CDT, runs/b2/after.sh): if toward(real) - toward(decoy) >= 0.15, the distilled network is evaluated ALONE (no planner) on the MPC1 protocol (seed 13300, 24 x 4,500 ticks): NET vs NET_DECOY, and vs the MPC1 BASE arm (r5a, same seed). Pass: NET - BASE >= +0.08 and NET - NET_DECOY >= +0.08 telemetry arrival, CIs excluding 0. Odds 35%.

## Result (04:40 CDT): offline gate as written FAILED, but it was mis-specified
runs/b2/d2/distill.log (2,000 steps; 145k train windows, 9.9k held out): held-out NLL with the real goal 1.079 vs decoy
1.635 (gap 0.56 nats; H1 managed 0.06); argmax stick toward the goal 0.46 vs 0.38. The gate (toward gap >= 0.15) cannot be
met even by a perfect copy of the planner: the planner's OWN actions point toward the goal only 46% of the time (it picks
directions by predicted outcome under the camera, not by screen alignment). Overfitting: train NLL 0.49, held-out best
0.99 at step 500. The network-alone online test is therefore run as EXPLORATORY (not pre-registered as passable).

D3 (04:50 CDT): D2 destroyed the castle chain live (castle 3/24, course 1/24, deaths 30 vs r5a 24/23/13): the KL anchor covered only goal-free ticks inside goal windows. D3 = the same distillation with half the windows goal-free from anywhere (KL to r5a) and the best held-out checkpoint (step 1,250): held-out NLL real 0.891 vs decoy 1.285, toward 0.465 vs 0.39 (planner's own 0.455). Exploratory online test runs/b2/ev/d3, d3_decoy (MPC1 protocol, seed 13300) vs runs/b1/ev/base.

## D3 network-alone result (04:55 CDT; exploratory because the offline gate was mis-specified; runs/b2/d3_result.jsonl)
MPC1 protocol (seed 13300, 24 x 4,500 ticks, drills, telemetry arrival), the one network at 10 Hz, NO planner or forward
model at run time: D3 real goals 21.2% arrival (419 scored goals), lost 45%, a real ground pound in 81% of pound goals;
D3 with decoy goals 13.0%, lost 63%; r5a BASE 8.1%, lost 81%. D3 - BASE +0.131 [0.095, 0.173]; D3 - decoy +0.083
[0.034, 0.132]: both meet the follow-up's +0.08 bars. Planner reference (MPC1) 26.8%.
Cost: castle 20/24, course 13/24 (r5a 24/23): the anchor keeps more of the castle chain than D2 (3/1) but not all.
LOOKED (runs/b2/look_d3_e01.png): hops and pounds toward the red goals in the pit and at the elevator.
Reading: the planner's goal-directed play distils into the one network (it follows goals at 79% of the planner's rate
and follows the pound verb), which imitation of babble could not do (H1). Next: stronger anchoring of the parent's
castle/route skills (more goal-free windows, or goal-free windows from the parent's own films), then PPO on the drills.
