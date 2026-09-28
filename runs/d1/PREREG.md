# D1: can System 1 learn to be commanded, from goals it sets itself, with no task reward? (pre-registered 2026-09-27 ~23:20 CDT)

Why: seven blind designs (Claude, Astra, Sol, 4 Opus) agree the first bottleneck is that S1 cannot be told what to do
(the policy's goal input was always zero; every precise success was hand geometry). Tonight's measurements: Luna cannot
navigate from single frames (39% within 45 deg of the own-route direction vs 46% straight ahead); DIS optical flow tracks a
ground point (3.6/10/19 px at 0.5 s/mid/arrival) where DINOv3 matching fails (20/42/57 px).

Built (commit with this file): couch/agent/drill.py (self-set goal = a screen point 15-110 px from the detected feet,
tracked by DIS flow with the avatar masked, verb go/jump/pound with p .5/.3/.2; success = own feet within 12 px for 2 ticks,
jump: A pressed in the last 25 ticks, pound: an A-then-Z (Z within 15 ticks of A) in the last 25 ticks; reward = +10 hit,
0.1 x clipped screen-distance decrease per tick, -0.02 per tick, a lost goal pays the remaining time cost; Z explored
after A on 20% of ticks 3-10 after the A during pound goals; 20% pauses of 2-5 s without a goal; goals only inside the
course (HUD reader latch)); policy.py grow (goal heat map channel into the eye, 16-d goal vector: zero-initialised, so the
parent's behaviour is unchanged at start); PPO on goal ticks only (KL 0.02 there, 1.0 elsewhere to keep the castle
chain), gamma 0.98; scripts/drills.py (scorer; --audit = evaluation-only telemetry check of arrivals and real pounds).

Smoke (runs/d1/smoke, 8 envs, 7 min, untrained): 240 goals, 2.9% hit, 78% lost; telemetry: 136 of 175 lost goals really
left the view (camera swings as the parent runs its route), tracker end error median 33-39 px (flat-ground approximation
included).

Run: REAL, GPU 1, 24 envs, seed 13011, 90 min, from runs/s1/r5a/policy.pt, films of 8 envs at stride 1 with the goal per
tick (data for the forward-model test runs/fm1). No control training arm (GPU 2 runs the offline forward-model test); the
control is in the frozen evaluation.

Frozen evaluation (seed 13100, 48 x 4,500-tick episodes, 24 envs, drills on, no learning), arms:
- REAL: trained net, its own goals.
- SHUFFLED: trained net, the goal inputs of the neighbouring env (success scored on its own goal).
- BASE: r5a grown (zero goal weights), its own goals.
Primary: hit rate over all goals, REAL - SHUFFLED >= +0.10 with the episode-bootstrap CI excluding 0, and REAL >= 2x BASE.
Secondary: per verb and distance bin; telemetry audit (Mario's final distance to the goal's ground point, hits vs
timeouts); share of pound hits that are real ground pounds (telemetry action); course entries (castle chain kept:
REAL >= 80% of BASE); deaths.
Expected (my odds): primary 55%; real pounds in >= 30% of pound hits 35%.
Kill (training log, 10-min windows of drill.jsonl): at 30 min the hit rate is not >= the first window + 0.05 -> stop;
course-visit goals per window below half of the first window -> stop (castle forgetting). Time limit 90 min + 45 min eval.
