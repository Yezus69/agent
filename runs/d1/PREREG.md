# D1: can System 1 learn to be commanded, from goals it sets itself, with no task reward? (pre-registered 2026-09-27, launched 22:12 CDT)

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

## Amendment 1 (22:38 CDT): D1 stopped at 23 min, D1b replaces it (launched 22:40 CDT)

Why stopped: a 12-agent review (all findings confirmed by independent skeptics) and the training log showed the
self-measured success was not arrival: hits paid mid-jump (the feet rise 40-60 px on screen: 18 of 100 audited hits
closed airborne), jump/pound verbs were met by presses before the goal or held A (the parent presses A within 25 ticks on
64-77% of goal ticks), 12 px of screen height is ~150 units of depth near the feet, some goals were born inside the reach,
the scripted Z stayed on in the frozen evaluation, and the SHUFFLED control (np.roll) mostly showed "no goal" instead of a
wrong goal. Also 911 of 1,125 goals were behind Mario and left the frame within ~1 s (median goal life 10 ticks).
D1 window hit rates: 0-10 min 6.3%, 10-20 min 5.0% (no learning signal worth keeping).

Changes (D1b): goals ahead with p 0.8 (du in +-110 px, dv in [-40, 0] px above the feet, else [-40, +15]), at least 15
px in the metric hypot(du, 2 dv); arrival = metric < 12 on 2 consecutive GROUNDED ticks (>= 10 ticks after the last A
press edge, >= 8 after the last Z edge); jump = an A press edge after the goal started; pound = a Z edge 2-12 ticks after
an A edge after the goal started; shaping only on grounded ticks; a goal that ends early pays the remaining time cost
always; the scripted Z (20% per tick 3-10 after A, pound goals only) only while learning (--learn), 0 in evaluation;
tracker DIS FAST, 41x41 median window, masks the previous and current feet boxes (the forward-model agent measured
ULTRAFAST/25x25 at 11.2 px vs MEDIUM/41x41 5.4 px median label error); SHUFFLED = the net sees a DECOY goal drawn from
the same sampler (same presence, verb and age; location only differs) while success is scored on its own goal.
Frozen smoke of the parent with the new rules (runs/d1/smoke2, 16 envs, 8 min, 953 goals): self-measured hit 0.9%, lost
76%; telemetry audit: hits end a median 82 units from the goal's ground point (start 193).

PRIMARY (changed, per the review): telemetry arrival, evaluation only = during the goal Mario passes within 100 units
(horizontal) of the goal's ground point (the start pixel's ray on the horizontal plane at Mario's height), over goals that
start >= 100 units away. Parent base rate in smoke2: 11.7% (785 goals). Frozen arms as before (REAL, SHUFFLED with
decoy, BASE), seed 13100, 48 episodes each. Pass: REAL - SHUFFLED >= +0.08 and REAL - BASE >= +0.08, both
episode-bootstrap CIs excluding 0. Secondary: self-measured hit rates; pounds (telemetry ground-pound action) on pound
goals vs other goals with no scripted Z; course entries (castle chain kept: REAL >= 80% of BASE).
Expected (my odds): primary 45%; pound verb specific (pounds on pound goals >= 3x other goals) 30%.
Kill (training log): at 30 min the 20-30 min window self-measured hit rate is not >= 2x the 0-10 min window and >= +0.02
-> stop. Time limit 90 min + 45 min eval.

Replicate (added at launch, 22:41 CDT): d1c = the same D1b configuration on GPU 2, seed 13022, 90 min; evaluated frozen the same way; reported beside D1b, not pooled into the primary.

Verdict (23:12 CDT): KILLED by the pre-registered rule at 30 min in both seeds. Self-measured hit per 10-min window d1b 0.6% / 0.4% / 0.4%, d1c 1.5% / 0.3% / 1.1%; telemetry arrival per episode round d1b 9.4% -> 7.8%, d1c 10.5% -> 8.5% (parent 11.7%). On filmed goal ticks the stick points within 45 deg of the goal on ~25% of ticks before and after training (chance for a random direction), mean cosine ~0: PPO did not make the goal input matter in 30 min; lost goals fell slightly (it learned to avoid the lost-goal penalty, not to reach). Not evaluated frozen (nothing to evaluate). Reading: RL from zero-initialised goal weights with a ~1% hit rate cannot find the goal-conditioning in useful time; the parent's play also lacks action variety (stick repeated on 87% of ticks, Z once in 26.5k course ticks: runs/fm1), which starves both RL and any supervised alternative. Next: diverse own-play data (in-course babble), then supervised hindsight goal-conditioning (GCSL at 10 Hz with flow-carried goals) and the forward model on the same data, offline first.
