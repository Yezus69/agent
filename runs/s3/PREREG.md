# S3: multiple distinct Power Stars in Bob-omb Battlefield (session 2026-09-28, Opus)

Owner's goal: several distinct stars in BoB, frozen, new seeds, with a control; no per-star recipes. Stars persist in the game's own save
(couch/adapter/fleet.py, commit 40a2d7f) and are scored as an increase within an episode (scripts/play.py Milestones: stars_gained, star_events with position).

## What the E4 films showed (2026-09-28 morning, telemetry only to score)
- All 20 System 2 goals of E4 v2 were issued 2,500-7,500 units from the post, in the pit: Luna named the pole of the checkered elevator
  ("the huge black Chain Chomp is visibly attached to the tall wooden post": the pole's black hub). The planner then pounded Mario off the elevator.
- Near the real post Luna gave 20 correct points in ON2, none became a goal: latency under 24-env load p50 12 s, p90 19 s (not 2-3.5 s); by the
  time the answer arrived r5a had carried Mario past the post and the flow carry dropped the point. E4 never tested System 1 on the real post.
- Over E4's filmed asks: 24 of 211 Luna points on the real post (near the post 21 of 25; pit 133 false; outside the course 33 false).
- System 1's own post detector post_v3c (Spot head trained last session on Luna's verified labels of own frames): 77% recall on frames with the post
  visible and near, 4 false fires in 9,565 r5a frames, 2.9 px base error. The post is visible and near in only 0.6% of r5a's frames.

## dev1 (development run, not an evaluation; launched with runs/s3/dev.sh)
Frozen r5a drives; goals come only from Sight (runs/s3/sight_chomp.json: post_v3c -> pound onto its top, star_v1 -> jump into it), executed by
the planner over runs/b1/fm2/forward.pt; no live System 2. Seed 16001, 24 envs, 6,000-tick episodes, 30 min, films of envs 0-7 every 2nd tick.
Question: when System 1 sees the post, does the planner approach it and land pounds on it?
Expected: sight goals on the post in >= 8 episodes; pound landings within 300 units of the post in >= 3 episodes (E4: 0); a pound on the post in
>= 1 episode (my odds 40%); a release 10%; a star 3%. Kill: no sight goal in the first 15 min of course play -> stop and debug.
Score: runs/s2/score_post.py + drill.jsonl (src=sight); LOOK at the films of every sight goal episode.

## dev1 result (24 episodes; telemetry): course 20, plateau 19, within 300 of the post 7 (E4 OFF 13/53), Mario on top of the post in 1
episode (E4 0), pound landings within 300 units 1 (E4 0), pounds on the post 0, releases 0, stars 0. 45 sight goals in 25 episodes: 36 lost,
9 timeout, median closest 111 px. Films (e02, e05): the goal starts on the post, then the lunging Chomp fills the view and the optical-flow
carry drags the goal onto the Chomp's body; the planner fires pound programs at a post 100-150 px away because its score is the closest
screen distance at ANY tick, and a jump's apex lifts the feet onto a far target's pixel. Fixes (general): sight goals trust the detector
(flow bridges <= 8 ticks, b5df4b2); act programs scored where Mario lands and rests (FM3 planner, k >= 40).
System 2's star choice (runs/s3/luna_r2.json): only the gate star is reachable by visible targets from where the agent goes; red coins need
the mountain and the cannon island; 100 coins has ~60-80 reachable coins; mountain climbing is the capability that unlocks most others.

## dev2 (development run, System 2 on): dev1 + bridge fix + the Director with System 2's own task text (runs/s3/task_chomp_luna.txt)
and target memory (300 ticks, match 0.55); planner fm2 (FM3 not ready). Seed 16002, 24 envs, 25 min.
Question: does the live Director add correct goals (s2/mem) near the post without derailing the pit, and what is its latency?
Expected: s2+mem goals mostly near the post (telemetry at goal start: >= 60% within 1,500 units on the plateau); latency p50 <= 12 s.
Kill: > 30% of s2 goals issued in the pit (y < 500) in the first 15 min -> stop.

## Owner's steer 09:44 CDT: "agent will need to learn mountain climbing capability; I am after all stars, take that into account"
The climb is a capability the loop must learn, not a route I write: System 2 names the next visible stretch of uphill path (task text written by
Luna: runs/s3/task_climb.txt, runs/s3/luna_climb.json), System 1's planner goes there (target memory re-finds it across Luna's latency),
successful climbs are distilled into the one network (D4 gate keeps the castle chain), then the network climbs with System 2 off.

## dev3 (development run, climb): r5a + Director(task_climb.txt) + memory 300 + planner fm2, no sight, no self goals. Seed 16003, 24 envs, 25 min,
GPU 1 beside dev2. Baseline r5a (E4 OFF, 45 course episodes): max course height median 1,104, p90 1,278, > 1,500 in 2 (4%), best 2,217.
Expected: > 1,500 in >= 4 of ~24 course episodes (odds 35%); any > 2,500 (odds 15%). Kill: > 30% of System 2 goals issued in the pit (y < 500)
in the first 15 min, or Luna failures > 20%.

## dev2 result (System 2 on + memory + sight, fm2; 24 episodes): Luna 1,116 answers, 10 points (the new task text makes it cautious), p50 13.4 s;
goals: sight 41 (34 near the post), mem 4 (one film: a false re-find on the grass by the gate from a prototype taken with the stake under Mario),
s2 1. Within 300: 12; on top of the post: 2 episodes; pound landings within 300: 1; pounds on the post 0. The live Director adds little on top of
Sight; its value is the labels (director_shots now saved).

## dev4 (development run): dev1 config (Sight only, System 2 off) with the FM3 planner (runs/fm3/forward.pt, 4-s horizon, 371 programs,
acts scored where Mario lands and rests; working-tree snapshot of forward.py/planner.py copied into ../agent-run at 10:10 CDT). Seed 16004, 30 min.
Expected: pound landings within 300 of the post in >= 3 episodes (dev1: 3 in 42 traces), a pound on the post in >= 1 (odds 35%).
Kill: plan latency makes the fleet < 150 ticks/min per env, or no sight goals in 15 min.

## Measured 10:15 CDT (offline): System 2 cannot give a climb reward by pairwise height: on 98 pairs of own course frames differing by
> 300 units Luna picked the higher one 63 times, wrong 34 (64%); on 62 ties it said "same" 13 times (runs/s3/pairs). Health labels from the
own HUD reader (runs/hl, scripts/health.py): deaths usable, meter-drop "hurt" events are mostly drowning (bites not yet separable).
dev3 (climb Director + fm2 planner) stopped by its kill rule at ~20 min (23/24 System 2 goals below y 500; positions show they were in the low
start field pointing at the dirt path, not the pit, so the rule was crude); max height 1,634, no gain over r5a. Everything the climb needs
comes back to System 1 reaching the goals it is given.

## R1: PPO sharpens the one network's goal following (the previous session's NEXT #1), 10:20 CDT
Parent runs/b2/d4/policy.pt (gate: base = r5a frozen and used whenever no goal; branch = D3). PPO trains only the branch, on ticks with a goal:
self-set drill goals in the course plus Sight goals (post: pound, star: jump); reward = the drill's own-sense reward (+10 when the feet reach the
goal on 2 grounded ticks with the verb done after the goal started; shaping on grounded distance decrease; time cost). GPU 2, 24 envs,
4,500-tick episodes, seed 18001, 75 min, lr 1e-4, save every 20 updates (runs/s3/r1/policy.pt).
Frozen evaluation afterwards (D4 protocol: seed 13300, 24 x 4,500 ticks, drills, network alone, decoy control; scripts/drills.py --audit):
arrival R1 vs D4 18.6% and vs decoy; course entries vs 23/24.
Expected: arrival >= 0.25 (odds 45%); course entries >= 22/24 (odds 95%: the base is frozen); R1 - decoy CI excludes 0 (odds 60%).
Kill: at 40 min the training log's hit rate per goal not above its first 10 minutes' -> stop; any sign that goal-free play changed -> stop (bug).

## dev4 result (Sight + FM3 planner, 30 min, 45 course traces): within 300 of the post 22 (dev1 15/42), on top 0, pound landings near 0,
pounds on the post 0; 50 sight goals, 34 near the post. Film e05: the goal sat exactly on the post's top (checked against the telemetry
projection) but a raised point near the camera projects high on screen, the depth-weighted metric read it as far, and Mario ran past at 356
units while the camera made him look on top. Review of FM3: its 12 px act test is at the model's own error (pound chosen in 3% of plans).
Fix 049a9fc: walk to the object's ground point (the head's base), act onto its surface point; --land.

## dev5 (development run): Sight + FM3 planner with ground points, --land 20. Seed 16005, 24 envs, 30 min, GPU 1.
Expected: pound landings within 300 of the post in >= 3 episodes; Mario on top in >= 2; a pound on the post in >= 1 (odds 35%).
Kill: no sight goals in 15 min; plan latency makes the fleet < 150 ticks/min per env.

## R1 result: STOPPED at 22 min (before the 40-min check; clearly degrading). 1 own-sense hit in ~1,580 goals; lost goals rose from 55% to
75% of goals; KL to the parent 0.03 -> 0.7. Same failure as D1: the drill reward cannot teach, because the approach shaping (0.1 per 10 px)
about cancels the time cost (0.02 per tick), so approaching earns nothing net, and the strict hit (12 px, 2 grounded ticks) almost never fires.
The measured way to improve the network's goal following is distillation from a better planner (D3/D4), so the next round is: collect films
with the FM3 planner + ground points, distil into the gated network (D5), retrain the forward model on them (DAgger).

## b3 collection (10:42 CDT, GPU 2, 40 min, seed 19001): r5a drives; in the course self-set drill goals and Sight goals are executed by the
FM3 planner with ground points (--land 20); all 24 envs filmed every tick. Purpose: DAgger data for FM4 and the teacher for D5 (gated
distillation as D4). No evaluation claim from this run. Kill: disk < 40 GB.

## dev5 early film (e00): with ground points Mario ran straight at the post (218 units at tick 1675) and on past it; no act fired: the forward
model has almost no landings on raised small objects, so no pound is predicted to land on the top. Fix = practice (3b59e2a, --explore-act):
near a pound/jump goal's ground point, try one of the 4 best acts even when none is predicted to land; retrain the forward model on the attempts.

## b4 practice collection (queued to start when dev5 ends, GPU 1, 40 min, seed 19002): as b3 with --explore-act 0.3. Purpose: data for FM4
(background agent: extraction, FM4 with act attempts oversampled, D5 gated distillation; runs/s3/fm4, runs/s3/d5). Kill: disk < 40 GB.

## dev5 result (Sight + FM3 + ground points, land 20; 30 min, 42 course traces): within 300 of the post 24, Mario ON TOP of the post in 5
episodes (dev4 0, dev1 1, dev2 2), pound landings near 0, pounds on the post 0, stars 0. Approaching the ground point works; no act fires
because no act is predicted to land on the top (no such landing in the training films). Next: b4 practice -> FM4.

## b5 post-practice collection (queued after b3 ends, GPU 2, 40 min, seed 19003): b4's config with --no-self-goals, so r5a's habits bring
Mario to the plateau and only Sight goals (post: pound) are executed, with --explore-act 0.3. Why: in b4's first episodes the self-set drill
goals kept Mario in the pit (plateau 1/5 course episodes; 44/50 self goals in the pit). Data for FM4.

## b5 STOPPED at 13 min: the practice trigger used the walk score (any 4-s walk passing within 60 px), so exploratory pounds fired from far
away and derailed every approach: 9 course, 7 plateau, 0 within 300 of the post (dev5: 24/42). Fixed: practice only when the feet are within
40 px of the ground point. b4 (self goals + the same far trigger) finishes as general landing data only.
## b6 post-practice collection (11:40 CDT, GPU 2, 40 min, seed 19004): b5's config with the fixed trigger. Data for FM4. Kill: disk < 40 GB.
## b7 (queued after b4, GPU 1, 30 min, seed 19005): same as b6, second seed, doubles the post-practice data for FM4.

## Review (11 agents, 7 confirmed, 0 refuted) fixed in 5109c74: BLOCKER Sight's rest gate was not reset at episode end, so every env's later
episodes got no Sight goals until the previous episode's last close tick: dev2-dev5 and b3-b7 were biased against Sight (their Sight numbers
are lower bounds). Also: late Director points replaced Sight goals; memory re-anchored other targets; 'touch' was scored on grounded ticks;
committed acts were dropped mid-air when the goal ended; real-time runs did not carry the save.
b6/b7 restarted at 12:00 CDT from the fixed code into the same dirs (35 min; seeds 19014, 19015); their first-segment episodes stay as data.
