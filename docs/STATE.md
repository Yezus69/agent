# State (2026-09-29 12:00 CDT)

Goal and rules: AGENTS.md. History (every session note, pre-registration, result) is in git; tags `pre-trim-2026-09-28`,
`pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`. Stars taken by the general architecture so far: 0.

## Start here (2026-09-29): a learned return skill from own experience (world model + quasimetric)
Diagnosis: every star path needs RETURN, getting back to where the agent has been (practice at the post, climb a little further each
try), under natural resets only. Nothing in the tree could (route replay, maps, view graphs failed; the M actor reaches 2 s screen points).
The agent's memory tops out at y 2,140 (90% of 634k course frames at or below the plateau, 768; summit 4,242).

Mechanism (couch/agent/world.py, scripts/world.py; runs/w1, runs/w2):
- World: per-tick encoder of the agent's own senses (DINOv3 tokens pooled 8x10, the token window at the feet, feet, last 4 pads) -> 512-d
  place latent with an interval quasimetric (IQE 32x16), trained QRL-style on runs/w1/prep (1.75M ticks = 49 game-hours of the caches):
  spread random pairs (softplus cap 300), keep consecutive ticks within 1 (Huber violations, multiplicative dual; an additive dual ratchets
  lambda to 25k and squashes all distances), plus latent dynamics over 12-tick own chunks. 30k steps = 11 min on one 4090.
- The dynamics must see the encoder's hidden view features: the place latent is orientation-blind (dynamics MSE equals copy without them,
  5x better with them). Critic (world.Critic): predicts progress d(z_t, g) - d(z_t+12, g) of a chunk toward any goal, densely supervised.
- Return (world.Return, scripts/play.py --world): every 4 ticks score 1,024 remembered own chunks (C buttons excluded) by the dynamics +
  distance (or --critic) and play the best; --via aims at a remembered waypoint cell minimising d(now, w) + d(w, goal) when the goal is
  beyond one hop. Loop: perception 21-33 ms, planner 4-20 ms for 12 envs (lock-step).

Measured (telemetry only chooses and scores; held-out episodes r3_, b9_):
- Offline: cross-episode place AUC (<300 vs >1,500 units apart) 0.95 (w1) / 0.89 (w2) with no positions in training; d monotone in true
  distance (1.0 ~ 100 units, 2.9 ~ 450, 7.4 ~ 1,300; beyond ~2,000 units it jumps to ~270 = another region). Steering of the chosen chunk
  within 45 deg of the goal direction on random remembered goals 800-4,000 units away: critic 46.4%, dynamics 37.9%, random 24%.
- Online errands (12 envs x 20 min per arm, r5a habits from power-on, a held-out remembered view 800-4,000 units away, 30 s, hit within
  300 units; scripts/world.py compare/look). Numbers after the 13-agent review (only errands whose whole 30 s window was observed; deaths
  inside it count as misses; differences also standardised to the pooled goal-distance distribution, because a hit leaves the agent where
  goals are dense and makes its next goal easier):

  | arm | seed 31101 | seed 31102 |
  |---|---|---|
  | WORLD (goal view) | 30.3% (360); 800-1,600 units 60% | 22.8% (320); 32% |
  | SHUF (another view, scored on the assigned goal) | 10.2% (305) | 11.8% (287) |
  | HABIT (r5a alone, scored on the same goals) | 16.0% (331) | 18.7% (310) |
  | CRITIC (progress critic chooses) | 26.9% (312) | |
  | VIA (memory waypoints) | 20.8% (303) | |
  | ORACLE (diagnostic: telemetry compass steering) | 62.2% (548) | |

  Standardised differences (95% cluster-bootstrap CI): WORLD-SHUF +0.188 [+0.124, +0.253] and +0.112 [+0.053, +0.171] (goal-directed on
  both seeds); WORLD-HABIT +0.112 [+0.046, +0.182] and +0.043 [-0.026, +0.107] (beats the habits' own wandering on one seed only);
  WORLD-CRITIC -0.006 (tie); WORLD-VIA +0.077 [-0.003, +0.158] (waypoints no better, maybe worse). Path plots (runs/w2/*/look_errands.png):
  hits are direct paths; failures wander, stick to walls, or head off; SHUF hits are routes that happened to pass. HABIT is a strong
  baseline because goals come from past habit play along its routes. Fixed after the review for future arms: one candidate pool for every
  arm (--pool-prep), SHUF decoys drawn from the same distance band, place cells from training files only.
- Round 1 of learning from own practice (runs/w3): 20 min x 24 envs of the agent returning to its own remembered cells (--arm uniform, no
  telemetry in goal choice, 344k ticks recorded with --record) merged into memory (2.10M ticks), refit World + dynamics (fit seed 1),
  against a refit on memory only (same seed): NEW 33.0% vs CTL 31.8% on 31101 (standardised +0.009 [-0.056, +0.079]) and 35.3% vs 35.2%
  on 31102 (-0.024 [-0.088, +0.043]). One round of more of the same practice does not raise return (kill rule met). Fit-to-fit variance
  is large: both seed-1 refits beat the seed-0 w2 fit on 31102 (35% vs 23%, +0.108 [+0.043, +0.167]); offline played-chunk rank of the
  dynamics head varies 0.56-0.71 across fits. Best models now: runs/w3/new/world_dyn.pt and runs/w3/ctl/world_dyn.pt. Against the
  model-free controls on the same seeds, NEW beats HABIT by +0.149 [+0.079, +0.221] (31101) and +0.142 [+0.078, +0.207] (31102), and SHUF
  by +0.227 on both: return to remembered places is real and replicated at ~33-35% vs 16-19% habit vs 10-12% shuffled, ceiling 62%.
- Decision rule (runs/w4, model runs/w3/new): committing 8 ticks per plan instead of 4 gives 42.0% (352 errands, seed 31101; +0.083
  [+0.006, +0.162] over commit 4) and 37.8% (368, seed 31102; +0.031 [-0.037, +0.098]); over HABIT +0.239 [+0.165, +0.308] and +0.172
  [+0.100, +0.235], over SHUF +0.308 and +0.247: two-thirds of the compass ceiling. Commit 12 ties commit 8 (38.9%). BEST RETURN COMMAND:
  scripts/play.py ... --world runs/w3/new/world_dyn.pt --commit 8 (lock-step, 12 envs, r5a habits between errands). Scoring
  real 36-tick sequences by chaining the dynamics three times (stale view features) is worse (28.2%, -0.106 [-0.169, -0.044]).
- Frontier v1 (seed 51101, runs/w4/fr_nov, fr_s2): taking control the moment Mario lands keeps him near the spawn (y max 1,000, 3.9-4.1
  new places per 10k ticks vs 7.3 and y 1,654 for habits); System 2 choosing among thumbnails of nearby remembered places (195 calls,
  3.6 s median, sensible reasons: "practice grabbing a Bob-omb, a skill needed to defeat King Bob-omb") does not change that. Local frontier
  choice is the wrong design: let the habits carry Mario and use return for far goals.
- Frontier v2 (runs/w4/fr2_*: habits play the first 600 course ticks, then return with commit 8 to rarely visited remembered cells anywhere
  within quasimetric 300, explore 150 ticks with random own chunks): seed 31101 17.1 new places per 10k course ticks vs 7.3 for habits,
  y max 1,905 vs 1,654; seed 31102 5.0 vs 4.4, y max 1,278 vs 1,873. Own-sense arrivals at far rare cells only 11/148 and 6/154. No arm
  has passed the remembered height 2,140. Long-range return (other regions, quasimetric > ~40) is the exploration bottleneck.
- The ceiling: a perfect compass (telemetry heading, diagnostic only) hits 62%, so terrain costs ~38% and heading accuracy is the lever
  (return reaches half the ceiling). A critic that also sees the goal's view steers worse offline (39.2% vs 46.4%).
- Dead this session: AWR policy extraction from own data (goal ignored even with view features: steering with the real and a decoy goal
  equal); frontier v0 (return to rarely visited cells + random own chunks: 8.6 new places per 10k course ticks vs 7.3 for habits, while the
  errand arms explored 19-22: goal-directed travel to spread-out places is the better explorer).

## Next (in order)
1. Long-range return: arrivals at far rare places are 4-7% while 800-1,600-unit errands reach 55-65%. Chain the commit-8 controller
   through remembered cells only where the quasimetric jumps between regions (a graph over cells, edges where the measured return rate
   is high, not the one-hop waypoint rule that was marginal); measure errands at 2,800-8,000 units and frontier arrivals.
2. Use return where a star needs it: remembered views near the Chain Chomp post are within the good range; return there after every
   attempt instead of dying and replaying the whole chain, and count post attempts per env-hour (the old wall was ~0.035 per env-minute).
3. System 2 as chooser over far remembered places (thumbnails recorded live; the old films are deleted), only after 1 works.
4. Learning rounds: one round of more of the same practice gave nothing over a same-seed refit; fit-to-fit variance is large, so any
   future round needs a same-seed control and an ensemble of dynamics heads (--world a,b,c).

## Facts measured 2026-09-28 night on the M engine (verified by a 4-critic adversarial panel)
1. M's five event heads agree everywhere: spread of arrive p median 0.0004, p90 0.04, on random mashed pads 0.0002; corr(spread, mean)
   0.7-0.9; pairwise logit corr 0.985. Head disagreement is not epistemic uncertainty. Thompson/UCB/Plan2Explore over these heads is dead.
2. Imagination inside M cannot create the first raised landing: best of 806 programs gives arrive p median 0.74 on level goals (real 19.5%)
   and 0.005 on raised goals (real 2.5%). A model fit on 98.5% flat landings imagines flat landings. Only real attempts start a skill.
3. Gradient search through M (dynamics backprop, straight-through pads, marginal KL) finds an exploit in 300 steps (stick back, A+B mashed,
   Z ramp, never steering toward the goal; M scores it p 0.5). An actor must search over REAL own chunks or carry an on-manifold constraint.
4. The drill's own-sense hit for a raised target is fiction: 0/8 System 2 / memory jump hits in E2 were raised by telemetry, 4 were falls of
   258-534 units (the flow-tracked top point drifts with the camera onto where Mario lands). Screen space conflates depth and height. No
   raised count is valid until an own-sense label reaches >= 0.8 recall on the 43 telemetry raised landings and 0/8 on those falls, offline.
5. Raised-target attempt supply is ~0.035 per env-minute (0.17-0.27 act goals per env-minute from Director/memory/Sight, 68% lost before
   any act, 7-13% ever within 20 px). E2 already had a no-veto path (--explore-act 0.3, ~230 acts per round) and produced 0. Removing the
   veto (P1) is not the missing piece. The funnel's walls in order: approach (getting within reach), target supply, the label.

## The earlier engine: M + a learned screen-point actor (built and measured 2026-09-28 night)
Actor (couch/agent/actor.py, scripts/actor.py; commits f120cf3..961f070): for a remembered context and a goal (screen point + verb), score
K real own chunks (192 go / 96 jump / 32 pound, verb = the chunk's own press pattern) under the max of two independently trained Ms
(pessimistic; runs/e2/learn/m2 and runs/e1/m1), take the argmin trajectory distance over settled ticks 12-30 (+0.3 px/tick tie-break),
distil the best chunk's first 12 pads into an MLP on M's context encoding + goal offset + verb (cross-entropy). Play (planner.py Act, the
--mpc slot with --actor): re-plan every tick from live context, commit through a scheduled A/Z press plus 12 ticks; --practice samples tick 0.
The dataset stays in CPU memory. Search is cheap (9k rows x 64 chunks x 2 models in < 6 s); a fit is minutes.
- Offline (runs/a1, trained on the E2 round-2 slice, 66k contexts): uses the goal (held NLL 2.33 real vs 2.97 decoy), cross-model gap
  < 1 px (no exploitation), pads on-manifold; level-goal cost 32.6 px vs 88 random, 79 decoy, 14.8 best-of-806, 11.6 its own search targets.
- Online S2 (frozen, lock-step, 12 envs x 20 min per arm, self goals go/jump/pound 0.5/0.3/0.2; arms in a pair share seeds; press
  commit only in the seed 31002/31003 arms):

  | arm (seed) | actor data / M | mode | go goals | go hit | go lost | jump goals | jump hit | pound hit |
  |---|---|---|---|---|---|---|---|---|
  | ACTOR (31001) | 66k slice / m2 | argmax | 356 | 13.2% | 31% | 208 | 1.0% | 0/140 |
  | SHUF (31001) | 66k slice / m2 | argmax, shuffled goals | 369 | 2.2% | 50% | 221 | 0.5% | 0/145 |
  | PLAN (31001) | 806-program planner, veto off | | 325 | 3.4% | 27% | 190 | 9.5% | 1/126 |
  | FULL (31002) | all 714k / m2 | argmax | 457 | 17.5% | 25% | 245 | 2.0% | 0/158 |
  | ACTOR2 (31002) | all + own round / m3 | argmax | 420 | 12.4% | 27% | 259 | 2.3% | 0/165 |
  | FULLP (31003) | all 714k / m2 | practice (tick-0 sampling) | 371 | 13.7% | 39% | 220 | 7.7% | 2/145 |
  | PRACTICE2 (31003) | all + own round / m3 | practice | 353 | 13.6% | 36% | 183 | 13.7% | 0/126 |

  Episode-bootstrap 95% CIs of hit-rate differences: ACTOR - SHUF go [+0.07, +0.15]; ACTOR - PLAN go [+0.06, +0.14], jump [-0.13, -0.04];
  ACTOR2 - FULL go [-0.09, -0.01], jump [-0.02, +0.03]; PRACTICE2 - FULLP go [-0.06, +0.06], jump [+0.002, +0.12].
  Contact sheets (runs/a1/s2/*/look_*.png): go hits are real walks to the goal; jump hits in practice mode are real jumps landing at the
  point; timeouts cluster at the elevator boxes and slopes where Mario stalls short; lost goals leave the frame when the camera swings.
- One round of own experience (33 films of the actor's own play -> M refit m3, E1 AUC 0.869 kept, raised rank 0.79 -> 0.756 -> actor2 on
  all data + the round): NO gain on the reach skill. Argmax got worse on go (CI excludes 0); practice mode unchanged on go, better on jump
  (CI barely above 0). Confound not yet measured: fit-to-fit variance of the recipe itself (two fits of the same recipe on paired seeds).
  Training the actor on all 714k contexts vs the 66k slice: offline held cost unchanged (37.0 vs 32.6 px), online 17.5% vs 13.2% go on
  different seeds (not paired).
- Fit-to-fit variance (2026-09-29 04:15-04:36): three fits of the fixed recipe (all data, m2+m1, seeds 0/1/2) evaluated on the same
  worlds (seed 31002, 12 envs, envs 0-5 argmax, 6-11 sampling, 20 min): argmax go hit 16.3% / 11.8% / 16.1% (196 / 127 / 149 goals),
  every pairwise CI includes 0 (half-widths ~7 points); sampling half go 14.1% / 14.1%, jump 8.6% / 6.5%. The earlier ACTOR2 - FULL
  "worse by 5 points" lies inside this spread and is not a real degradation. A learning-curve point must clear ~10 points in one round
  or show a monotone trend over rounds. Runs: runs/a1/s2/{FULL,VAR_S1,VAR_S2}.
- Learning curve (2026-09-29 04:36-08:20, scripts/learn.py, runs/c1): four rounds of 20-min practice play (24 envs, actor sampling,
  seeds 41001-41004, 48 films per round) -> extract -> M refit (4 epochs, E1 guard; kept every round: AUC 0.857/0.866/0.870/0.863,
  raised rank 0.777/0.773/0.765/0.755) -> actor retrain (all data, newest round 3x). Each round's actor evaluated frozen on seed 31002
  (12 envs, 20 min; envs 0-5 argmax, 6-11 sampling):

  | actor | rounds of own play | argmax go (n) | sampling go (n) | sampling jump (n) |
  |---|---|---|---|---|
  | s0 (full) | 0 | 10.7% (112) | 10.8% (157) | 8.1% (124) |
  | a1 | 1 | 16.3% (129) | 14.5% (227) | 5.2% (115) |
  | a2 | 2 | 11.3% (124) | 13.8% (196) | 7.5% (120) |
  | a3 | 3 | 12.6% (119) | 10.4% (202) | 6.1% (99) |
  | a4 | 4 | 11.1% (144) | 11.4% (193) | 5.9% (85) |

  Noise floor on these 6-env halves: fit-to-fit spread ~5 points, run-to-run (same weights, same worlds) ~6 points, CI half-widths ~7.
  The curve is flat within that floor (every round-vs-round-1 CI includes 0; least-squares slope -0.3 points per round; kill rule fired).
  Decisive paired test (seed 31004, 12 envs x 30 min, split protocol): a4 vs s0 argmax go 10.2% (205) vs 13.6% (235), CI [-0.10, +0.03];
  sampling go 14.1% (347) vs 15.9% (270), CI [-0.07, +0.04]; sampling jump 5.5% vs 5.9%; all 12 envs go 12.7% vs 14.9%, CI [-0.07, +0.02].
  a4 vs its shuffled-goal control (20 min): argmax go 10.2% vs 2.5%, sampling go 14.1% vs 7.2%, jump 5.5% vs 0.9%, all CIs above 0.
  VERDICT: four rounds of own play (192 films, ~3.6 course-hours of practice) did not improve the reach skill; the loop's mechanics run end
  to end, the skill stays goal-directed, and the learning curve from own experience is flat. Contact sheets of a4's play look like s0's.
  Candidate causes, none yet tested: the practice films add contexts already densely covered (self goals in the same pit and grass), so the
  search targets do not change; the actor's ceiling is the distillation gap (32-42 px vs 12 px for its own search), not data; the M refits
  are marginal (E1 AUC 0.857-0.870) and erode raised knowledge; the evaluation cannot see gains under ~7 points.
- Verb gap: the argmax actor almost never plans a press (A edge 0.02 per tick in its plans, so a press appears in few plans and re-planning
  drops it); tick-0 sampling restores presses (jump 7.7-13.7% vs the planner's 9.5%). The imitation target (first 12 pads of the best
  chunk) encodes press timing poorly; a press-tick head or a softmin-weighted target is the next modelling step.

## What works (in the tree, measured)
- World + Return (top section): quasimetric place memory from own play; return to remembered views 25-33% vs shuffled 12-14%.
- Consequence model M, couch/agent/forward.py (trajectory head + 5 bootstrap event heads): landed-vs-missed AUC 0.868 on 559 held-out
  attempts; ranks the played chunk above 79% of foreign chunks for raised landings; trajectory error ~16 px at 1 s. Predictor only.
- Actor (above). Planner (couch/agent/planner.py Planner): the 806-program menu, kept only as the evaluation baseline; delete when the actor
  is re-measured with the press commit.
- System 2 (GPT-6 Luna, couch/agent/s2.py, director.py): names and verifies visible targets (precision 0.92 with the second look) and gives
  a base point; carried by async flow and target memory (drill.py). Cannot judge height or landings (recall 0.20); cannot navigate.
- Real time: RtFleet with --warm: 1 agent p99 44 ms, 8 agents p99 45 ms; frames carry evaluation-only Mario state (protocol v5, binaries/v3).
- Habits r5a (runs/s1/r5a) reach the course ~85%; gated goal network D5 (runs/s3/d5).
- Learning rounds, scripts/learn.py: lock-step collection -> extraction -> warm refit of M with a held-out AUC guard (add the actor retrain).
- Evaluation: scripts/goals.py (per-verb goal funnel, episode-bootstrap CI between arms, goal-window contact sheets), scripts/score.py
  (telemetry tops, post pounds, stars, --look), scripts/film.py.

## Not to restart (measured dead ends; details in git history)
Dreamer/RSSM "mind" (5.23M decisions, 0 stars), view graphs, route replay, maps/SfM/relocalisers, VLM progress rankings, RND/novelty rewards,
PPO on self-set drill rewards, hindsight goal imitation (learns "repeat the previous action"), S2-labelled landing heads, success-gated
planning, VLM direct motor control, NitroGen, head-spread exploration over shared-trunk heads, dynamics backprop through M without an
on-manifold constraint, counting raised landings with the screen-space hit label, removing the veto alone (P1), AWR goal-conditioned policy
extraction from own undirected data (ignores the goal), frontier by local novelty + random own chunks (explores no more than habits).

## Artifacts (runs/ is gitignored; 2026-09-29 cleanup deleted every film and eval-arm recording, 110 GB)
World: runs/w1/prep (features of 1.75M own ticks + evaluation-only telemetry), runs/w2/world_dyn.pt (best: rebalanced fit + view-conditioned
dynamics; .cells_r3.pt cache), runs/w2/critic.pt, runs/w1/world*.pt (first fit). Online arms: runs/w2/{ab_,rep_,cr_,via_,or_}* (errands.jsonl,
eval_trace, look_errands.png). Models: runs/s1/r5a/policy.pt (habits), runs/s3/d5/policy.pt, runs/e1/m1, runs/e2/learn/m1,m2, runs/c1/m1-m4,
runs/a1/m3 (forward.pt + .data.npz), actors runs/a1/{actor.pt,full*,actor2}, runs/c1/a1-a4, spot heads runs/s2/spot/*.pt, HUD runs/t1/hud.
M data: runs/fm3, runs/s3/fm4/{b3/forward,forward,b5,b6,b7}.data.npz, runs/e2/learn/m1,m2 (714k anchors). Caches (DINO tokens, feet, flow,
pads per tick): runs/s3/cache, runs/e2/learn/cache, runs/a1/cache; eval_trace telemetry kept beside each run and aligned tick for tick.
