# State (2026-09-29 09:00 CDT)

Goal and rules: AGENTS.md. History (every session note, pre-registration, result) is in git; tags `pre-trim-2026-09-28`,
`pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`. Stars taken by the general architecture so far: 0.

## Start here: facts measured 2026-09-28 night before building (existing data; verified by a 4-critic adversarial panel)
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

## The engine as it stands: a learned actor replaced the program menu (built and measured 2026-09-28 night)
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

## What this means
The engine's first mechanism works where positives are dense: the reach skill is learned from the agent's own chunks and M's judgment,
generalises to new seeds, and beats the hand-made menu 4-5x on go goals; in practice mode it also beats the menu on jump. It is amortised
search over own experience, so it cannot leave the data manifold; its ceiling is the search it distils (11.6 px vs 32-42 px). The full
practice loop (play -> extract -> refit with guard -> re-search -> distil -> play) runs end to end, but four rounds of own play did not raise
the skill: the learning curve is flat within a measured noise floor. More of the same practice is not the next step. The three walls of
the raised/post exam (target supply, the label, M's raised knowledge) are untouched.

## Candidate next steps (one mechanism per session; funnel first; 30-min loops)
1. Why the curve is flat, measured before any new mechanism: (a) distillation gap: train the actor on its own search targets with a
   softmin-weighted target and more capacity, judged by the same offline protocol; if the held cost drops toward 12 px and the online go
   rate rises, the ceiling was the distil, not the data; (b) data coverage: count how many practice-round contexts fall outside the old
   data's coverage (nearest-neighbour distance in M's context encoding); if few, practice must be steered to new places (goals far from
   the feet, System 2 targets), not more of the same; (c) a press-tick head so argmax plans press A.
2. Evaluation noise: a curve point needs >= 12 envs x 30 min per mode (CI half-width ~5 points); budget rounds accordingly, or evaluate
   every second round.
3. Target supply for acts (general): own-sense candidates from parallax (points whose flow disagrees with the ground flow under the feet
   while moving); count per env-minute in runs/e2/learn/cache first (>= 5 per env-minute or approach stays the wall).
4. A success label for "on top of": the object's DINO prototype under the settled feet + parallax agreement; audit on the 43 telemetry
   raised landings and the 8 E2 falls before any count.
5. Verb -> press pattern from the brief by System 2 (one cached call) instead of the drill's hand-written A/Z rules; S2-judged outcome heads
   for verbs whose success is a visible change (post sinks, box breaks).
6. The 15 s world model (the owner's target): a recurrent latent trained to predict its own next inputs; M is a 2-4 s reach predictor with
   no observation model and cannot be lengthened into it.

## What works (in the tree, measured)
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
on-manifold constraint, counting raised landings with the screen-space hit label, removing the veto alone (P1).

## Artifacts (runs/ is gitignored)
Actor: runs/a1/actor.pt (66k slice), runs/a1/full{,_s1,_s2}/actor.pt (all data, seeds 0/1/2), runs/a1/actor2/actor.pt (+ own round), runs/a1/m3/forward.pt (M refit), runs/c1/a4/actor.pt + runs/c1/m4/forward.pt (after four rounds).
S2 arms: runs/a1/s2/{ACTOR,SHUF,PLAN,FULL,ACTOR2,FULLP,PRACTICE2,VAR_S1,VAR_S2,INIT,FINAL,FINAL_SHUF} (PRACTICE: 5-min fragment, GPU fault). Curve: runs/c1 (r1-r5 play/eval films, m1-m4 with their .data.npz, a1-a4, learn.jsonl; the raw cache was deleted for disk). Models: runs/s1/r5a/policy.pt, runs/s3/d5/policy.pt, runs/e1/m1/forward.pt,
runs/e2/learn/m1,m2/forward.pt, runs/s2/spot/{post_v3c,star_v1,mario_v2}.pt, runs/t1/hud/reader.pt. M data: runs/fm3/forward.data.npz,
runs/s3/fm4/{b3/forward,forward,b5,b6,b7}.data.npz, runs/e2/learn/m1,m2/forward.data.npz (714k anchors, 3.06M queries together).
Caches: runs/b2, runs/s3, runs/e2/learn, runs/a1 (cache dirs; b1 and c1 caches deleted, their samples live in the M data files). E1/E2 records: runs/e1, runs/e2 {PREREG,RESULT}.md.
