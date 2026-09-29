# State (2026-09-29 00:00 CDT)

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
- Online S2 (frozen, lock-step, 12 envs x 20 min per arm, self goals go/jump/pound 0.5/0.3/0.2, seed 31001, same seeds per pair):

  | arm | go goals | go hit | go lost | jump goals | jump hit | pound hit |
  |---|---|---|---|---|---|---|
  | ACTOR (argmax) | 356 | 13.2% | 31% | 208 | 1.0% | 0/140 |
  | SHUF (actor, shuffled goals) | 369 | 2.2% | 50% | 221 | 0.5% | 0/145 |
  | PLAN (806-program planner, veto off) | 325 | 3.4% | 27% | 190 | 9.5% | 1/126 |
  | PRACTICE (actor, tick-0 sampling; 5 min, GPU fault) | 107 | 15.0% | 34% | 56 | 7.1% | 0/34 |

  Episode-bootstrap 95% CI of the difference in go hit rate: ACTOR - SHUF [+0.07, +0.15]; ACTOR - PLAN [+0.06, +0.14]. Jump: PLAN - ACTOR
  [+0.04, +0.13] (the planner presses A at once; the argmax actor procrastinated a press a few ticks into its plan; fixed in 961f070 by
  committing through the press, not yet re-measured). Contact sheets (runs/a1/s2/ACTOR/look_go.png): hits are real walks to the goal;
  timeouts are goals by the elevator platforms and on slopes where Mario stalls short; lost goals leave the frame when the camera swings.
- One round of own experience: ACTOR's 33 films extracted (runs/a1/cache), M refit warm (runs/a1/m3), actor retrained on all remembered
  data + the new films (runs/a1/actor2), against the same recipe without the new films (runs/a1/full). RESULT_PAIR3

## What this means
The engine's first mechanism works where positives are dense: the reach skill is learned from the agent's own chunks and M's judgment,
generalises to new seeds, and beats the hand-made menu 4x on go goals. It is amortised search over own experience, so it cannot leave the
data manifold; its ceiling is the search it distils (11.6 px vs 32.6 px: capacity, denoised targets, or more remembered contexts).
It does not touch the three walls of the raised/post exam (approach is now better; target supply and the label are untouched).

## Candidate next steps (one mechanism per session; funnel first; 30-min loops)
1. Close the amortisation gap and the verb gap: measure ACTOR with commit-through-press (jump), practice arm at 20 min; targets from a
   softmin over candidates instead of the argmin; actor capacity/steps; then the learning curve over rounds (own films -> M -> actor).
2. Target supply for acts (general): own-sense candidates from parallax (points whose flow disagrees with the ground flow under the feet
   while moving); count per env-minute in runs/e2/learn/cache and runs/a1/cache first (>= 5 per env-minute or approach stays the wall).
3. A success label for "on top of": the object's DINO prototype under the settled feet + parallax agreement; audit on the 43 telemetry
   raised landings and the 8 E2 falls before any count.
4. Verb -> press pattern from the brief by System 2 (one cached call) instead of the drill's hand-written A/Z rules; S2-judged outcome heads
   for verbs whose success is a visible change (post sinks, box breaks).
5. The 15 s world model (the owner's target): a recurrent latent trained to predict its own next inputs; M is a 2-4 s reach predictor with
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
Actor: runs/a1/actor.pt (66k slice), runs/a1/full/actor.pt (all data), runs/a1/actor2/actor.pt (+ own round), runs/a1/m3/forward.pt (M refit).
S2 arms: runs/a1/s2/{ACTOR,SHUF,PLAN,PRACTICE,FULL,ACTOR2}. Models: runs/s1/r5a/policy.pt, runs/s3/d5/policy.pt, runs/e1/m1/forward.pt,
runs/e2/learn/m1,m2/forward.pt, runs/s2/spot/{post_v3c,star_v1,mario_v2}.pt, runs/t1/hud/reader.pt. M data: runs/fm3/forward.data.npz,
runs/s3/fm4/{b3/forward,forward,b5,b6,b7}.data.npz, runs/e2/learn/m1,m2/forward.data.npz (714k anchors, 3.06M queries together).
Caches: runs/b1, runs/b2, runs/s3, runs/e2/learn, runs/a1 (cache dirs). E1/E2 records: runs/e1, runs/e2 {PREREG,RESULT}.md.
