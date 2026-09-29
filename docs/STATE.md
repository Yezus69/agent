# State (2026-09-28 21:00 CDT)

Goal and rules: AGENTS.md. History (every session note, pre-registration, result) is in git; tags `pre-trim-2026-09-28`,
`pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`. Stars taken by the general architecture so far: 0.

## Start here: the one diagnosis every session must act on
Every learner in this repo worked the moment real successes existed in its data: castle->course 63/64 vs 2/60 shuffled (critic v2),
slippery-ramp climb 0/55 -> 41/43 in ~1 h (PPO, dense checker), locomotion to screen goals 26.8% vs 8.1% (planner over a forward model),
the (rejected) hand recipe 33/288 stars real time. Every learner stalled where the target event has ~0 natural frequency: 0 post pounds in
~100 practice attempts, 0 in the Quest rounds, 0 raised-top landings in 185 System 2 practice goals (E2). Twelve architectures in eight days
built better predictors, gates and scorers around an empty positive set, passed offline gates (AUC 0.85, head recall 77%, relocalisation 2.5
units) and then produced 0 online. The missing piece is a general way to GENERATE FIRST SUCCESSES (attempts at the target), not a smarter model.

## Session contract (proposed to the owner 2026-09-28; follow it unless he says otherwise)
- ONE mechanism per session. Before any run, compute from existing films how many positive events per GPU-hour the loop will see; if fewer
  than ~100, the session works on generating attempts, not on predictors or learners.
- Report first, every run: attempts at the target per env-minute, then hits among them (the funnel). Then the learning curve: success per
  attempt against practice minutes, frozen weights, new seeds, with a shuffled control.
- Iterate in loops of 30 min or less, at least 3-6 iterations before any redesign; a redesign needs a written, measured reason.
- Train where successes are dense; the star or the post is a daily exam, not the training target.
- Pre-registration and multi-agent review only before runs of 1 GPU-hour or more, or before a claim to the owner; inner loops get a one-line
  hypothesis and kill rule in the commit message. Docs and evaluation machinery at most ~20% of the effort.

## What works (in the tree, measured)
- Consequence model M, couch/agent/forward.py (trajectory head + 5 bootstrap event heads: arrive, touch, signed miss), runs/e2/learn/m2/forward.pt
  (latest kept) and runs/e1/m1/forward.pt: landed-vs-missed AUC 0.868 on the 559 held-out attempts (old forward model 0.689, goal distance
  alone 0.667); within-state pad-swap AUC 0.77 vs 0.50 shuffled; ranks the played pad above 79% of others for raised landings. It is a good
  predictor of what a pad chunk does; it is not a success generator.
- Planner, couch/agent/planner.py: 10 Hz over M; act programs scored by M's event probability; walks to a goal's ground point.
- System 2 (GPT-6 Luna, couch/agent/s2.py, director.py): names and verifies visible targets (precision 0.92 with the second look) and gives a
  base (ground) point; carried by async flow and target memory (couch/agent/drill.py). Cannot judge height or landings from frames (land-on-top
  recall 0.20; "which is higher" 64%); cannot navigate.
- Real time: RtFleet with the actor GPU held at full clock (--warm): 1 agent p99 44 ms, 8 recorded-frame agents p99 45 ms. Real-time frames
  carry evaluation-only Mario state (protocol v5, binaries/v3), so real-time arms are scorable (scripts/score.py: tops, post pounds, stars,
  --compare, --look contact sheets).
- Habits r5a (runs/s1/r5a) reach the course ~85%, the Chomp plateau ~70% of course episodes; gated goal network D5 (runs/s3/d5) follows
  goals without forgetting the castle chain.
- Learning rounds, scripts/learn.py: lock-step collection -> extraction -> warm-start refit of M with a held-out AUC guard.

## Why E2 failed (runs/e2/RESULT.md) and what that rules out
The planner acts only when M predicts success (p >= 0.5); M predicts ~0 for events it has never seen, in all five heads, so Thompson heads add
nothing. 185 System 2 jump/pound goals -> 0 landings on top; 169 of 264 goals were lost by the tracker before any act (targets move or leave
the view; most were the pit's moving elevator platforms). Raised landings are 1.5% of own landings (~5 per course-hour): 100 positives would
take ~20 h. Ruled out: any gate on predicted success; training on the post; S2-labelled landing heads.

## Candidate next steps (the next session decides; think first, then build the learning engine)
Main line the owner favours: a latent world model trained continuously on the agent's own experience (~15 s context), a learned 10 Hz actor
trained inside it (imagination from remembered states = resets that exist in every game), exploration where the model is uncertain, rewards
from Luna's task decomposition and judgments distilled into heads. The earlier RSSM 'mind' (5.23M decisions, 0 stars) failed on global
novelty rewards and whole-game credit; keep imagined skills short and goal-directed.
Cheap diagnostic with existing parts (P1, ~5 h, one 4090): does removing the success veto make first successes happen?
Turn M + planner into a success generator on targets where attempts are dense:
1. Remove the success veto in planner.py (the `land` / p >= 0.5 act gate): score act chunks by M mean + k * spread of the 5 heads + an
   untried-count bonus c / sqrt(1 + n_tried), add 2 perturbations of the best chunk; the chunk always runs once Mario is within reach.
2. Targets: the nearest raised surface in view (Sight heads, self goals, cached Director-verified boxes); static ones first; not the post.
3. Success: M's own arrive event at the target's top point (feet settled); audit its precision against sealed telemetry on the first 100
   attempts (>= 0.8 or fix the label first).
4. Report the funnel at 15 min; 3 x 25-min rounds with guarded refits; frozen real-time arms M_POST / M_PRE / M_SHUF (labels permuted) / BASE.
Pass: top landings per act goal M_POST >= 2x M_PRE (film CI > 1) and > M_SHUF, practice curve slope CI > 0. Kill (each names the next step):
attempts < 1 per env-minute at 15 min -> approach is the wall (practice must move into the world model's imagination); label precision < 0.8 -> fix the own-sense label; flat
curve after 1,000 attempts and 2 refits -> M + an open-loop chunk menu cannot learn a precise skill; next mechanism is a closed-loop actor.

## Owner principles (2026-09-28 night; also in AGENTS.md) and what they rule in and out
- Learn from the agent's own experience, sped up by priors in pretrained weights (Luna, DINOv3); intelligence in weights. No expert data of any
  kind: no gameplay videos, no teleoperation, no demonstrations, no hand-written routes or skills, not even as scaffolding.
- Resets: natural ones (death, respawn, match restart) and imagination inside the agent's own world model from any remembered moment; that is
  how "practice the same spot 100 times" works in Fortnite too. Emulator state restore: diagnostic only, never in a result.
- S1 target: ~15 s of past context, ~15 s of predicted future (a latent world model), pad at 10 Hz from weights.
- Where the data comes from without humans: the fleet (24 SM64 copies, faster than real time for training), the world model's imagination,
  and the priors (Luna decomposes the task, proposes goals, judges outcomes; its judgments get distilled into small fast heads).
- The open problem the owner is betting on: a general learner from pixels and pad that beats games and humans. Push to solve it; say plainly
  what each experiment shows. The 806-program planner menu is hand-designed motor vocabulary and should be replaced by a learned actor.

## Not to restart (measured dead ends; details in git history)
Dreamer/RSSM "mind" (5.23M decisions, 0 stars), view graphs, route replay, maps/SfM/relocalisers, VLM progress rankings, RND/novelty rewards,
PPO on self-set drill rewards, hindsight goal imitation (learns "repeat the previous action"), S2-labelled landing heads, success-gated
planning, VLM direct motor control, NitroGen.

## Artifacts (runs/ is gitignored)
Models: runs/s1/r5a/policy.pt, runs/s3/d5/policy.pt, runs/e1/m1/forward.pt, runs/e2/learn/m1,m2/forward.pt, runs/s2/spot/{post_v3c,star_v1,
mario_v2}.pt, runs/t1/hud/reader.pt. M training data: runs/fm3/forward.data.npz, runs/s3/fm4/{b3/forward,forward,b5,b6,b7}.data.npz,
runs/e2/learn/m1,m2/forward.data.npz. Caches (r5a tokens, feet, flow, pads per tick): runs/b1/cache, runs/b2/cache, runs/s3/cache,
runs/e2/learn/cache (~2.4M ticks). E1/E2 records: runs/e1/{PREREG,RESULT}.md, runs/e2/{PREREG,RESULT}.md.
