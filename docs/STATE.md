# State (2026-09-28 13:15 CDT)

Goal and rules: AGENTS.md. Everything older than this file (session notes, pre-registrations, run scripts, sheets, results tables) is at git tag
`pre-trim-2026-09-28`; earlier tags: `pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`. No star has been taken by the general
architecture yet. The owner's instruction (2026-09-28): solve System 1 on paper before running anything; the learner must work for any game,
including online matches against humans in real time (Fortnite battle royale).

## The system as it stands (one architecture; per game only an adapter and a brief)
- Adapter (couch/adapter): SM64 lock-step fleet `fleet.py` (training/dev convenience) and real-time `sm64_rt.py` (the real test). The game's own
  save persists per env slot in both, so stars accumulate like a human's; a star is scored as an increase within an episode. Telemetry is
  evaluation only (scripts/play.py Milestones, scripts/score.py).
- Perception: DINOv3 patch tokens (couch/perception/encoder.py, couch/agent/signals.py Eyes), 20x15 patches at 320x240.
- System 1:
  - the one recurrent network `policy.py` (runs/s1/r5a lineage; its habits go from power-on into Bob-omb Battlefield and to the Chain Chomp's
    plateau). Gated form (D4/D5): a frozen base used whenever no goal is given (goal-free play is the parent's exactly, so old skills cannot be
    forgotten) and a goal branch used while a goal is given (screen point + verb).
  - goals `drill.py`: a goal is a screen point + a verb (go, jump onto, pound onto, touch a floating thing); sources: self-set drills, Sight
    (System 1's own detectors of objects System 2 named), System 2's live points, and memory (a DINOv3 prototype of System 2's target).
    A goal has a ground point (where to walk) and a surface point (where to act).
  - a 10 Hz planner `planner.py` over a learned forward model `forward.py` (predicts the avatar-to-point screen offset for 4 s given a pad
    program; programs = walks, walk-then-act, act timings; acts scored where Mario lands, touch scored in the air; optional practice).
    42-52 ms for 24 envs: lock-step only, not real time.
- System 2: GPT-6 Luna (`s2.py`, persistent app-server client, 5-14 s per image question under load). Live: the Director (`director.py`) names the
  next visible target + verb; `--verify` adds a second whole-frame call with the point ringed. Offline: labels of the agent's own frames
  (`label.py`, scripts/spot.py for object heads `spot.py`, scripts/hud.py for the HUD reader `hud.py`), task decomposition (couch/configs/tasks).
- Learning: PPO (`ppo.py`), distillation of the planner's goal-directed play into the network (`hindsight.py`, scripts/hindsight.py distill),
  forward model from own films (scripts/forward.py), heads from System 2's labels (scripts/spot.py).

## What is measured (what a new session needs to know)
System 2
- Names distinctive visible objects precisely only with the second look: precision 0.39 -> 0.92, recall 0.93 -> 0.85 on 255 labelled own frames.
- Is not a navigator and cannot judge progress from frames: direction to a goal 39% within 45 deg (straight ahead 46%); "which frame is higher"
  64% on pairs 300+ units apart; it calls the brown pit floor "the uphill path"; it boxes horizon hills as "the mountain".
- Live points are late (p50 12 s at 24 envs): by then the object has usually left the view. Its value reaches the pad through System 1's
  heads trained on its labels: the post head (post_v3c) 77% recall on near-visible frames, 4 false fires in 9,565 frames, 2.9 px, 10 Hz.
System 1
- Habits (r5a): course entry ~85%, the Chomp's plateau ~70% of course episodes; the agent never climbs (0.17% of course samples above y 1,500;
  summit y 4,242) and the summit is essentially never in its frames (15 of 1,938; the camera looks down, walls block it).
- Goal following: planner over fm2 26.8% arrival vs 8.1% habits alone; the distilled network alone (D4, gated) 18.6% vs 8.1% (decoy 11.5%) with
  the castle chain intact (course 23/24). PPO with the drill reward fails (D1, R1): approach shaping cancels the time cost and strict own-sense
  hits are ~0.1% of goals.
- Forward model: FM4 (+b6/b7 practice, runs/s3/fm4/b67) 9-12 px at 1 s on its own play, separates landed from missed acts AUC 0.66-0.68.
- The Chain Chomp's post: with Sight + ground points the planner brings Mario within 300 units in ~45% of course episodes and circles its base,
  but no pound has ever landed on it (~100 practice attempts in b6-b9; all from the base, closest 82 px from the top). No model can predict a
  landing it has never seen, practice attempts are rare (~25 per 40 min: the lunging Chomp keeps Mario off the base), and a single pound
  timing overshot from a running leap (timing vocabulary --pound-z added, untested at scale).
- The rejected one-star recipe (hand-written leap-and-pound, 09-26) reached 12.5% stars lock-step, 11.5% real time: the physics is doable.

## The System 1 problem (to solve before running anything)
A real-time controller (pad every tick at 10 Hz or faster, never waits for System 2) that learns from its own experience in ANY game to
(a) reach and act on whatever System 2 names, precisely (land on a small post beside a lunging enemy; in Fortnite: aim, build, take cover),
(b) acquire a new skill from few attempts (a star, an elimination), and (c) explore to places it has never been (the mountain path), where
online games give real-time experience only (no resets, no fast-forward, no savestates). Today's System 1 fails (a) near objects, (b) in sample
efficiency (practice is rare, PPO on the drill reward cannot teach), (c) entirely (never leaves the habit's region, cannot look around), and the
only precise executor (the planner) is not real time. The design must say, for any game: what the goal interface is, where each skill's success
signal comes from (own senses: detectors trained on System 2's labels), how every attempt becomes training data (hindsight over landings,
hits, deaths), how exploration picks new places, and how it all runs in one network at 10+ Hz.

## Artifacts on disk (runs/ is gitignored; paths used by code and configs)
runs/s1/r5a/policy.pt (habits), runs/b2/d4/policy.pt and runs/s3/d5/policy.pt (gated goal networks), runs/s2/spot/{post_v3c,star_v1,mario_v2}.pt
(heads), runs/t1/hud/reader.pt (HUD reader), runs/b1/fm2, runs/fm3, runs/s3/fm4, runs/s3/fm4/b67 (forward models), caches runs/b1/cache,
runs/b2/cache, runs/s3/cache (tokens, feet, flow, pads per tick of own films), films runs/b1/c1,c2, runs/b2/p1,p2, runs/s3/b3..b9.

## Adopted System 1 design (design panel 2026-09-28: 6 independent designs incl. GPT-6 Astra, 3 judges, 1 synthesis; APPROVED by the owner 2026-09-28)
"Handle-Target-Event": extend the one mechanism measured to work (a pad-conditioned forward model + planning) into one consequence model,
learn events where they are cheap, and keep a distilled actor so the pad is always ready.
- Goal interface. System 2 sends {frame it looked at, target (text + verified box), event, avoid, ttl}. The target is bound on that frame and
  re-found every tick (flow + prototype; recurring nouns get a distilled Sight head). Events: reach, land-on-top, touch, hit, pickup (HUD
  change), look-at. The handle is whatever the pad controls, found by action contingency (Mario; the crosshair in a shooter).
- Success signals from own senses: event heads on DINOv3 tokens + flow, distilled from System 2's second-look labels of own frames, used only
  at held-out precision >= 0.8; a graded signed miss (handle-to-target offset after settling, over the target's apparent size).
- Learning. One consequence model M(context, handle, query point, executed pad chunk) predicts 2 s of handle-to-point offsets, each event's
  probability, damage and the signed miss (5-head ensemble). Every tick of every film is data (the executed pad is the action; every screen
  point is a hindsight query labelled by the event heads). Analogue practice: land-on-top is one event on ANY raised surface (as a hit on a prop
  is the same event as a hit on a player), so positives come where attempts are cheap (~33 landings per course-minute per env), not only at
  the target. Few attempts: a per-target Bayesian last layer updated from each signed miss (Thompson), and episodic recall of past successes.
  The actor is distilled from planner choices that ended in events, gated over the frozen habits (D4).
- Exploration: a reachability head (seconds between two moments of own play) defines novelty (a place > 3 s from every archive entry, so
  turning in place is not novel); frontier targets by productivity/sqrt(visits); novelty only PICKS targets and is never paid; practice goals
  where the ensemble is uncertain; look-at at frontier cells so System 2 can name distant landmarks.
- Real time: every tick DINOv3 + trunk + actor give a pad; M scores ~256 candidate chunks (actor proposals, own executed segments, perturbations,
  past successes) from the state predicted at t + latency and replaces the actor's pad only if ready within 50 ms. Training runs continuously on
  the second GPU with hot-swapped weights behind a rollback guard.
- Fortnite unchanged: adapter + brief; handle = crosshair/avatar; events = hit marker, damage numbers, shield loss, elimination feed, wall
  placed, pickup; cover = reach a point with the enemy's sightline as avoid; death is the game's own reset.
- Gates, in order: E1 offline (~3 h; caches b1, b2, s3/b3-b7, b8/b9 held out): landed-vs-missed AUC >= 0.75 (FM4 0.66-0.68) with the
  shuffled-pad control <= 0.60, land-on-top head precision >= 0.8, reachability novelty lower for turning than for walking, one-agent tick
  p99 <= 50 ms; kill: AUC < 0.72 -> nothing goes online. E2 analogue practice (2 h + frozen real-time eval on new seeds, arms REAL /
  SHUFFLED target / BASE / actor alone / System 2 off): held-out tops landed >= 2x and a pound on the post in >= 5% of course episodes.
  E3 the mountain (only after E2): course samples above y 1,500 from 0.17% to >= 2%.
- Biggest open risk (panel): events learned on analogues may not transfer to the real target beside a moving adversary (the post by the
  lunging Chomp; a human who dodges). My additions: the land-on-top head needs a label source that System 2 can actually see (before/after
  frame pairs, verified); M at 256 candidates must be measured in the real-time loop, not beside a live run; E1 must include the b8/b9
  timing-variant attempts.

## E1 result (2026-09-28 14:40 CDT; pre-registered 13:52 CDT commit 42c0daf; runs/e1/PREREG.md, runs/e1/RESULT.md)
E1 FAILS, so E2 has not run (owner's rule). No game was run; stars 0. ~1.6 GPU-hours, 137 Luna calls (meter unchanged).
- E1-1 PASS, the kill criterion: the consequence model M (couch/agent/forward.py, 5 bootstrap event heads: arrive, touch, signed miss;
  runs/e1/m1/forward.pt) scores landed-vs-missed AUC 0.849 on the 559 held-out attempts (FM4+b6/b7 0.689, goal distance alone 0.667,
  M on shuffled chunks 0.725, a pad-mechanics logistic 0.747; film CIs of all differences above 0). Within-state chunk swap: 0.754 vs
  0.498 for the shuffled model. On b8/b9 post pounds (33, none landed) M predicts no landing (FM4 18%).
- E1-1b PASS: for the 82 held-out raised landings (1.5% of own course landings) M ranks the played chunk above 79% of foreign chunks
  (CI 0.73-0.85; shuffled 0.46). M knows which pad puts Mario on a raised surface. No held-out landing on the post exists.
- E1-2 FAIL (robust): Luna labels "landed on top" from a before/after pair at precision 0.86 but recall 0.20 (upper CI 0.32); it says no
  whenever the camera re-frames and the take-off height leaves the view. The design's land-on-top head has no System 2 label source.
- E1-3 FAIL on the literal control only: the R-net (couch/agent/reach.py) tells the same place seen from another direction from a
  different place at AUC 0.885 (token-cosine 0.747), but its shuffled-label control scored 0.614 > 0.60; post-hoc fair nulls score
  0.52-0.63, so that bar sits inside the null's spread on 32 films. It would call 54% of true revisits novel.
- E1-4 PASS: one agent at 10 Hz on an idle 4090, tick p99 48.2 ms (actor pad p99 26 ms, M ready within 50 ms on 99.9% of ticks). The GPU
  sits at its idle clock; with a trainer on the same GPU p99 32 ms; 4 agents p99 82 ms (M ready 51%). Real time = one agent per GPU as built.
- Caveat: the approved AUC label only means "standing on that flat point within 4 s"; E1-1b is the E2-relevant test.
- Owner decisions needed before any online run: (1) replace the S2-labelled land-on-top head by M's own arrive event at the target's
  top point (S2 verified box -> top point; M already ranks raised landings) or pre-register a changed label design (landing frame by own
  senses, a view that keeps the take-off point); (2) accept E1-3 on its effect size or re-test with more films and a fair null;
  (3) E2 at one real-time agent per GPU. SM64 pad timings still define M's training label (events() A/Z windows): replace with an own-sense
  settle in E2.

## E2 (pre-registered 2026-09-28 18:35 CDT, runs/e2/PREREG.md; owner delegated E1's decisions: "a general agent for any complex game; SM64 is
a test bed; in SM64 we want ALL stars")
Decisions: (1) land-on-top success = M's own arrive event at the target's top point; System 2 only names/verifies targets and gives their
base; (2) E1-3 accepted on effect size; (3) real time with the actor GPU held at full clock (--warm; 8 recorded-frame agents p99 45 ms);
(4) real-time frames carry evaluation-only Mario state (protocol v5, binaries/v3) so real-time arms are scorable.
Learning: scripts/learn.py, 3 x 25-min lock-step practice rounds (System 2 practice task, Sight, self goals; planner over M with one Thompson
head per goal; --delay 1), warm-start refit of M after each round with a guard on E1's held-out AUC (>= 0.82).
Frozen real-time arms: TOPS_POST vs TOPS_PRE (M after vs before practice), REAL (Chomp task), SHUFFLED, S2OFF, ACTOR (D5), BASE.
Pass: System 2 top hits per act goal >= 2x after practice (CI > 1) AND post pounds >= 5% of REAL course episodes with REAL > SHUFFLED.

