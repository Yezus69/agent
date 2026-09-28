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
