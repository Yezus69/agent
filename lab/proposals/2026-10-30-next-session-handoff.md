# Next session handoff (written 10-30 ~16:40 at the owner's request; supersedes 2026-10-31-next-session-brief.md)

Read AGENTS.md, docs/STATE.md, lab/QUESTION.md (Q4), then this. Verify every number here against its R id before building on it.

## The owner's words for this session (10-30, quoted)

- "the end goal in playing any video game is to beat the levels and progress in the game and eventually beat the game. Our agent
  needs to improve its gameplay overtime to beat the game it is playing"
- "the agent needs to have a purpose to use all of this info, all of these learning signals need to improve our agents game
  playing ability"
- "Terra needs to know that the end goal is to beat the game ... we need to know if this will provide useful learning signal to the
  agent that plays at real time or fast network ... Make sure the optimization pressure the agent feels needs to be in correct
  direction to make improvement in gameplay."
- "LLMs are slow and will never be able to work in real time to make controls and actions"
- "that next session cant be bias towards your ideas. its needs to make truly hard effort in making the system and agent
  significantly better at playing the game. It will need to do brain surgery on models at every run to make sure neurons and
  layers are working as expected and the learning signals and credits of time going all the way back. maximum amount of
  information needs to be processed by our computer and extract meaningful information for our agent to learn and gain abilities
  to play sm64 and get stars."
- He considers the current system the only one that has shown promising results; it needs updates so it learns the correct
  information. He agrees the main gap is priors: Terra knows much of what a human knows, but today it only grades afterwards.

## Facts (with ids)

- **The system** (couch/agent/squirrel.py, scripts/squirrel.py): frames -> DINOv3 "eyes" -> a token codec (runs/n5/start.pt,
  15x20x64 int8) -> CNN encoder -> RSSM world model; actor (25 stick classes + 7 buttons, 10 Hz, the previous pad held with
  probability 0.75), critic (exact returns, gamma 0.997), progress sense (128-unit head on the world-model state), curiosity
  ensemble (beta 0.01). The actor learns by imagining 15 steps (1.5 s) in the world model plus self-imitation 0.05. About 38M
  parameters. Reward: the change of the 20-s median of the smoothed sense, paid in steps of 0.5; a sensed death writes minus all of
  the life's positive pay minus 1.0 (D032); restarts every 6 game-minutes keep the pay.
- **The judge**: gpt-6.1-terra reviews 8 lives per 2 minutes per arm (half the lives whose sense peaked highest, half random):
  96 frames in time order on 8 sheets, its own milestones (runs/lab/Q3-terra-review/dev/rubric/rubric.json), high effort. It
  returns a place name and a progress number for every frame. The learner keeps 24 anchor frames (32-tick windows) and 64 pairs
  per review (1-point equal band); the pool keeps the newest 200 reviews. The place names are discarded.
- **What worked**: R226 (the painting jump learned), R232 (20-s median payment), R237 (whole-life reviews: course entries 17 ->
  40/48 in an hour). Q4-C1 (R240): course entries before a first death 180/192 vs the frozen copy's 156 (p 0.00015); within
  5,000 of the summit 79 vs 41/192; the shuffled-review control collapsed to 0 course entries (the labels carry the behaviour).
- **Where it stops**: R240 UP - climbs above y 1,600 on the mountain 0/192 in every arm's last four frozen reads; the final policy
  stops at the mountain's foot (about y 1,419). Mid-run (u145915) two frozen lives climbed the spiral path to 2,701 and 2,544, past
  rolling iron balls (the best in the record); not kept. No learned policy has ever fought King Bob-omb or taken a star.
- **Why it stops (measured, runs/lab/Q4-C1/20261030-120852/sheets/)**:
  - paid_check.py: 4 of 1,740 training lives climbed the mountain; their pay median 6.2 vs 8.3 for the 815 that stopped at its
    foot; the sense at a climb's top was at or below the foot (3.65 vs 3.60, 3.21 vs 3.54, 2.10 vs 2.93, 4.90 vs 6.02).
  - Terra ordered both reviewed climbs above the foot (body 24: 31-36 at the foot -> 58 on the path; body 9: -> 43.5).
  - sense_climb.py: even after body 9's climb review sat 70 minutes in the pool, the final sense rated its climb level with the
    foot (2.96 vs 2.98) while whole-life order improved 0.68 -> 0.85. A few dozen frontier labels among ~12,800 cannot move it.
  - Training lives reached the spiral path every hour (closest summit about 2,800 per third) and came within 130 of the Chain
    Chomp's post (frozen play 1,122). The climb happens; it is neither paid nor kept.
- **Human time**: this agent's weights have about 630 game-hours of their own play since 10-28 plus pretraining on about 740 hours
  of stored play from older systems; the project as a whole about 10,800 game-hours, 0 stars. A first-time human takes the first
  Bob-omb Battlefield star in well under an hour.

## How information flows today, and where it is lost (one session's reading - check it)

- Per review Terra produces 96 ratings and 96 place names; the learner uses 64 orderings among 24 frames: most of it is discarded.
- Terra's attention is spread evenly; the frontier got 2 of 701 reviews in C1.
- The sense is trained on a pool where frontier labels are ~0.5 percent; the reward follows the sense, so the optimization
  pressure points to the mountain's foot, not up the path.
- Terra never says what to try next; the actor's exploration at the frontier is the 0.75 hold plus a small curiosity term.
- Credit: imagination covers 1.5 s; the critic's returns cover longer horizons, but nobody has checked whether the value rises
  along a climb or whether a death 26 s after a climb's top (body 24) erases the climb's credit.

## Open questions (answer with measurements, not opinions)

1. Does the world model's state separate "on the spiral path" from "at the mountain's foot"? (linear probe, evaluation-only
   telemetry; held-out lives)
2. Is the sense's failure capacity, representation, sampling share, label noise (body 9's climb was only 1.5-2 points above the
   foot), or the 1-point band?
3. Does the critic's value rise along the 4 climbing lives? Does the death forfeit teach "climbing is dangerous, stay low"?
4. At the foot, what does the actor do: entropy, stick classes, presses; is the 0.75 hold limiting exploration of a narrow path?
5. Which signals actually change the actor's choices (gradient attribution by reward term: progress, death, curiosity, SIL)?
6. What would make the frontier the place where most learning signal is produced, without making the agent brittle?

## Model surgery at every run (a standing rule since D038, AGENTS.md protocol 4; build it once, run it at every first window and end)

- Per layer and head: gradient norm, update/weight ratio, dead and saturated units, activation scale; flag anything idle.
- The sense on fixed probe sets drawn from the agent's own frames: castle, painting room, trench, foot, path, summit if ever seen.
- The critic's value and the paid reward along a few recorded lives that went furthest (the climb lives listed above).
- The actor's distribution at frontier states vs the frozen copy; its change between checkpoints on the same states.
- Credit: correlation of early decisions with later pay (does an action 10-30 s before the payoff get credit?).
- World-model probes of place and height (evaluation only); reconstruction of frontier frames.
- Every number on a looked-at contact sheet before it is believed (AGENTS.md).

## Ideas from this session - hypotheses only, not the plan

The owner agreed with all three; his comments are attached. Test them against alternatives you find yourself (run
scripts/lab.py prior first).

1. **Terra's attention on the frontier**: review the furthest stretch of the furthest lives densely; keep those labels and give them
   a fixed share of each sense batch. Owner: good - the agent should see more frontier play and improve gameplay over time.
   Risk: overfitting a few views.
2. **Terra's words as well as numbers**: teach the agent Terra's place names (EmbeddingGemma 2's text side is the local text
   encoder; its image side was tried as perception on 10-15/16 and was no better than DINOv3). Owner: getting useful information
   out of place names is hard - the agent needs a purpose for it; every signal must improve gameplay.
3. **Terra says what to try next**: a next step per frontier review, recognised by the agent's own senses, paid to the main
   learner. Owner: Terra must know the end goal is to beat the game; prove the signal helps the real-time network. Prior art: R213-
   R218 (separate hindsight hands reached 11-24 percent of goals, never improved; frozen play flat).

This session proposed an offline comparison on C1's 1,408 recorded reviews (sense trained as today, frontier-weighted, with place
words; scored on a held-out climbing life and on whole-life order) before any run. Not built.

## Mistakes this session made (do not repeat)

- Told the owner runs/s4 held nothing current after grepping only code; CLEAN_STORES.json listed 4 stores there and D035 deleted
  58 percent of the stored play the lineage was pretrained on. Grep data lists, cards and JSON too before describing a deletion.
- Q4's first draft counted heights anywhere: 3 of the first 4 crossings were a rock pile and a tree. Look at where a measure fires
  before ratifying it (fixed by D036).
- Four frozen reads of one checkpoint on one seed are identical (reads are deterministic per seed); use several seeds.
- Forecasts at the frontier were too high again (C1 SP 0.12, primary 0/192).

## Practical

- Q4 is open (D034), primary amended (D036): bodies above y 1,600 within 5,000 of the summit plateau; C2 is next per Q4 (one
  judge-side change; its exact content is the owner's call - Q4's text names course-part reviews). One rule change is allowed after
  R240. Score with scripts/q4.py --primary mount; frozen copy runs/lab/Q4-C0-reads/20261030-114148/watch (seeds 9001-9004).
- C1's final states: runs/lab/Q4-C1/20261030-120852/{learn,control}/learner.pt (+ replays, judged/). Not a baseline yet.
- Cost of C1: 3 wall-hours = 584 game-hours (two arms + 56 reads); Codex 34 -> 36 percent (cap 80, D031); cgroup memory peak
  80.8 of 112 GiB (no swap); disk 397 GB free after C1.
- Guard traps: decide text without ; ( ) or $; card values without ": "; the launcher needs a committed trace for learning cards
  and an owner override when the base rate is 0.
- The charter is f90421b48e25 since D038 (cards carry it). D038 used the one rule change allowed after R240: the next rule or
  question change (including C2's content in QUESTION.md) waits for a new row in lab/results.jsonl unless the owner overrides.
