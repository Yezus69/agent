# State (core, 2026-10-31 night): START HERE - this file, lab/proposals/2026-10-31-practice-engine.md, then Q4

- **Now: the frontier's identity is uncertain, and only the thinker's prospective words name a route the agent has never taken.**
  The 10-31 night session (owner: "significantly improve ... solve the core problem") read the whole record (seven readers),
  ran four designs past two adversarial judges and four offline checks, built the practice engine and ran its first live
  instrument (Q4-P1-supply). Findings, nulls first:
  - **R253:** credit regressed on executed pads in closed-loop play is causal at 1 s (the actor's random draw; what --pawr uses)
    and the policy's reaction at 5-15 s - longer segments need a randomized contrast at the same states.
  - **R254:** the white slope is not a technique gap the habit could close. 1.66 percent of 5,468 slope attempts reach the path
    start or y 900 and all slide back within seconds; 44 of C1's 61 path entries were a Bob-omb pushing Mario, and so was the one
    real climb (body 24, review v001_02_b24: carried up the slope at about 100 u/tick, then walked the brown trail to y 2,264).
    The sense peaks at the grassy edge by the Chain Chomp (4.15) over the path start (3.33).
  - **R255:** the world model recognises Terra's place words (top-1 0.823); Terra chose a frontier itself from its own places and
    the agent's statistics (lift landing + lower white slope); a detector trained on that choice alone is H6-clean (AUC 0.995).
  - **The lift is the hillside again:** Terra's lift / seesaw / tilting bridge (x 1,742, z 4,400-4,900) leads to the upper field
    and east onto grassy slopes that stop about 700 units below the trail.
  - **Asked from the agent's own frames** (runs/lab/Q4-practice-prep/coach.json), Terra says the summit is reached by the brown
    winding trail "past the Chain Chomp area, up the grassy rise and across the tilting wooden bridge", the pale slope being "a
    steep shortcut". No recorded life has taken that route; it is the thinker's hypothesis.
  - **R256 VN (Q4-P1-supply, instrument):** randomized practice of generic motor families (commit, follow, runup, hop) at
    Terra's frontier, tuned by CEM on the sense's 5-s record against same-state habit segments, habit frozen, 84 body-h per arm.
    From slope starts: path entries 35/6,418 vs 27/6,382 (p 0.19), stays of 3 s 2 vs 7; the only real effect (+56 peak height
    in 5 s) is jump apexes and hops onto the ravine lift toward the upper field. Tuning on the sense added nothing over
    outcome-blind parameters: practice scored by the sense the habit was trained on cannot beat that habit.
- **Next (proposal 2026-10-31-practice-engine.md):** the direction channel first - Terra's reviews add "next" per frame (where to
  head), a planner head learns it at 10 Hz, practice is scored by arrival at the thinker's next place (the place readout), and
  winning segments are distilled into a zero-initialised residual on the frozen habit with a KL leash (learning card Q4-P2 needs
  the owner's override of Q4's one-part rule). Thinker-written programs are the generator for King Bob-omb.
- **Code (core):** couch/agent/practice.py (CEM, families, coin, outcomes); scripts/squirrel.py (--drill flags, Elig detector,
  frozen mode keeps the sense); scripts/drill_report.py (evaluation only). Off by default. The frontier engine and --pawr
  (R250-R252) are built and traced, never run for learning; Q4-F1 waits.
- Codex meter 43 percent (cap 80, D031). Disk about 260 GB free; a two-arm hour writes 60-130 GB.

## Before (10-30)

- R240 UP (Q4-C1): 3 h from q4_parent - 0/192 climbs in every arm; course 180 vs 156/192 (p 0.00015); the shuffled control lost
  the walk. Mid-run u145915 climbed to 2,701 and 2,544, not kept. R250 named the white slope the frontier (now revised, R254).
- R237 SP: Terra reviewing whole lives - frozen course entries 130/192 vs 78/192; its final state is q4_parent.
- How to use Terra (owner, 10-30; R233): a WHOLE LIFE in time order (96 frames, 4 x 3 sheets), its own milestones, reviewer
  instructions, high effort; compare ratings only inside one review. Strict JSON schemas only (free-form objects fail silently).
- R232 SP: 20-s median pay with death cost 1.0. R226 PP: the sense-paid learner learned the painting jump.
- D035 deleted 4 of the 13 clean stores. No learned policy has taken a star. Evidence deleted only on owner orders.

## What the system is

- One learner (R177's world model + actor-critic, couch/agent/squirrel.py; driver scripts/squirrel.py), one reward: the change of
  the 20-s median of a progress sense trained on Terra's whole-life reviews; a sensed death costs; restarts every 6 game-minutes.
  Self-imitation is 91-94 percent of the actor's update; imagination 6-8 percent and wrong-signed at the frontier.
- Practice engine (off by default): --drill 1 --drill-elig runs/lab/Q4-practice-prep/elig.npz.
- Evaluation-only tools: scripts/frontier.py, drill_report.py, q4.py, ladder.py, keeps.py, surgery.py; runs/lab/Q4-diag/pack.

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (C1 final, R241), squirrel_practice_castle (R177); all in lab/baselines.json.
- C1: runs/lab/Q4-C1/20261030-120852/{learn,control}. P1: runs/lab/Q4-P1-supply/20261031-010911/{tuned,blind}.
- Practice prep and provenance: runs/lab/Q4-practice-prep (detector, Terra's frontier and coaching answers, check reports A1-A4).
