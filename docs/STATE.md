# State (core, 2026-10-31 02:40): START HERE - this file, then lab/cards/Q4-C2.md and lab/proposals/2026-10-30-C2-frontier-labels.md

- **Now: the agent is paid most for parking on the dead end (R259).** In C1 every hillside life netted +8.2 (783 lives, none died),
  trail-start lives +6.0 (58; 17 percent died and the death rule took their pay), the one real climb -1.0 (it earned 8.4, died on
  the trail, the rule took back 9.4). Terra rated that climb the best life in the course (58.8 vs hillside 38.4) and, inside a
  life, its ratings rise up the trail (35.5 at the barred gate -> 47.5 on the mountain path); levels drift across reviews, so only
  within-life rises carry it, and course-part reviews do not separate a brief trail-start touch from the hillside (R260).
  **Run on the owner's go (R261 trace, R262 one hour, Q4-pay):** that pay rule alone - Terra's within-life rises, records, a death
  -1.0 without forfeit - moved the frozen agent off the hillside in an hour (course time there 0.126 vs control 0.189, frozen
  0.215; interval excludes 0) but not onto the trail (trail start 12/192 = frozen 12, control 7; no trend); deaths rose (36 vs 23);
  learn's frozen reads climbed the spiral trail twice mid-run (2,795 and 2,864; control and frozen 0), not in the last four. The
  hour's one training climb was paid most (8.3 -> 10.3), but climbs are 1 in 614 lives, so self-imitation (0.93 of the actor's
  update) barely sees them. Recorded UP only for 51.4 of 52 body-hours; the frozen sample was complete. Next link: make a rare
  climb count in learning (F1's frontier memory, choosing lives by within-life rise because levels drift, R260) - for the owner.
  Owner 10-31: the body plays in real time, the language model never makes actions; no long run without small-scale proof;
  no pointer revival (R085 is the record of Terra steering a body); R257 was a thin probe.
- **The C2 case (queued).** The frontier is rare climbs that the thinker rates highest and the agent's own sense
  ranks below the safe hillside: Terra trail 49 / mountain 50 vs hillside 37 / white slope 35; the final sense 2.7 / 2.6 vs 3.4 /
  3.0 (review anchors, telemetry for evaluation only; the same as the C2 proposal's 10-30 diagnosis). Learning paid by that sense has
  no reason to keep a climb. The alternatives failed tonight:
  - **R256** generic practice adds no supply: no family or parameter range beat the habit (path 0.52 vs 0.43 percent pooled; the
    run-up family 3 of 131 is the only weak lead).
  - **R257 (scoped down 10-31 morning)** place-name "next" labels from whole-life sheets (one 256x192 tile per 3.75 s, merged
    through a 49-place name table, scored on a region rule that lumped the upper field with the dead end) did not form a usable
    channel. A thin probe of a different label - it does not test whether Terra can steer (the R228 mistake again).
  - **R258** the one checkpoint that climbed (u145915, 2 of 48) does not hold it: 0 of 192 on new seeds, neighbours 0. Both climbs
    were its own running (body 6 ran up the white slope in the walking state at 105 u/tick, full health; body 12 walked a ramp from
    the trench) - real climbs are rare events of this play, 2 in 1,632 frozen C1 lives, and Terra rates them highest when it sees them.
- **Earlier the same night** (owner: "significantly improve ... solve the core problem"): seven readers, four designs, two judges,
  four offline checks, the practice engine built and its instrument run. Findings, nulls first:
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
- **Dropped tonight:** the place-name direction channel as built (G2/G3 not built); steering by Terra's points is open (R085). The practice engine stays in the tree,
  off by default, as a supply tool if a later card needs one (the run-up lead).
- **After C2:** if it moves climbs but lives still park on the hillside, the next lever is the reward rule - the death forfeit
  makes a dangerous frontier expensive to try (C2 proposal, point 9) - then F1's relabel/memory and the 10-31 handoff's holes.
- **Code (core):** couch/agent/practice.py; scripts/squirrel.py --drill/--drill-elig; scripts/drill_report.py (evaluation only);
  couch/agent/judge.py REVIEW_NEXT / review_prompt(ahead=True) (off by default). The frontier engine and --pawr (R250-R252) are
  built and traced, never run for learning; Q4-F1 waits. G1 tools: runs/lab/Q4-direction (g1.py, g1_score.py, g2.py unrun).
- Codex meter 43 percent (cap 80, D031). Disk 256 GB free; a two-arm hour writes 60-130 GB.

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
