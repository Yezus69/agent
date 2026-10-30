---
id: Q4
rung: B1
status: open
opened: 2026-10-30 (ratified D034 on the owner's "ratify Q4"; D033 replaced Q3, proposed since 10-26 and never ratified)
closes_by: 2026-11-06; build none (the system exists), C0 about half a day, C1 about 4 hours
---

# Q4: Paid by its thinker's reviews of its own whole lives, does the agent keep getting further toward the star as its own play grows - past where it now stops - without losing what it has?

**The question.** The system that produced R237 (fixed below), continued from R237's final state. As its own play grows, does
its frozen play from power-on climb further up Bob-omb Battlefield's mountain before a first death - beside a frozen copy of R237
and a shuffled-review control - while its course entries and castle reach hold?

## Why this question now

- **R237 (SP):** with gpt-6.1-terra reviewing whole lives as the judge, frozen course entries before a first death over the last four
  reads were 130/192 (26, 31, 33, 40 of 48) against 78/192 with the two-moment judge, p < 1e-6, from the same starting state; the
  best frozen play in the record (17 before 10-30).
- **Where it stops:** every course life stalls by the barred gate. In R237's last read (40 of 48 in the course) the highest point
  after landing was median 681, at most 1,523; no life above 1,600; the summit plateau is at 4,193. The next step on the way to the
  star is the climb - Terra's own milestone 6, "climbing the mountain".
- **The recipe is general:** a strong model reviews whole lives of the agent's own play in time order, same-life pairs train a
  progress sense, the learner is paid by the sense's change. Nothing in the code names the game; the brief and the thinker's own
  milestones are the only game text. This question tests whether it keeps extending the frontier; the next one (B4) whether it
  carries to a second game.
- **Prior art:** R007 (10-04, whole-episode reviews by Sol paid the castle door, 263/1,401 vs 5/1,164 shuffled; ruled back then,
  allowed since D031); R226-R237 (10-29/30).

## The system under test (fixed; a card may change one part, keeping this as its frozen parent)

- **Learner:** R177's lineage (couch/agent/squirrel.py): world model and actor-critic from own play, exact-return critic,
  self-imitation 0.05, presses held at 0.75, plan 1, ratio 16, game restarts every 6 game-minutes (H4: no restores, no placement).
- **Reward:** the change of the 20-s median of the smoothed progress sense, paid up and down in steps of 0.5 (--ps-median 200); a
  sensed death writes minus the life's positive paid progress minus 1.0 (D032).
- **Sense:** a 128-unit head on the world model's state, Bradley-Terry with ties on judged pairs (one update per 4 learner updates).
- **Judge (the thinker):** gpt-6.1-terra reviews lives that just ended - 8 per round every 120 s, half those whose smoothed sense
  peaked highest and half at random (no telemetry) - each as 96 frames in time order on 4 x 3 sheets with the brief, the star name
  from the agent's own select screen and its own milestones (runs/lab/Q3-terra-review/dev/rubric/rubric.json), reviewer
  instructions, high effort, the finer wording; 64 same-life pairs among 24 anchor frames, 1-point equal band; the pool keeps the
  newest 200 reviews in memory. Labels never compare two reviews (R233).
- **Parent:** q4_parent in lab/baselines.json = R237's final checkpoint (runs/lab/Q3-review2/20261030-095014/rev/learner.pt), with
  its replay and judged pairs. The exact command is lab/cards/Q3-review2.md's rev arm.

## The primary and the evaluator (telemetry for evaluation only, H1)

- Frozen lock-step reads from power-on: 48 bodies x 6 game-minutes, seed 9001, plan 1, presses held at 0.75 (as R226-R237).
- **Primary (amended D036 after R238):** bodies whose highest point within 5,000 of the summit plateau (3702, 4193, -3956), after
  the landing (first course frame at y <= 50) and before a first death, reaches y >= 1,600 - of 48 per read (scripts/ladder.py
  `mount`, watch rows `mount_1600_before_death`). The frozen copy: 0 of 192, its highest point on the mountain 1,531 (R238). As
  ratified the primary counted any point in the course; of 4 crossings of 1,600 in 680 landed lives (R232, R237, R238) 3 were off
  the route - a jump on the grey rock pile 8,937 from the summit, a tree 10,478 away - and 1 on the mountain's spiral path (2,094,
  2,941 from the summit). Above 1,600 anywhere is reported beside it (the frozen copy 2 of 192).
- Beside it: closest 3-D approach to the summit plateau (3702, 4193, -3956) per body in the course (R237: median 5,764; 12 of 48
  within 5,000), course entries, castle and painting-room reach, deaths, closest to the Chain Chomp's post; training-time depth
  per course visit (scripts/keeps.py --depth 1); contact sheets looked at before any number is believed.
- **No regression (the owner, 10-30: "we cannot regress from here"):** course entries and castle reach before a first death, last
  four reads pooled, not below the frozen copy's at one-sided Fisher p < 0.05. A system replaces q4_parent only by passing these
  lines and improving the primary; q4_parent's weights, replay and judged pairs are never modified (protocol 7).

## Arms (every card)

- **learn:** the system above, continued from q4_parent.
- **control:** identical, the judge's labels permuted within each review (--judged-shuffle 1); its thinker sees the true lives; the
  same update counts.
- **frozen:** q4_parent, read before C1 on seeds 9001-9004 (R238: reads are deterministic per checkpoint and seed, so one seed read
  four times would be one read counted four times) - 192 distinct lives, the regression line: course 156, castle 159 of 192.

## Steps (each a card)

- **C0 (instruments, no rung):** (a) the frozen reads' depth measure added to the evaluator (per-body highest point after landing
  and closest summit approach; the watcher's current "climb" counts the entry drop) and checked on R237's reads with a looked-at
  sheet; (b) four frozen reads of q4_parent on seeds 9001-9004; (c) a 10-minute trace of the exact C1 command, both arms. (a) and
  (b): R238.
- **C1 (learning):** learn vs control from q4_parent for 3 hours (about 160 body-h per arm), frozen reads of both every 5 minutes,
  first window at 10 minutes (learners and senses update; the judge answers with no tool items; memory bounded).
- **C2 (only if C1's primary stays flat while course entries hold):** one judge-side change - review the course part of each life
  (from the course entry to the life's end) instead of the whole life, so the labels resolve the trench, the ramp and the climb;
  its own card, C1's learn arm as the frozen parent.

## Exit test (B1)

Passed when, on C1's last four frozen reads pooled (192 bodies per arm): learn's primary is at least 8 and exceeds both the frozen
copy's and the control's at one-sided Fisher p < 0.05; its per-read primary has a positive slope over the run (bootstrap over
bodies, 90 percent interval above 0); and the no-regression lines hold. VN if the instruments are sound and learn does not beat the
control; UP if the primary stays at 0 in every arm (then C2).

## Not solved here

- The king (grab from behind and throw - precise, timed acts; B0's question) and the star itself.
- Comparing ratings across reviews (R233: in-course across lives 0.758) - labels stay inside one review.
- A second game (B4): the same code on ViZDoom with a Doom brief - the next question after this one.

## The Codex budget

R237's 225 reviews in 60 minutes moved the weekly meter under 1 point; C1's two arms for 3 hours about 4-6 points. Cap 80 (D031);
34 at drafting.
