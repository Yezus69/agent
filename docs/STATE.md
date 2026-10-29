# State (core, 2026-10-29 09:30): frontier practice with a stable habit (Q3-practice6) is live; the painting jump is the limit

- Running since 08:59: Q3-practice6, 100 live minutes (learn cuda:0, control cuda:1, frozen reads cuda:2). Read with
  `~/venvs/gpu/bin/python <scratchpad>/verdict4.py runs/lab/Q3-practice6/20261029-085922/watch/watch.jsonl` and practice-time
  entries with `<scratchpad>/practice_rate.py <arm dir>`. Graceful stop: touch <arm>/STOP (saves the replay).
- Falsifier: frozen BoB entries before a first death, last four checkpoints pooled, below 12 of 192 (start 0 of 48 without camera
  buttons); castle below 4 x start - 20; deaths up. Its stop rule allows no early stop for frozen-read numbers.

Read AGENTS.md and lab/QUESTION.md first. Q3 remains proposed; everything below is a C0 instrument, not a B1 pass.
No learned policy has taken a star. No checkpoint is promoted. All evidence and learned state remain.

## The system under test (docs/PRACTICE.md explains it)

- Habit: R177's world model and actor, both frozen, act whenever no goal is set (the commute to the castle and the painting room).
- Hands: a separate goal-conditioned copy of the actor, trained only by weighted hindsight on every fresh decision (no reward).
- Practice engine (couch/agent/practice.py): goal memory of the lineage's own play (90k moments), goals only where few distinct
  lives have been (gate at the 10th percentile of distinct lives per view cluster), routes of earlier lives followed by
  view-matched waypoints, arrival checked by the agent itself. Control: hands trained on shuffled goals.
- First reads: castle 38-40, painting room 29-31, BoB 0-1 of 48, deaths 0-1 (start 37/27/0, 7 deaths). Commute kept for the
  first time today; the painting jump not yet learned (practice-time BoB entries 0-1 per 5-min window in both arms).

## Verdicts of 10-29 (R200-R212, details in lab/results.jsonl)

- Depth drive: direction-blind and mostly a clock (R200, R201); never launched (R204).
- Hindsight hands: 0.64 nats of goal information on fresh decisions (R203).
- Practice everywhere teaches the moat (R205-R207). One shared actor network let hindsight cost the commute (R208). Frontier
  practice showed first signs (painting room 32, BoB 4 of 48 at one checkpoint) before an early stop (R209). Gate too loose (R210).
- A frozen actor on a training world model drifts (R211, R212): freeze the world model with the habit.
- Measured limit (practice6's memory): from painting-room views the course is among the goal candidates in only 1-3 percent of
  cases (few lives ever jumped in), and no rarity rule (fine or coarse clusters, a dissimilarity bonus) picks it more than 2 percent
  of the time. The memory cannot make the agent practise a jump it has almost never made.

## Next (owner's decision on the thinker and its Codex cap; meter 29 percent of the week on 10-29 09:25)

- Thinker as goal chooser: every few minutes it sees thumbnails of the agent's own frontier moments and the brief ("jump into a
  painting to enter its world") and picks which one to practise; the hands and the engine do the rest; it never scores outcomes.
- Squirrel-only alternative: object-directed exploration (approach and jump at the most salient object in view) to raise the
  painting-jump discovery rate without language.

## Retained states

- Best baseline R177: runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt (squirrel_practice_castle).
- Today's runs (weights, replays, goal memories): runs/lab/Q3-practice*/; hindsight actor runs/lab/Q3-hands-wgcsl2/.
