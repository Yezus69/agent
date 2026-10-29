# State (core, 2026-10-29 10:50): frontier practice keeps the commute (R213); the painting jump needs direction; nothing running

- Nothing running. Next card written and checked, not launched: Q3-chooser (the thinker picks which of the agent's own rarest
  remembered moments to practise, from thumbnails and the brief; it never scores; codex_budget_pct 2, meter 29 percent of the
  week on 10-29 09:25). Launch with `~/venvs/gpu/bin/python scripts/lab.py launch Q3-chooser` once the owner approves the spend.

Read AGENTS.md and lab/QUESTION.md first. Q3 remains proposed; everything below is a C0 instrument, not a B1 pass.
No learned policy has taken a star. No checkpoint is promoted. All evidence and learned state remain.

## The system (docs/PRACTICE.md explains it; all flags off by default)

- Habit: R177's world model and actor, both frozen (--wm-freeze 1 --actor-wait 1000000000), act whenever no goal is set.
- Hands: a separate goal-conditioned copy of the actor (Squirrel.hands), trained only by weighted hindsight on fresh decisions
  (--hs 1.0 --hands-pre 3000, no reward); it acts only while a goal is set.
- Practice engine (couch/agent/practice.py, --practice 1 --practice-gate 0.1): goal memory of the lineage's own play (90k
  moments, primed from the loaded replay), goals only where few distinct lives have been (2048 view clusters), the route of an
  earlier life followed by view-matched waypoints, arrival self-checked; frozen reads carry a frozen copy of the memory.
- Thinker goal chooser (--chooser 1): built and plumbing-checked with a fake thinker; never run on Codex.

## Verdicts of 10-29 (R200-R213, details in lab/results.jsonl)

- Depth drive: direction-blind and mostly a clock (R200, R201, R204). Hindsight hands: 0.64 nats of goal information (R203).
- Practice everywhere teaches the moat (R205-R207); a shared actor network let hindsight cost the commute (R208); early stop of a
  working run (R209); gate too loose (R210); a frozen actor on a training world model drifts (R211, R212).
- R213 VN (Q3-practice6, 100 min): commute kept in every read (castle 37-43 of 48, deaths 0-6); BoB 7 of 192 over the last four
  checkpoints (bar 12) against 6 for shuffled-goal hands; entries rose over the run (2 in the first 6 reads, 18 in the last 9).
- Measured limit: from painting-room views the course is among goal candidates in 1-3 percent of cases (almost no life jumped
  in), and no rarity rule picks it above 2 percent; 28 of 32 bodies in the room never cross to the painting.

## Next (in order)

1. Q3-chooser (needs the owner's Codex go-ahead): direction from the manual for the jump the memory lacks.
2. If it works: unfreeze the world model with the habit reading a frozen copy, so the model keeps learning BoB.
3. Inside BoB: the star-select name ("on the summit") through the same chooser; boss and post skills through the same hands.

## Retained states

- Best baseline R177: runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt (squirrel_practice_castle).
- Today's runs (weights, replays, goal memories): runs/lab/Q3-practice*/; hindsight actor runs/lab/Q3-hands-wgcsl2/.
