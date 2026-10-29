# State (core, 2026-10-29 17:45): the frontier needs direction (R213, R214); the thinker chooses practice goals - Q3-chooser2 running

- Running: Q3-chooser2 (launched 17:35, runs/lab/Q3-chooser2/20261029-173518): R213's system plus the thinker (gpt-6.1-terra,
  medium) picking one of the agent's 12 rarest remembered moments every 60 s; the engine favours routes to it, also where the gate
  is shut; control = rarity alone. Training ends about 19:17, reads by 19:35. Read with
  `scripts/reads.py <run>/watch.log --arms learn=<run>/learn,twin=<run>/twin` and `scripts/supply.py <run>/learn <run>/twin`.
- Owner's Codex go-ahead 10-29: "Yes you may spend more than 2% of codex or even more if needed" (meter 29 percent at 17:00).

Read AGENTS.md and lab/QUESTION.md first. Q3 remains proposed; everything below is a C0 instrument, not a B1 pass.
No learned policy has taken a star. No checkpoint is promoted. All evidence and learned state remain.

## The system (docs/PRACTICE.md explains it; all flags off by default)

- Habit: R177's world model and actor, both frozen (--wm-freeze 1 --actor-wait 1000000000), act whenever no goal is set.
- Hands: a separate goal-conditioned copy of the actor (Squirrel.hands), trained only by weighted hindsight on fresh decisions
  (--hs 1.0 --hands-pre 3000, no reward); it acts only while a goal is set.
- Practice engine (couch/agent/practice.py, --practice 1 --practice-gate 0.1): goal memory of the lineage's own play (90k
  moments, a ring of about the last 47 minutes), goals only where few distinct lives have been (2048 view clusters), the route of
  an earlier life followed by view-matched waypoints, arrival self-checked; frozen reads carry a frozen copy of the memory.
- Thinker goal chooser (--chooser 1): one real call through the exact path answered in 9 s for 12.8k tokens (10-29 17:00).
- --practice-wander (R214, VN): Levy-walk exploration at frontier rests, training only. Keep off.

## What the evening measured (R214, R215; evaluation-only telemetry: scripts/supply.py, scripts/reads.py)

- In R213 the habit acted on 90-97 percent of ticks (practice share_goal 0.03-0.11); every rest at the frontier handed back to it.
- Course supply in training: R213 17 entries from 870 painting-room visits; only 10.7 percent of visits came within 400 u of the
  painting, about one in five of those entered. Getting to the painting is the bottleneck, not the jump.
- R214 VN: wandering at the frontier (random stick directions, heavy-tailed spans) cut training supply to 1.3 percent per visit
  (control 3.2) and near-painting visits to 5.9 percent (control 8.6); frozen reads 11 vs 4 of 528 from minute 30 (p 0.058),
  last four 3/192 each. Undirected exploration carries the body back out of the room.
- On R213's memory: course views are rare (3 distinct lives per cluster vs room 21, castle 34), but the gate shuts 85 percent of
  painting-room views; from 13 percent of those a course moment is among the futures of matching memories. Three rarity rules
  the agent could compute itself (view, goal, future yield) all send castle bodies back to rare grounds spots a third of the time
  or more: outdoor views always look new to a view memory. Rarity alone cannot pick the painting.
- 15-minute lives (R214's control) read 4/528 from minute 30 against R213's 18/528 with 6-minute lives (different seeds); keep 6.

## Verdicts of 10-29 morning (R200-R213)

- Depth drive: direction-blind, mostly a clock (R200, R201, R204). Hindsight hands: 0.64 nats of goal information (R203).
- Practice everywhere teaches the moat (R205-R207); a shared actor let hindsight cost the commute (R208); early stop (R209); gate
  too loose (R210); a frozen actor on a training world model drifts (R211, R212); R213 VN: commute kept, BoB 7/192 (bar 12).

## Next (in order)

1. Read Q3-chooser2. If the thinker's picks raise course entries: unfreeze the world model with the habit reading a frozen copy,
   so the model learns BoB; inside BoB the star-select name ("on the summit") goes through the same chooser.
2. If it fails with the course among the picks: the hands cannot follow routes into the course from where the habit leaves bodies
   (route success 0.2-0.6 per goal) - measure arrival by goal distance before building anything.
3. Without a prior, the only general fix for direction is a place sense that is the same from every camera angle (R193); it is
   a research build, not a card.

## Retained states

- Best baseline R177: runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt (squirrel_practice_castle).
- 10-29 runs (weights, replays, goal memories, telemetry): runs/lab/Q3-practice*/, Q3-wander/, Q3-chooser*/.
