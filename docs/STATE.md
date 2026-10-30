# State (core, 2026-10-29 21:20): plan of record = one learner, one reward (D031); nothing running

- Nothing running. The next session executes lab/proposals/2026-10-29-one-learner.md ("Execution brief", in order): capture
  own frames, rebuild R177's learner and delete the add-ons, score gpt-6.1-terra as a progress judge against fixed bars, and
  build only if it passes. The owner's decisions are made (D031); do not re-plan or re-ask them.
- R218 VN (Q3-chooser4): the thinker picked a course moment on every pick still scorable (23/23) and doubled course entries per
  painting-room visit in training (3.1 vs 1.5 percent), but frozen reads did not move (last four 2 vs 4 of 192, bar 12). The
  hands reached 11-24 percent of the goals they were sent to and did not improve during the run, while their loss fell.
- No course life has come within 600 units of the Chain Chomp's post (closest 1,122, at ground level below its lawn; course
  lives mostly end at the 6-minute restart, not in death).
- Owner's Codex go-ahead 10-29: "Yes you may spend more than 2% of codex or even more if needed"; the meter stayed at 29 percent
  after about 140 thinker calls.

Read AGENTS.md and lab/QUESTION.md first. Q3 remains proposed; everything below is a C0 instrument, not a B1 pass.
No learned policy has taken a star. No checkpoint is promoted. All evidence and learned state remain.

## What the system is now (the owner asked, 10-29 evening)

- Habit (R177's actor) and world model: frozen since 10-29 morning (R208, R211); the habit plays 85-95 percent of ticks and
  cannot improve.
- Hands (Squirrel.hands): the only learning network; trained by hindsight only (every decision relabelled with where the same
  life was 0.1-4.8 s later) - no credit for reaching the goal it was sent to, no penalty for failing; no measured improvement in
  goal reaching in R213 or R218.
- Practice engine (couch/agent/practice.py): goal memory of about the last 47 minutes of own play (90k moments, a ring),
  goals at rare views, routes of earlier lives by view-matched waypoints; arrival pays are written but nothing that acts reads them.
- Thinker chooser (--chooser 1): every 60 s gpt-6.1-terra sees the 1,615-word brief and a sheet (4 usual places, 12 rare own
  moments, 256x192, saved per call) and picks one; the engine favours goals like it. It supplies direction (R218), nothing turns
  that into better execution. Score picks only where the memory slot is older than the pick (the ring turns over in ~30 min).
- --practice-wander (R214 VN): keep off.
- Nothing learns a precise act on an object (the post, the boss). Star odds of this stack, fully trained: under 1 percent.

## The evening's verdicts (R214-R218)

- R214 VN: a Levy walk at frontier rests cut training course supply (1.3 vs 3.2 percent per painting-room visit).
- On R213's memory, three rarity rules the agent could compute itself (view, goal, future yield) all send castle bodies back to
  rare grounds spots a third of the time or more: outdoor views always look new; rarity cannot pick the painting.
- R215 NR: 15-minute lives reverted (R214's 15-minute control read 4/528 from minute 30 vs R213's 18/528).
- R216 BR, R217 BR: the chooser sheet was mostly grounds at 128x96 and showed red and blue swapped since it was built (frames
  are RGB; the sheet flipped them before the Codex client flipped again); fixed, with a red-frame plumbing check.
- R218 VN: above.

## Next

Plan of record (owner decisions D031): lab/proposals/2026-10-29-one-learner.md - follow its "Execution brief" in order - delete the add-ons, rebuild R177's learner
from commit aad2d05e (23 later commits changed the learner and driver), and replace the farmed new-scene reward with a progress
sense trained on gpt-6.1-terra's pairwise judgements of the agent's own frames. Step 1 (a ceiling test of Terra's in-course
progress judgement on recorded own frames, bars fixed in the proposal) decides; nothing is built if it fails.
Evaluation-only tools: scripts/supply.py (training course entries, painting approach), scripts/reads.py (frozen reads per
checkpoint with training minute).

## Retained states

- Best baseline R177: runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt (squirrel_practice_castle).
- 10-29 runs (weights, replays, goal memories, telemetry, thinker sheets): runs/lab/Q3-practice*/, Q3-wander/, Q3-chooser*/.
