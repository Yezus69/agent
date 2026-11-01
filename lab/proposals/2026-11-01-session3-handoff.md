# Handoff 2026-11-01 08:30 CST: build the full system, then run it

Read first: this file, docs/STATE.md, AGENTS.md, results R252, R294, R301, R308-R314, the FAILED.md entries named below, and
runs/review_2026-10-25/CATALOGUE.md (rows "Planners / MPC / search", "Goal arrival / hindsight", "Learned place metrics").

## The owner's mandate (11-01 07:40 CST, after my honest read of what is missing; his words)

- He agreed with the four gaps below and with their order.
- "we need to scale these numbers to 15 sec or so without forgetting past info and credit assignment flowing all the way back. Also
  we need to scale Imagination too."
- "'drifts 0.7 in an hour' this cannot be good."
- "we need to complete the full system before the next run because you said 'The planning by search part of the design doesn't
  exist in practice'"
- "our agent needs to enjoy winning more than losing." / "We need to maximize the utility of compute we have available to us."
- "a new one with fresh context that will solves ALL of the problems you found in your whats missing section. It shouldn't repeat
  your mistakes. It needs to actually solve the core problems without making the system too complex. We can't have bugs that waste
  time."
- "we are solving a hard open problem, if we crack it, we will contribute something to humanity in positive way. Next session Opus
  5.5 is capable of solving them, i truly believe in its ability to solve problems in novel way."
- Earlier (06:15): "3 days to get one star is unacceptable", "it must have sense of high optimization pressure or urgency to win",
  "we do NOT want to make our agent brittle in any way". These are his targets for pace and drive, not rules he made (charter).
- D047: he stopped L9-run at 2 h 20 min to read what the current system can and cannot do (below).

## What the current system can and cannot do (L8-run + L9-run: 3 h 20 min of training, about 290 body-hours)

Can (evaluation-only telemetry, scripts/l7_signs.py and scripts/stake_counts.py):
- walk from power-on to the course and keep the walk while it learns (frozen 47/48, R312);
- push further into the course from its own pay: frontier reach per course life 0.16 -> 0.31 (L8-run, R313) and 0.24 -> 0.62 in
  L9-run (first 15 vs last 30 minutes, p 5e-23); within 300 units of the Chain Chomp's post per course life 0.06 -> 0.36; seconds per
  body-hour within 1,000 units 5.1 (L8 start) -> 22.9 (L9 end), within 300 units 0.52 -> 3.8 (7x);
- pay nothing for the commute (0 percent); 87 percent of all pay lands on the frontier.

Cannot:
- **do an act it has never done, even beside the target and with both halves in hand.** 0 ground-pound landings within 300 units of
  the post in 290 body-hours, while it lands about 11 ground pounds per body-hour elsewhere on the course and stood on the stake's
  top for about 8 s in total. Terra's notebook names the act (above the stake, Z, three times); the hands never hear it.
- **improve in Terra's eyes:** the median peak rating of reviewed lives 37.3 -> 37.8 over L9 (p 0.35); no new milestone in 3 h 20.
- **widen:** it dropped the mountain (mountain reach 9/268 -> 2/405 course lives); 4 lives above 1,600 in L9.
- **keep the walk while it learns the course (R314):** frozen from power-on, L9's end state reaches the frontier before a first death
  in 104 of 192 lives against the parent's 55 (p 3e-7, all four seeds up), but enters the course before a first death in only 128 of
  192 against 182, and dies 112 times against 39. Replay imitation at 0.2 slowed the forgetting; it did not stop it.

## The four gaps, measured, with the owner's target for each

### 1. The thinker cannot direct the hands (the biggest)

Terra grades whole lives minutes later; the hands learn only from that pay, so a needed act appears only by chance. L9 shows that
more exposure alone does not produce the act (the last handoff's claim "exposure, not the act, limits the gate star" was wrong).
Target: the thinker's current practice target is reached often and fast enough that the first pound comes within hours, then stars.

What failed here before (say what differs before building on any of it):
- Hindsight goals from undirected play, about seven times 09-05 to 10-15 (GCSL, G-GOAL, goal modes n2-n4): goal worth 0.064 nats,
  steering toward the goal 44.4 percent vs 43.6 for a decoy that repeats the previous action; "goals carry little information on
  undirected data" and "no counterfactual data, so no action ranking".
- Learned time-to-goal (Reach, 10-16) as a planner cost: held-out Spearman 0.42-0.71, abandoned.
- 51 hand pad programs plus a planner (09-27/28): screen goals 26.8 vs 8.1 percent, but no pound on the post in about 100 attempts.
- R073: Terra's step grades as credit for 1-s chunk experiments did not open the gate. R202/R203: weighted hindsight on own
  recorded play does make the actor use its goal (instrument only).

What differs now: the play is directed and competent (route held, frontier 0.62 per course life), so own play carries goal
information that babble lacked; the hands own both halves of the act; the thinker has a notebook with fine milestones; the
substrate (DINOv3 tokens, position readable at 38 units) is better than September's. Mechanisms worth weighing:
- (a) the thinker names a target as a remembered moment, or a pair (a place and a pose: the stake's top and a ground-pound landing),
  and the hands are conditioned on it in a fixed space (frozen DINOv3), trained on all own play by hindsight and ranked by a critic
  so they do not just repeat;
- (b) the thinker names a target and a learned similarity sense pays approaching it at once (the place sense works, R179-R181);
- (c) thinker-written practice code as a tool to generate attempts (D005/D009): it counts only once the network does it with the
  code off, and every result reports code on and off.
Gate first, offline on L8/L9's stored play: does the target change the chosen action and raise target-reaching against a shuffled
target? Only then live.

### 2. No working search; the world model's reach is about a second

R252: predicted outcomes depend on the chosen action at 0.5 s (height +8.4 percent) and almost not at 1.5 s (+0.2); imagination's
preference for the real choice does not predict real progress (rank at most 0.05). L8-run's surgery: imagination's horizon is 15
ticks, its outcome head does not rise before positive payments, so imagination cannot credit the decisions that led to them; the
imagined share of the actor's learning is about 0.1 percent. motor.py has a planner; the squirrel loop does not use one.
Owner's target: about 15 s of prediction and credit without forgetting; imagination scaled; search in the loop.
- 150 steps of rollout at 10 Hz compound error. Long reach by bootstrapping (a value or temporal distance learned by TD, discount
  about 0.993 = 15 s) plus search over remembered waypoints for the long range, and short rollouts (1-2 s, where the model is good)
  for the act, is one way. Distil the search into the policy so the pad stays at 10 Hz (H5).
- Acceptance before the run: the R252 instrument shows the action mattering at the horizon the planner uses; planner on beats
  planner off on frozen target-reaching; search or imagination carries a large share of the actor's learning and removing it costs
  play.

### 3. The world model's state drifts under everything that reads it

R311 (scripts/drift.py): on fixed windows the actor's choices change by KL 0.74 in an hour, 0.72 of it from the state. Replay
imitation (`--bc 0.2`) re-fits the actor (R312) but anchors it, which slows learning. L9 over 140 minutes against its parent
(runs/lab/L9-run/20261101-053858/drift.log): the state alone moves choices by KL 0.71-1.14 on fixed windows in every zone; the
actor's re-fit cancels most of it on the commute (total 0.42) while the course zones change 0.61-1.18. The model keeps moving
under the actor at about 0.3-0.5 per hour; the actor chases it.
Target: inputs that do not move when the model trains (a fixed space such as the frozen encoder's, or a slow copy), measured with
drift.py: total behaviour change on fixed windows small without an anchor term, while play improves.

### 4. The agent does not enjoy winning

L9's pay: 255.6 in all, 243 of it Terra's relabels (minutes late), 12.5 live; a frontier record pays about +0.5, a death -0.5, a coin
+0.1; the star's +20 never fired. R294: pain does not improve play.
Owner's target: winning felt far more than losing, urgency, never brittle.
- Every reached target pays at once and large; a new notebook milestone, confirmed by Terra, pays far more than any loss; a small cost
  of time; successes replayed far more than failures; a death costs time, not fear.
- Ask the charter's question of every constant: with 100x compute, does it improve by itself? Nothing may name a game, place or star
  (H6); Terra's own milestones from its own play are the agent's.

### 5. Compute (the owner: use all of it)

Learner 5.0 updates/s on GPU0 (12.2 of the 16 replays per new step asked); GPU1 idle for the whole session; GPU2 runs 32 games and
the player at 54-78 percent (820-880 env steps/s). Target: both 4090s busy on learning, the replay ratio met, more games only if the
learner keeps up. Splitting by role (world model on one 4090, actor, critic, target model and search on the other) avoids
data-parallel sync; measure throughput only when nothing else runs.

## How to build it without wasting time

- Simple: delete before adding. The driver scripts/squirrel.py has 120 switches and 1,510 lines, the learner 1,437, mostly from
  earlier systems; build the new loop as one clean path. Keep the fleet and adapter, DINOv3, the HUD reader, Terra and its notebook, the replay store and the lab protocol.
- Prior art first for each part (`scripts/lab.py prior goal hindsight`, `planner search`, `time-to-goal reach`, `horizon
  imagination`), and say in the card what differs.
- Offline gates on stored SM64 play for each part (toys are not allowed, D028): L8-run and L9-run hold 290 body-hours with replay,
  telemetry for scoring, Terra's reviews and judged pairs.
- Tests from the falsifier: each must fail when a known bug is injected (off-by-one in time, a shortcut to the present, a mask on
  the decisive action, a sign flip, a slow copy compared with itself, warm-up rows counted by a meter).
- Then the whole system: a trace of one example end to end, a 15-minute run with first-window checks and model surgery and a
  contact sheet someone looked at, a 1-hour sign of life, then 3 hours. End a run early and cleanly with `touch <arm>/STOP` (the card's
  surgery and reads still run).
- One builder, one reviewer who runs the integration path.

## Mistakes of the last two sessions

- A trust region on the actor while the world model drifts made behaviour drift worse (R311).
- Watchdog meters counted warm-up rows and stopped a healthy arm (L7-run); count only rows where the term acts.
- `pgrep -f` in a wait loop matches itself; wait on files.
- A test compared a slow copy with itself and passed vacuously.
- Review frames ignored short lives; the zoom picked the commute; both were caught only by tracing.
- I read "exposure limits the act" from 190 body-hours; L9 raised exposure 7x and the act still never came.
- A frozen read pointed at an empty path and scored an untrained network (L7-run's plain30).
- I added anchors (trust region, then replay imitation) to stop forgetting; each fix traded learning speed for stability.

## Budget and state

- Codex meter 67 of the 80 cap at 06:15 (D031) until 11-04 19:11; the owner has two banked full resets and says tokens are not the
  issue, but the system must deserve the spend.
- L9-run: runs/lab/L9-run/20261101-053858 (front/, watch*/, surgery/, drift.log). Score:
  `scripts/l7_signs.py runs/lab/L9-run/20261101-053858 --frozen final_s9001 --plain none --l8 1`; the parent's seed-9001 read is in
  L8-run's watch; pool seeds 9002-9004 from watch_s900x.
