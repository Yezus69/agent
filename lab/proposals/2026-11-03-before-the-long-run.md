# Before the long run: an independent audit of one v6 (11-03)

Later on 11-03 the owner rejected the staged build below. The fixes are one complete build, and the code is the source of truth.
This file stays as the audit's record.

The owner (11-03): look independently at the current code and recent runs, be honest, and answer whether to start a long training
run. Maximize its odds of a first star, then of later stars coming faster (true learning, physics, persistence, nothing brittle,
every part a learning signal).

## Verdict

No long run on this code. More hours of the same play will not produce the act that opens the nearest star: a pound on the Chain
Chomp's post, three times in one life. About a quarter of the hours would be spent drowning in the castle moat.

Six read-only lenses (the post, credit, search, pay, long-run mechanics, missing pieces) and three skeptics agree. Of 33
blocker/major findings, 13 were confirmed and 19 partly confirmed (the fact holds, the consequence was overstated). 1 was
unverifiable and none were refuted. Full findings, data and scripts: runs/lab/audit-2026-11-03/ (audit.json; workflow.js; me/ holds
this session's own digs).

## What the agent does with its time (O7-trace, 24 body-h; telemetry for evaluation only)

**The moat.**
- 39% of all time is on the castle grounds, and 26% of all time is spent swimming in the moat.
- 113 of 228 deaths are drownings.
- Of lives that start on the grounds, 34% reach the course and 61% drown first.
- O3-run's free play (4 h) reached the course in 66% of such lives and spent 7% of its time swimming. Since v4 the rate is 28-34%
  (O5-trace3, O6-trace2, O7-trace).
- 81% of decisions on the grounds are returns toward a frontier goal 60-90 s away, planned 3 s ahead by time-to-goal.
- me/moat.py, me/commute.py.

**The gate.**
- 69% of in-course practice decisions sit 1,000-2,000 u from the post, at the barred star gate. Terra's "gate" frames are a
  median 1,834 u away.
- 0.4% of in-course practice decisions fall within 300 u of the post.
- 28% of all practice is outside the course, where timed-out returns practise where they end.
- Terra puts the gate and the stake in one milestone ("Reach Chain Chomp"): 33-35 against 37-41.
- me/yield.py, me/names_pos.py.

**The stake top.**
- 13 episodes, median 0.1 s.
- 16 fresh decisions were taken on the top: 0 with a still stick, 0 Z in the air above it.
- All 8 pounds within 300 u were running jumps that landed 207-300 u away.
- 0 pounds on the post in 37 course body-h of v4-v6 (post lens).

**Terra knows where and what.**
- It names the stake in 375 frames ("beside the unpounded stake") and advises "A then Z" most often (113 times).
- The code keeps only the buttons, files them under the spot where that life practised, and discards the place names.
- All 42 of Terra's events were red coins.

## Where the loop breaks (try -> sense -> credit -> keep)

**Try: presence.**
- Arrival fires by progress level (scripts/one.py:1038; level = goal - 0.5 at :1061).
- Practice continues wherever the sense stays within 1.0 (:1049), and a timed-out return practises in place (:1044-1048).
- Practice anchored within 500 u of the post keeps 29% of its decisions there after 10 s and 13% after 30 s.

**Try: the act.**
- Practice fixes only A/B/Z. The stick is the habit's: forward 72%, still 1.3%.
- Decisions come every 0.3 s, so Z can only start on a 0.3-s grid.
- The planner's candidates rarely hold still.

**Sense.**
- Own pay moves in 0.5 steps of a 10-s median. Anything that lasts under about 5 s, or rises under 2.5 Terra points, pays
  nothing; gate to post is 1.9.
- A first pound most likely earns no own pay: the sense gives the top 7.67 against 7.28 around it.
- The event head is trained but read nowhere at play time.
- Terra's events arrive minutes later, and only for reviewed lives (63%).

**Credit.**
- At practice rows the policy's button target is a copy of what was pressed, whatever the outcome: all 96,336 targets. Its push
  on the executed action is 9x the outcome term's net push there.
- A try's outcome mostly holds pay caused by the 2-3 tries before it. Move identity explains no outcome variance (F 0.97).
- 58% of the outcome-term weight sits on reserve rows, 46% on rows paid under earlier pay schemes. The value never trains on the
  reserve.

**Keep.**
- A success shapes the value for about 20 min (the ring holds 20.8 wall-min) and the policy for about 1.6 h (the reserve is a
  FIFO).
- What works at a spot lives in a per-spot table that no head learns.

**Search.**
- prog and pi are read on imagined states but never trained there (couch/agent/one.py:270-285 vs 507-515). Imagined progress runs
  0.3-0.85 low.
- For the first ~1 s the imagined latent is farther from the real future than "nothing changes".
- Picks are close to policy samples (effective sample size 41 of 64).
- Deaths are labelled about 5 s after the fatal moment, outside the 3-s horizon.
- The only positive search A/B (R358) predates v5's progress term.

**Pay vs D046.**
- Own pay restarts every life and re-pays the commute: 67.5% of up-pay, and 78% of the up-pays in BoB land on ground the body had
  already covered.
- D046 (owner, 11-01): "stop paying the commute ... pay only progress beyond what the agent already does". No later decision
  reverses it.

**Dead parts.**
- The pain head trains on all-zero targets (pain_w = death_cost / 8 = 0).

## The last session's missing pieces, judged

- **Imagination practice:** not before the act exists in real play. It can only rehearse what the world model has seen, and no
  v6 data holds a pound on the post. After the first pounds, run it on the idle GPU.
- **Re-analysis:** later, for the same reason. Today it would refresh copies of pressed buttons.
- **Place sense from Terra's names:** now. It is how practice gets held to the stake. The names already come with every review,
  and R255's readout reached 0.823 top-1 over 16 places.
- **Terra choosing goal frames:** now, but as "where and what" inside the reviews Terra already does (the place and the frame of
  its advised move), not as a separate call.
- **Real time:** not needed to train. H5 still requires frozen real-time play before any result counts.

## Build before any long run (each step traced for 20 min; the trace must pass)

### Stage A: the act at the post

1. **Travel by progress, arrive by goal.** Returns plan with the progress score until the goal head says the goal is within
   reach, then plan by the goal. Gate: at least 60% of grounds lives reach the course; swimming at most 10% of time.
2. **Hold practice to the place.**
   - A place head trained on Terra's place names.
   - Arrival only by a place match or the goal head's first bins, with no progress-level shortcut.
   - The anchor stays at the goal, and a timeout picks a new goal.
   - Gate: practice within 300 u at 10x today.
3. **Terra says where and what.** Each review also gives the frame and place of its advised move, and the advice is filed there.
4. **The stick in practice.** Each practised step carries a stick choice (still / keep heading / habit). Add "still" to Terra's
   vocabulary and to the planner's candidates. Gate: decisions on the stake top with a still stick > 0, and pound starts above the
   top > 0.
5. **An immediate milestone sense.**
   - The event head pays once, at the frame it fires, and its firing enters the try's outcome.
   - Terra close-ups of practice tries at top spots, so pounds are labelled within minutes.
   - A try is scored by its own short-window rise minus the spot's baseline.

Stage A's falsifier: at least 1 pound on the post in a 20-min trace (about 12 course body-h). Each fix alone has a measured null
(R331, R334, R335, R368); the combination is untested.

### Stage B: make a success count, and keep it

6. Practice lessons weighted by the try's outcome, or drop the button copy.
7. Reserve:
   - Recompute its returns under the current pay, or drop the older rows.
   - Train the value on the reserve.
   - Add a protected store for first-time events and stars.
8. Search:
   - Imagination targets for prog and pi.
   - Deaths labelled at the fatal moment.
   - A frozen read of v6 search against the policy alone.
9. Pay per D046: stop re-paying the commute, either by paying rises beyond the agent's own best for the place or by scaling pay by
   visits. This is the owner's call.

### Stage C: a run that survives 10-50 h

10. Run hardening:
    - Saves before env.close().
    - Periodic atomic saves of the reserve and frontier.
    - Shard retry and a non-finite guard.
    - Terra's cap set from the card's budget, with an alert. v6 burns about 21M tokens per live hour, or about 3.4% of the
      weekly meter per hour.
    - Frozen reads every 2 h.
    - Per-star frontier layers before the first star.

Then a 1-hour learning test whose primary is pounds on the post per course body-h and lives with two pounds, against a Terra-off
control with the reserve's Terra labels removed. Then the long run, with a stop rule.

## Odds (judgement, with basis)

- **A 10-hour run of the current code takes a first star:** about 0.5%, at most 1.5%.
  - 0 pounds on the post in 37 course body-h of v4-v6.
  - The record has about 5 pounds in about 400 course body-h, never 2 in one life.
  - 10 h is about 370 course body-h.
  - No other star is close: the highest course point is y 1,782 against a summit near 4,200, and no life held more than 6 coins.
- **After stages A-C, if stage A's trace shows pounds on the post:** about 10% for 10 h, about 25% for 30 h.
  - The post lens estimates 37-110 pounds per 10 h.
  - Once a still-stick pound from the top is sensed at once, three in a row is the same act from the same place.
  - The repeat under the Chomp is unmeasured.

## After the first star: the next one faster

- **Skills in weights, not tables.** A goal head conditioned on the milestone or event, trained by hindsight on lives where the
  event fired. "Pound the thing below me" transfers to other posts and bosses.
- **Imagination practice and re-analysis** from real successes, on the idle GPU.
- **Per-star frontier layers**, so a star does not pull the fleet off its next one.
- **Measure it:** body-hours to star 2 against star 1 with the same code (B5).
