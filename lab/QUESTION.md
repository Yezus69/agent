---
id: Q3
rung: B1
status: proposed
opened: 2026-10-26 (proposed under D019; Q2 closed with R049 UP and R052 VN)
closes_by: 2026-11-09 with most of two weekly Codex windows, else 2026-11-16; build about 2 days, C0 about 3 days
---

# Q3: with the thinker on, does the agent get better at getting past where it gets stuck as its own play grows?

**The question.** The thinker (Sol) is on in every arm. Every 10-20 s it sets a target from the frozen D008 brief and its own
notebook, and a 10 Hz controller acts every tick without waiting for it. As the agent's own experience grows, does it pass the
obstacle where it gets stuck more often per visit, and get further from power-on? It is compared with a frozen copy of itself
and a shuffled-outcome twin, on frozen checkpoints played in real time on new seeds. The controller must learn the 0.1-5 s
execution in its weights; the thinker may learn in its notebook.

## Why this question now

- **The owner (D019):** "thinker needs to be on along with a real time controller both working in sync and our agents actually
  learning as they gain more experience and following thinkers directions and goals set".
- **With the thinker off, learning starved.** Q2's C1 paid 64 arrivals in 39.7 body-h; learned goal changes 1.6% vs the twin's
  1.2% (R049 UP). The stores held about 15 usable forced chunks per body-h (R052 VN). f5_sol reaches BoB in 0 of 32 reads (R045).
- **The thinker navigates; its clean play was never measured.** On 10-16/17 Sol played per decision with no objective line
  (drive.py from 2eee552; R034's line was in review.Pointer's dv1/dv2). From an empty notebook (couch1) 1 of 8 bodies reached BoB
  within 40 min; with inherited notebooks (couch16/17) 16 of 16 within 32 min, none above the lower battlefield, 0 stars in 62
  body-h (CATALOGUE A37). That harness also had a 192-word brief, button programs (about 5,500 runs) and online Dyn Study.
- **Clean live pointing through today's hands does not progress (R053 VN).** Sol on the D008 brief, its raw pixel aimed about
  10 s late with no carry, notebook or reports: castle 7 of 16 bodies, none before a death; BoB 0 of 16; 101 deaths, all on the
  castle grounds. The sync, carry and try reports below are what the 10-16 player had and R043's path lacks.
- **The review's split:** "Priors helped where decisions were slow and coarse; no permitted prior covers the 0.1-5 s band"
  (REPORT, line 649). The thinker chooses where to go and what to try; the controller must learn how.

## The two-speed agent (requirements; C0 checks each)

- **The thinker emits** a target (a point on the newest frame it saw) or a screen edge, hint buttons, how many tries (1-5),
  what success will look like, its verdict on the last try (`worked`) and an optional note. In training, REFLECT rewrites the
  notebook every 10 minutes and assigns each body an objective.
- **Cadence.** One call per body in flight at most. The next ask goes out when the body starts the last try of its queue, or at
  once after an edge, at most once every 12 s. Answers took 10.8 s at p50 and 18.8 s at p90 with 16 bodies (R043).
- **The controller never waits.** Every tick it picks a pad from the newest frame, replanning over 256 two-second chunks through
  Dyn. A try runs until success, death, give-up or a 20 s deadline; an answer that lands during a try waits for it to end
  (unless the try was voided), so every try has an outcome. An edge lasts until the next answer or 10 s and makes no try. From
  the end of the queue to the next answer, the body follows the frozen f5_sol head (R043) and never stands still; reflex goals
  make no rows. Half of the candidates raise the hint buttons' press rate; the rest and every forced chunk use the default pool.
  No button is ever masked. A threat meets whatever the controller does that tick: no hit sense can be loaded (STATE), so
  survival is learned from deaths only, with no hand-written avoidance.
- **Sync.** Each prompt carries frames from 15, 10, 5 and 0 s before the ask (a 1 Hz ring per body) and a report on each try
  since the last answer: success, stalled, gave up, died, lost, or running with its elapsed time. The ask seeds a carried grid
  (motor.Asks) that Flow advances every tick, so nothing is replayed when the answer lands. A target that has left the view
  (carried visibility below 0.5, or off frame) becomes an edge toward where it left, or is dropped as lost; a target the body
  stands on starts no try; a fade, cut or reset since the ask voids the answer. The next prompt says which.
- **The prompt** is a new PLAY text, hashed before C0-a and the same in every arm (REFLECT kept and hashed). It describes these
  hands as they are (answer age, carry and loss, no programs or phrase intents, edge length, reflex goals, no avoidance, try
  reports) and says in every arm that the hands learn from their tries. No example names anything absent from the brief (PLAY's
  'wooden bridge' and 'fenced field', e010a5a, go); R043's names rule covers the text.
- **One model, one cap.** gpt-6.1-terra at medium effort plays and reflects (D023; Sol's C0-a read, R062, stays the reference),
  up to the meter at launch plus the card's points. A
  failed call changes no tier; at the cap the arm stops and its read is censored. Every card passes
  `--point 0 --judge none --sol-audit 0`.
- **H5 with the thinker running.** The meter RPC (player.py:365, up to 30 s), JPEG encoding in S2.ask (20.6 ms p99), the frame
  sheet and file writes leave the loop thread. Per process-minute from minute 2, with calls in flight on every body and a rewrite
  in the window: capture-to-pad p99 and fleet rt_latency_p99 under 100 ms, at most 1% of 10 Hz boundaries held. H5 was measured
  thinker-off only (R047: 77.7 ms).

## What learns, and from what (general signals only; telemetry is for evaluation only)

- **A try's outcome** is declared on C0-c's card before any telemetry is opened, and scored once.
  - Success: feet within 12 px of the carried target, grounded and steady for 3 ticks, or a fade climb.Sense reads as an
    arrival, before the deadline. Within 40 px and still for 2 s is 'stalled', a give-up paying 0. A success with a camera press
    in its last 2 s pays 0. An unread fade drops the row. Death: climb.Sense only (dark frames, then a lives drop by R041's
    head; floor case, R044, R046).
  - Bars, declared now: precision at least 0.8 and recall at least 0.5, with the positive count, against the evaluator's pass on
    C0-a's tries at the obstacle, plus a looked-at 12 + 12 sheet. A failed rule is revised from its sheet and rescored once on
    fresh play.
  - The thinker's `worked` verdict on its own clip is a general reward; it pays only if C1's card says so before scoring.
- **The controller** learns to execute the thinker's targets at 0.1-5 s, and to survive.
  - Update: land.py's chunk head on Dyn's imagined chunks, fresh, with a target input, trained on the executed chunks of tries
    with each try's outcome weighted once. A chunk is positive when it starts within 2.2 s before a success.
  - Forced variation: eps 0.5 on a retry when Dyn predicts arrival within 20 ticks, 0.1 elsewhere, 0 in reads. Forced ticks log
    their 256 candidate pads, both costs and the propensity.
  - Gate (R052's gates a and b; FAILED.md's 10-17 rule): the head sits at weight 0 in the cost until, on held-out bodies'
    own-sensed forced rows from all sites, the executed chunk's rank under d - w·p predicts success with an AUC 0.05 above d
    alone and 0.10 above a pad-swapped twin (CI90 by chunk cluster above 0). It is checked at fixed exposure marks by one rule in
    both arms. w keeps the head's spread within the goal term's (FAILED.md: 133 vs 31). The hint buttons' forced supply and the
    score shift with them zeroed are reported (R052's critic ignored A).
  - Dyn, foot and flow stay frozen (R014). Continuing Dyn by Study is queued: it uses no outcome labels, so the twin cannot
    control it.
- **The thinker** learns in training through its notebook, notes, kept frames and ledger of tries (player.py), written from its
  own play (H3) and shared by an arm's bodies. Every arm starts from one time-zero notebook: before any play, one REFLECT call
  on the brief alone writes MAP, CONTROLS, OBJECTIVES and each body's assign from the thinker's prior, and is hashed. Nothing is
  copied from earlier runs. R043's names rule covers it, every rewrite and every assign.
- **Not used:** telemetry, the evaluator's zones, coins, the health band, the hit head, and anything naming a place, object or
  star.

## What the thinker solves, and what it does not

- **Supply.** The thinker sends bodies back where they failed and asks for several tries; the way back is a natural death,
  fall or respawn, never a restore (H4). The learner is fed by forced chunks starting within 2.2 s before a try's outcome:
  tries per body-h at the site × forced starts per decisive window × pass rate. Illustration, not measurement: 90 × 0.2 (eps
  0.1) × 10% is about 2 forced positives per body-h, C1's 1.6 again; eps 0.5 at retries raises the middle factor about
  fivefold. C0-a measures tries and their pass rate at the obstacle; C1's first window measures forced rows.
- **Prior art (protocol 6):** VRL r1 and run 2 (10-18: thinker intents, an outcome-trained selector over the hands' chunks,
  2,550 attempts, KL 0.0002 from its prior), A39/A40, the 10-16 time-to-arrival cost (4,237 attempts, nothing beyond
  distance), A37, x1S (stopped on cost), R046/R049, R052. What differs: tries concentrated at one site (r1 saw about 2 min of
  plank per hour); a within-state rank gate on forced rows; credit within 2.2 s of the outcome, not over about 50 segments; a
  point target and a tight own sense, not vague intents and a clip judge (about 0.55 precision); frozen real-time reads. If C0
  projects fewer held-out forced positives than the gate needs within the cap, this is r1 again and C1 does not launch (UP).
- **Not solved:** credit itself (every head here that had to learn which pads cause an outcome failed); reacting to enemies and
  bosses at 0.1-1 s (only deaths teach it; Q3 tests it only if the obstacle is an enemy); the thinker's view of short outcomes
  (landed-on 0.83/0.50, R027) and layout errors (10-16: 24% wrong); a cost linear in play (x1S).

## Arms

- **learn:** the notebook and the controller learn.
- **frozen:** the parent controller with the time-zero notebook, read-only; `q3_parent` in `lab/baselines.json`, with the
  prompt, REFLECT, brief (e154275c), model, effort, cadence, concurrency, f5_sol head and time-zero notebook by hash.
- **control, the shuffled twin:** the same updates and update count. Only the controller's training labels are shuffled: each
  try's outcome comes from a random try of the same arm in its last 30 game-minutes (climb.py's twin rule). Its thinker sees
  true outcomes.
- **Read-only, in every read:** notebook, notes, ledger, kept frames and assignments are a copied snapshot of the checkpoint that
  nothing writes to; REFLECT is off; only each body's own last 3 decisions change.
- **Programs** are off in every arm, so the controller's learning is what is measured. Frozen and learn's last checkpoint are
  also read with programs on (D005). Programs off limits the thinker (D009): the owner confirms it before C0-a.
- **Thinker off:** learn's last controller and the parent with f5_sol goals and 0 Codex calls, on R045's read list (retention
  and attribution).

## The primary and the evaluator (fixed before C0-a; telemetry for evaluation only)

- **Reads.** Frozen checkpoints from power-on, 40 min per body, eps 0, on the real-time fleet with H5, new seeds, one save. C0-a
  only chooses the obstacle and sets the size; C2's reads run in one block after C1, two arms per 40-min window (one per process,
  16 bodies per GPU), counterbalanced. Concurrency stays at C0-a's 32 thinker bodies. A window with p50 answer age over 20 s or
  over 5% failed calls is void and re-run.
- **The ladder:** scripts/ladder.py's stages plus zones inside the first course, declared before C0-a. They never reach the agent.
- **The obstacle:** the first transition whose start stage at least half of C0-a's reads reach and at most 40% of those pass. A
  visit is an entry to its approach zone, ending in a pass, a death, leaving, or 60 s without a pass. If none qualifies, the
  primary is the time from the deepest stage reached in over 40% of reads to the next (40 min if never; one-sided rank test).
- **Primary, the agent:** passes per visit, learn's last checkpoint (controller and notebook) against frozen.
- **Primary, the controller:** passes per visit, learn's last controller against control's last controller and against the
  parent, all with the time-zero notebook.
- **Tests:** one-sided body-permutation tests at p < 0.05, denominators visits and time alive in the zone; joint power 0.8 at 2x
  over the three comparisons from C0-a's pass rate and visits per body-hour, inflated by the body design effect, floored at 20
  events per arm.
- **B1 (SP)** needs both primaries and learn's pass rate rising across checkpoints 0 (frozen), middle and last (one-sided
  slope test). The agent primary alone is PP. learn against control, each with its own notebook, is reported, not tested.
- **Guard:** from power-on, stages before the obstacle and the time to it are not worse than frozen's (CI90 not wholly below 0),
  and deaths per minute alive are not up.
- **Retention:** castle before the first death, and thinker-off painting-room share and goal arrivals per minute, are not below
  the parent's.
- **Secondary** (one-sided, never passes B1): the deepest stage within 40 min, learn against frozen.
- **Reported beside:** tries and visits per body-hour at the obstacle and time back to it (B3); the follow rate (targets reached
  per target issued, 24-target sheet); deaths per minute alive by goal age (0-5, 5-15, over 15 s) and pending answer, with a
  12-death sheet; the camera-button share (learn over 1.5x frozen's is BR); stages and deaths by stage; points per body-hour and
  answer age; names (R043's rule); looked-at sheets of 12 passes and 12 failures.

## Steps (each a card)

**Built first** (one builder, one reviewer who runs it): every requirement above not yet in the tree, including a learner load
path that gives the goal source the run and the brief (land.load passes neither today), forced-tick logging, meter logs per
window, zones and visits in ladder.py, and q3_parent. Tests fail on a stale or uncarried answer, a pre-empted try, a goal set by
an answer from before a fade, a read that writes or leaks between bodies, a call to another model, a tick over 100 ms with a fake
S2 that sleeps 5 s, and a wrong frame age.

**C0. Instruments** (at most 2 fleet-hours each; Codex points on each card)
- **a. Thinker-led base read.** Nothing learns; frozen's first read. 2 x 16 bodies x 40 min from power-on in real time: 21.3
  body-h, about 13 points at 0.6 (9-21 at 0.4-1.0). It gives the stages and time to each, the obstacle, visits, passes and tries
  per body-hour there, the tries' pass rate, time back, deaths per minute alive, the design effect, points per body-hour, answer
  age and names, all to be measured in C0-a. If its p50 is over 15 s, every window runs 2 x 8 and C0-a is read again.
- **b. H5 with the thinker running**, in a's read, with the slowest ticks around answers and rewrites. If 16 per process fail,
  12 (R032).
- **c. Sync and senses**, on CPU: 24 carried points at the measured p50 and p90 answer age against the thinker's phrase (bar 'at
  least k of 24 on the named thing', k on the card before scoring; C1 waits for it); the try outcome against its bars; the death
  rule (as R046).
- **d. Trace**, paced lock-step with learning on, the exact Q3 learner module: one answer end to end (ask frame, carried point,
  candidates, pads, outcome, next prompt's report, stored row, update, changed choice) and one note through a rewrite.
  `Route.oracle` is None.

**C1. Learning.** learn and control side by side, 16 bodies each, thinker on, lock-step paced at 10 Hz (so the thinker's lag in
game time equals real time, and the ack defect does not apply). Restarts only at game over; the save persists; at least 3
checkpoints. The card states body-hours and points per arm, and sizes the gate from C0's projection (held-out forced positives
for an AUC gain of 0.10 at power 0.8).
- **First window** (protocol 4): the head updates and its ranking varies within a state; forced chunks include every button at a
  logged rate; forced rows per body-hour are measured in both arms; a 12-try sheet is looked at; no telemetry is in the loop. C1
  stops as UP (spend) if the projection at the cap falls short.
- **Report-only** (nothing switches on them, H1): the gate's AUC on obstacle-zone rows, labelled by own-sensed outcome; the share
  of training ticks in retries.

**C2. Frozen reads**, one interleaved block after C1: at C0-a's size, frozen, learn's last checkpoint, and learn's and control's
last controllers with the time-zero notebook; at 16 bodies, learn's middle checkpoint, control's last with its own notebook, the
parent with learn's notebook, and frozen and learn's last with programs on (D005); thinker-off reads, free.

**C3. Only at a stall** (diagnostic: oracle, D004/D007): the same learner paid by the evaluator's passes, quarantined, passing
no rung.

## The Codex budget

- **Measured, points per thinker-on body-hour:** R043 0.13-0.40 (meter 0 -> 2 in whole points over 7.54 body-h, short prompt);
  couch16+17 0.40 (192-word brief); VRL r1 about 1.0; REPORT line 276 0.42-1.17; x1S 0.7-1.2. Q3's prompt is about 1.7x
  couch16's. Plan at 0.6 and stress-test at 1.0 until C0-a measures.
- **Cost:** C0 about 30 body-h; C2 about 139 (four reads of 21.3, five of 10.7); together about 101 points at 0.6, 169 at 1.0.
  C1 burns 32 body-h, about 19 points, per wall-hour at 0.6; each further point buys 0.83 training body-h per arm.
- **The meter is weekly**, reads 0% now and resets 11-01 and 11-08. With all of two windows, C1 gets about 82 body-h per arm at
  0.6 and about 15 at 1.0 (R049 had 40).
- **The owner sets the cap** before C0-a. Each card states its points, and `s2.max_weekly` stops it there.

## Readings

- **Both primaries, guard, retention, rising curve:** B1. The controller learned to execute the thinker's targets from its own
  outcomes, a first here.
- **Agent primary only:** the notebook carries the gain: thinker learning (H3), PP. With one notebook lineage per arm, a second
  lineage is needed before it is called learning.
- **Controller primary only:** PP, with the notebook diff.
- **Visits up, passes per visit flat:** the thinker learned where to practise, not how.
- **Up thinker-on, flat thinker-off:** the controller learned to follow, not to act alone.
- The thinker's prior, including the time-zero notebook, is in every arm, so it cannot make learn beat frozen.
- **Flat, instruments passing:** UP if forced positives fell short or the cap stopped an arm; otherwise VN for this learner, and
  C3 next. **learn below frozen:** VN after the notebook diff and the film.
- **Deaths up, a death or stall paid as success, camera share over 1.5x, or a failed instrument:** BR.

## Forecast (author's judgement)

- **P(C0-a names an obstacle by the band rule) = 0.65.** Basis: couch1 (1 of 8 to BoB within 40 min) and R045 (thinker off:
  painting room 8 of 32, BoB 0). Likely the painting jump or the walk into the castle.
- **Outcome:** SP 0.07; PP through the notebook 0.17; UP (supply or cap) 0.30; VN 0.36, of which learn below frozen 0.12; BR 0.10.
- **For:** aimed, repeated tries with forced variation where credit falls; the prior cancels; the gate is the one rule that has
  ranked forced candidates here (P(dry), FAILED.md 10-17).
- **Against:** learning in the controller has never worked here (R052, R049, R046, VRL r1, x1F, the 10-16 time-to-arrival
  cost); directions are 10-19 s stale; the cap may buy fewer training hours than R049's null; forecasts at the objective have
  been optimistic (R028).

## Rules for this window

- **Frozen by hash, the same in every arm:** model (gpt-6.1-terra, D023), effort (medium), cadence, concurrency, prompt and REFLECT text,
  brief, time-zero notebook and reflex head. They are set on C0-a's card, which measures cost at those settings. C1's card may
  change only the number of checkpoints; any other change is a new card and a fresh read of frozen.
- **The obstacle is the evaluator's**: never a goal, prompt line, label, reward, threshold or curriculum. No developer text names
  a place, object or star.
- **Nothing outside Q3 launches** apart from its instruments, bug fixes and owner requests that leave it unchanged. Ideas go to
  `lab/ideas.md`.
- **Q2 closes with R049 (UP) and R052 (VN)** when Q3 is ratified. Until C1's verdict, the deliverable is a classified answer
  with numbers, not a star.
