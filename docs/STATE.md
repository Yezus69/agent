# State (core, 2026-10-28): R187, causal credit and continuity revision pending

Read AGENTS.md and lab/QUESTION.md first. Q3 (thinker on) is still proposed, so only instrument cards run without the owner's
override. No learned policy has taken a star. Nothing is running. All baseline weights and experiment evidence remain.

## Current work: before-star feedback and shared action sequences (R186/R187)
- Owner explicitly requested the core loop, no unrelated repairs. Added couch/agent/experience.py and scripts/experience.py.
- Thinker commits a visible prerequisite, proposed use/next step and directed pad experiments from brief/own play. Exact
  local outcomes train whole-sequence Q and the actual pre-success prefix in one shared goal-conditioned reactive motor.
- R186 VN:4natural bodies×5min;61attempts,2successes,33failures,26unknown,280updates. Gate6successes fails. Both positives
  visibly leave water. Motor credit15/35ticks, Q30/40;61actual sequences and19neural snapshots reproduce. Castle0,stars0.
- R187 BR: fixed-reference judging admits5/58successes; two door initiations precede credited actions. Three clean outcomes
  dismiss dialogue, descend stairs, cross door. Gate6alsofails. Only18.9percent goal-directed control, medianplanage6.4s.
  State/ownrows persist;224moreupdates. R187 weights quarantined; clean R186 remains the continuation parent.
- Next Q3-experience-continuous: keep currentgoal through async gaps; contiguous same-goal windows retain preceding2s
  actual pads/frames/clocks; earlier context censors effects already underway. Fixed goalreference prevents moving-baseline
  recounts; overlapping onsetbrackets deduplicate. Force source row into each update; save all batch IDs and prefix logp.
- Grading bounded2pending/body; overflow windows archived and counted ungraded. Continued goals span fades. No restoration,
  placement, telemetry label, human route or hand skill. Pending5min card uses GPUs0/1/2, cap8(lastmeter5), same6successgate.
- Evidence: runs/lab/Q3-experience-loop/20261028-215237 and Q3-experience-anchor/20261028-220531;
  reviewer: runs/reviewer_20261029/experience. All state retained. No baseline/failed state deleted or promoted.
- Limits: no learned fast termination or stable skill chain; imagined30tick tapes differ from reactive pads25–30ticks.
  Q loss proves no useful search. No programs-off frozen improvement, H5 result or star. Q3 remains proposed.
- R185 continuation repair remains negative: castle25parent/22corrected/14shuffled of32. Best retained baseline R177 stays.
  No continuation, prediction-only, OCR or novelty experiment is running; this work addresses the owner's core request.

## The owner's verdict (10-28, 18:20)
- "our agent will have to get ALL stars in sm64 with more compute, this system you have built that give reward between scene
  wont work at all on first star or other stars"; "same super-learner will need or should be able to play other games like
  fortnite battle royal, diablo, or bloodborne"; "cant have a brittle system"; "if you think more compute with current code wont
  result in a star then you need to stop and put the repo in a good state for next session".
- Agreed: more compute with this code will not take a star. Its only positive drive is +1 for a scene new to the life, sensed
  at a screen fade; inside a course nothing pays before a star except dying, and fades are an SM64 accident, not a general sense.

## Where things stand (facts, R174-R178)

- Best player: baseline `squirrel_practice_castle` (lab/baselines.json). From power-on within 6 game-minutes, before a first
  death: castle 39/48, painting room 27/48, Bob-omb Battlefield 3/48 (lock-step reads, R177); its ancestor in real time (R175,
  H5 met, p99 28 ms): castle 11/24 vs 2/24 for its start and 1/24 for the twin. About 45% of grounds time is still in the moat.
- What made it: the agent's own practice from power-on (natural game restart every 3-6 game-minutes), self-imitation of fresh
  decisions whose exact discounted return beat the critic (weighted mean over positive-return rows), credit cut at deaths,
  replay of the 60 s before each own success, presses held at 0.75, half of each batch from the 13 clean stores, learner in its
  own process. The lift-off took about 20 live minutes (R174: castle 1, 3, 12 ... 22 of 48).
- What failed: self-imitation from near-random successes teaches randomness (R169); offline imitation of stored successes runs
  into the moat (R170); a place-map + progress-critic navigator was unreliable (R171-R173, code removed); the new-scene sense
  was farmed between lobby and courtyard (R177, 1.6 paid castle arrivals per life); 2-s scene snapshots only narrowed it (R178).

## 10-28 night: a general place drive, and why it is not the answer (R179-R182)

- Built a place sense learned from own frame sequences (Place, temporal InfoNCE) and a frontier drive (Novelty: pay for a place
  new to the session, habituated by exposure). The sense works (pays fall on new places 0.81 vs base 0.62; familiar areas
  close over time). Every graded form failed its offline audit on R177's practice (R179-R181: the grounds out-pay the castle);
  the never-seen form, run live, was farmed by the camera within 5 minutes (R182, stopped). Navigation layer only.
- Owner (10-28 ~20:00): "novelty is not going to get the star either. think about chain chomp star ... other boss fights".
  Judgement: stars are decided by effects of own acts on entities (post sinks, boss reels, enemy dies, coin vanishes), sensed
  within a second; the agent has no sense of "I changed that thing" apart from the camera and its own body. That effect sense
  is the gate (the review's B0): measure it on real play against evaluator action codes before building a learner on it.
- Keep what worked: one continuing learner, practice with natural restarts, exact credit, the split learner, 48-body frozen
  reads pooled over checkpoints, a real-time read before any claim, offline audits of any new reward on recorded practice.

## Code (the tree at the end of 10-28)

- couch/agent/squirrel.py: model (RSSM over DINOv3 PCA-64 tokens, own-command loss, reward, outcome and reach heads,
  ensemble), Replay (shared memory via share(), death-cut write-back, held flags, event ring, focus half at the arrival and
  half across the 60 s before it), self-imitation, imagination actor-critic on the outcome head, search (plan > 1, unused).
- scripts/squirrel.py: driver. Live practice: --learn-device (split learner), --restart-every, --stick, --sil, --focus, --old.
  Frozen reads: --frozen 1 (--rt 1 for the real-time fleet). Stop a run with a STOP file in its run dir (saves learner.pt and
  learner_replay.npz). scripts/squirrel_watch.py reads new checkpoints; squirrel_sheet.py makes sheets; ladder.py scores.
- couch/agent/climb.py Sense: own death (fade + lives drop) and arrival (fade + new scene) sense; every=20 keeps 2-s snapshots.
- Tests are plumbing only (couch/tests/test_squirrel.py, test_climb.py): D028 forbids toy or synthetic learning tests.

## Rules and records from 10-28

- D028/D030 (owner): no toy examples; learning is judged only on SM64; now in AGENTS.md ("How progress is measured").
  D029: the owner deleted runs/s3, rl, vrl, audit23 and five old replays (1.3 TB free).
- Each live run saves about 17 GB of replay per arm (learner_replay.npz); delete only with the owner's override naming paths.
## Lessons

- Check every reward for farming with the evaluator's levels after each fade before trusting a practice rate.
- Never add a Q head trained only on taken actions to an action score (R172); argmax controllers stall in dialogs (R173).
