# State (core, 2026-10-28): R189, feedback supply passes; frozen gameplay read pending
Read AGENTS.md and lab/QUESTION.md first. Q3 (thinker on) is still proposed, so only instrument cards run without the owner's
override. No learned policy has taken a star. Nothing is running. All baseline weights and experiment evidence remain.

## Current work: before-star feedback and shared action sequences (R186–R189)
- Owner requested the actual core loop. couch/agent/experience.py + scripts/experience.py now connect own local outcomes
  to whole-sequence Q, ordered pre-success motor actions and hold/release timing in one continuing shared controller.
- R189 PP instrument:14accepted outcomes,12clean full-window acquisitions across4bodies,371windows/166graded/205ungraded,
 20bodymin,96newrows,1960totalupdates. Supply gate6passes. Allactual/previouspad histories and299neuralwindows reconstruct.
- Firstclean439:50actual actions trainQ,33prefixactions trainmotor;8batches containit. Prefixlogp+.476; next180actualticks
  have47changedpads/12changedholds underidentical observations/noise. This demonstrates learning-to-action, not better play.
- Exclude458 from complete takeoff credit (alreadyairborne; midaircontrol stillpossible);536 is visibility change with sand
  alreadyreached. Both remain in training evidence; no human relabel. Evaluating resultingpolicy exposes harm or benefit.
- R1862/61 andR1885/372 missed supply; R1875/58 had2pre-triggerdoor credits and is quarantined. All state/evidence retained.
- Samegoal continuous windows retain actual2s prefixes/originalclocks. Fixedreference, explicitretain_goal, earliercausal
  context, onsetdedup, max2pendinggrades/body; ungraded evidence retained. Source row guaranteed in all8updates.
- One learnedhold output migrated all oldweights/Adammoments exactly, starts fromparent0.75; exact mixturelikelihood and
  imagination/live draw agree. Executedprevious captured BEFORE baseact mutatesit. Legacyunknownfirstprevious is masked.
- R189source: runs/lab/Q3-experience-actuation/20261028-225904/learn/experience.pt; parentR177 bestbaseline remains.
- Next Q3-experience-frozen:8b×5game-min/arm, start1192/mid1536/final1960 plus shuffled/birth withprogramsoff;
  finalprogramson and originalR177navigation reference. Samefinalnotebook; no updates. Snapshot hashes/exposure preregistered.
- Start/mid override only selectedweights; loadedcounter1960 is not their training exposure. Primarycompletioncurve plus
  independentwaterexits/watertime,wateroccupancy,castle/painting/course/stars. Budget14points,cap23(lastmeter9).
- Allreads are lock-step (experience paced10Hz): noH5/B1claim. No newcandidate training or weightpromotion while reading.
- Limits: no fast termination, useful skillchain, effective imaginedsearch, star or generaltransfer. Review: runs/reviewer_20261029/experience.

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
