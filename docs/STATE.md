# State (core, 2026-10-28): R188, real feedback-to-motor path; supply gate still fails
Read AGENTS.md and lab/QUESTION.md first. Q3 (thinker on) is still proposed, so only instrument cards run without the owner's
override. No learned policy has taken a star. Nothing is running. All baseline weights and experiment evidence remain.

## Current work: before-star feedback and shared action sequences (R186–R188)
- Owner explicitly requested the core loop, no unrelated repairs. Added couch/agent/experience.py and scripts/experience.py.
- Thinker commits visible prerequisites and directed experiments from manual/own play. Own fixed-reference observations
  train full actual-sequence Q and the pre-success actions in one shared reactive motor; uncertainty is never a negative.
- R186 VN:2successes/61attempts; motor path executes, six-success gate fails. R187 BR:5/58, but2door initiations omitted
  from credit. R187 weights quarantined. All evidence/learnedstate retained; no manual labels or baseline promotion.
- R188 VN:5clean successes/372windows in20bodymin;171graded,201ungraded retained. Directedcontrol96.73percent.
  All372actualsequences/313neuralwindows reconstruct. All114newrows in8batches each; total149rows/1192updates.
- Firstpositive231 raises prefixlogp0.221 and changes39/360laterpads under identical observations/goals/clocks/noise.
  This demonstrates actual feedback→motor→pad, not better play. Six-success gate fails; no frozen gameplay read follows.
- Continuous same-goal windows include2s actual preceding actions/frames/originalclocks; earlier context excludes already
  triggered automatic effects. Fixed visual reference and onsetbrackets guard duplicate outcomes; max2pendinggrades/body.
- Pending Q3-experience-actuation: explicit retain_goal preserves condition/reference across thinker paraphrases. One new
  holdlogit restores parent's action persistence and can learn timing; preserves every oldweight/Adamcoordinate on migration.
  Live/imagined pad draw and mixturelikelihood share the exact executedprevious, captured before fallback mutates it.
- R188 zero-residual head omitted parent's hold process (actualneural repeats65.78percent). Newbirth holds with parent's0.75;
  no legacy firstprevious is invented. Newrows retain all previouspads. Next5min gate still6successes/2b; cap11(lastmeter7).
- Sources: runs/lab/Q3-experience-{loop,anchor,continuous}/ respective20261028 runs; reviewer_20261029/experience.
  Continuous source: /home/yezus/agent/runs/lab/Q3-experience-continuous/20261028-223631/learn/experience.pt.
- Limits: no fast learned attainment/termination, reliable skillchain, useful imagined search, H5 result or star. Q3 proposed.
- R185 unrelated continuation repair stays negative: castle25parent/22corrected/14shuffled of32; best baseline R177 retained.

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
