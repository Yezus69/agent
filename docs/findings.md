# Validated findings (distilled 2026-08-11)

The empirical record of the v1/v2 program (2026-08-06 → 2026-08-11),
distilled from the deleted phase reports. Every line was paid for
with compute or live boots. Full reports survive in a git bundle on
the owner's machine
(`C:\Users\Asav\source\repos\agent-history-2026-08-11.bundle`) — not
in this repository, and not needed to build. Dates are when measured.
These bind the current architecture (v3) where cited.

## Perception

- VLM→detector distillation works: 57k VLM labels → detector D-VIS
  .992, live parity exact (2026-08-07). The general recipe for
  turning VLM priors into cheap live perception.
- VLM binding/pointing to real frames: ~0.9 precision, measured
  per-class (one class measured; re-probe for new classes).
- VLM action-picking and single-frame progress ranking: at chance
  (multiple probes). Never put the VLM in the low-level loop.
- Gemma's vision tower is not text-aligned: never compare its
  embeddings across modalities.
- Frozen single-frame DINO is not place identity: near/far place AUC
  ~.61-.64 at 168px and 336px; 64% of nodes smeared; map-geometry
  Spearman ~0 (2026-08-07). Frozen features remain legal as inputs.
- Raw feature distance is pose-dominated — never a reward, progress
  measure, or place signal.
- Tracking is re-detection-first: track half-life ~25 ticks at
  24x24@336. Flow ego-motion refuted (lakitu pan ≠ body turn).
- Self-training on the agent's own stream is the only thing that ever
  moved a substrate number (place codec .547→.832).
- P2 oracle (2026-08-10): a supervised current-FRAME readout over
  cached frozen features recovered navigation-grade 32-cell state
  (.992 acc, .845 coverage); HISTORY added nothing. Single frames
  contain more spatial state than the codecs extracted from them.
- Eye instruments gated and real: E1 death .994 fresh; E2v2 black-cut
  transition 1.00 precision / .915 recall live (door/interior scope
  only — NOT painting ~.41 or menu→world ~.46); E3v3 star glyph
  0 false / 48.6k reads; lives-digit 0 misreads / 34.7k held.
- Screen classifier r3: WORLD .99999, FILE_SELECT .9944 PASS;
  TITLE .9262 / CUTSCENE .9340 FAIL vs .98 bar — usable as a
  WORLD/FILE_SELECT instrument only.

## Control and navigation

- Detector servo on a VISIBLE referent works live: all SL bars,
  .683 vs .317 control, CI-low +.195 (2026-08-08). The only steering
  channel that ever passed live.
- Invisible-target steering refuted across 3 families / 9 instrument
  directions vs movement-matched floors .15-.31. Any navigation claim
  must beat a MOVEMENT-MATCHED null.
- Offline metrics do not predict live behavior — 6 separate
  measurements (pilot offline gain 0.079 nats, null live effect, is
  the canonical case). Promotion decisions cite behavior only.
- The scripted pixel chain works: .800 fresh-boot castle entry
  (16/20), vs .111 budget-matched decoy null, CI-low +.502
  (2026-08-08, 112 boots). This is the standing scripted BASELINE.
- Goal-conditioned behavior never emerges without goal-dependent
  reward/data (5 measurements). A near-deterministic scripted corpus
  carries ~no goal-conditional information.
- Actuator constants (measured): camL −0.21 / camR +0.152 col/press;
  walking-turn 0.5-0.7°/tick; held-C ≈ one camera nudge ~11°;
  40-chunk grammar cannot express timed A re-presses.
- Near-field blindness: castle detector D-VIS drops below operating
  point within ~400-500u of the wall; terminal commits (DOORPUSH) are
  the working answer at contact range.
- Unguarded promotion decays performance (measured in Phase 1).

## Maps (program retired; facts stand)

- Exterior atlas2 + place codec + Bayesian filter passed its deployed
  gates (P-DISP .184, L-SHADOW 99.0% within ½-spacing, 77.5%
  coverage) — outdoors, where it was trained.
- The same construct fails indoors wholesale: interior growth minted
  2 nodes; 81% of interior steps produced confident FOREIGN grounds
  claims; IG-SHADOW .278 vs .90 (2026-08-09). Frozen-appearance
  place identity does not transfer across visual domains.
- Temporal filtering of noisy per-frame evidence into a posterior is
  the proven pattern for unreliable instruments.

## Motor learning (the record the new core must beat)

- pilot2 (GRU chunk policy, BC): offline goal_gain 0.0074 vs 0.10
  bar; never deployed. Cause per the goal-use findings: the corpus
  was scripted/deterministic — a data problem, not proof policies
  can't learn here.
- Session-26 CEM skill factory: 32 practice episodes, 0 terminals,
  0 dense progress, then died on a batch-shape defect in a bitwise
  replay guard. One (aborted) datapoint, not a refutation.
- Nothing else was ever tried. As of 2026-08-11 no learned motor
  policy has ever controlled this game in a deployed run. That is
  the gap v3 exists to close.

## The reasoner-to-policy bridge (2026-08-11, gemma-4-26b-a4b Q4)

The question the program hangs on: the reasoner knows this game and the
policy receives none of it. What follows is what a session of
measurement established about how that knowledge can and cannot be
moved. Numbers are on the agent's OWN frames unless stated.

- **The starting wall.** Undirected RL + count-based novelty produced
  ZERO scene changes: 30 min practice (114k steps, 224 episodes) and
  24k claim decisions over two arms. The agent had never once left the
  first area. Four mechanical causes, all now fixed: a scene change
  paid nothing and truncated silently; the terminal state was
  unmintable (minting was guarded on a phase that already read LOAD);
  a never-visited scene could not jump the mint rate limit; reach
  episodes started anywhere in the shared ring.
- **Throughput is not a constraint.** 0.5-1.8 s/call, 12 images
  included; ~170 ms/frame for a batched yes/no or 0-10 question with a
  warm prefix. It is a cheap labeller, not a scarce oracle. Budget
  designs at thousands of calls, not dozens.
- **It recognises the game unprompted**, 6/6 rounds, from the agent's
  own frames under a template that names no game ("one video game").
  Its AREA identification is unreliable (called castle grounds
  "Whomp's Fortress" on a noisy deck).
- **Open-ended "which of these shows the way onward" is at chance.**
  Five draws on one 8-image deck picked 6/4/4/1/8. This is the
  ranking weakness of the older record in a new guise; never build on
  it. Naming and binding are the operations that work.
- **Grounding is the filter, not a check.** Ask for objectives, then
  bind each against the agent's frames: a hallucinated one binds to
  nothing. Nothing ever has to judge whether the reasoner was RIGHT.
  Consensus-merging candidate objectives is the wrong move and was
  measured to be: merging six plans promoted a hallucinated collectible
  over the one plan that named real structure.
- **Binding cannot yield a POSITION.** A frame's telemetry position is
  where the agent STOOD while LOOKING at the thing. Asked what to head
  for, it said "the castle entrance" and all four admitted finalists
  genuinely show it — from across the lawn. The nominated target was
  worth zero progress. Point targets drawn from binding are dead in
  any run where the agent has not already been at the thing.
- **Per-frame scores are POSE-DOMINATED.** Two frames from one spot,
  camera swung round, score 0.26 and 0.00. Regressing score onto
  abstract position: R^2 0.014-0.067, permutation p 0.03-1.00, across
  three question forms (visible / near / size). Position -> score is
  not a function; camera angle is not in the adapter's state. This is
  the "raw feature distance is pose-dominated" law again, now for VLM
  judgements.
- **Marginalising the pose out by spatial binning FAILS.** Cell sizes
  300-1200 world units: R^2 climbs 0.07 -> 0.74 purely as the cell
  count falls toward the parameter count, and the permutation null is
  never beaten (p 0.087-0.87). Averaging destroys the signal it was
  meant to clean. Do not revive the positional-field idea without a
  new argument.
- **Pose dependence is the signal, not the noise.** A frame where the
  referent is large and centred means the agent is FACING it and near
  it — the same construct as the one steering channel that ever passed
  live here (servo on a visible referent, .683 vs .317). Keep the
  per-frame score and distil it; do not average it.
- **A referent must be BIG to carry a gradient.** Measured on one
  corpus: "Peach's Castle" mean 0.223 / sd 0.256 / 50% nonzero;
  "the large door in the front of the castle" mean 0.026 / sd 0.053;
  "the Star" mean 0.003 / sd 0.017. The reasoner's most PRECISE answer
  is its most useless one — a door is a few pixels from anywhere the
  agent has stood. Selection rule that needs no game knowledge: elicit
  LANDMARK (big, walk-to-able) and TARGET (the specific thing on it)
  separately, then keep whichever candidate's labels actually SPREAD
  (sd >= 0.06, >= 15% nonzero). This rejected the correct answer for
  the right reason, unaided.
- **Distillation of the per-frame score is easy and cheap.** ~250k-param
  CNN on the 96px observation, 1659 labelled frames, 900 steps:
  held-out skill 0.874 vs the predict-the-mean null, Pearson 0.937
  (0.856 / 0.938 on a second, smaller corpus). 4.2 ms per vec-step for
  8 environments on CPU, ~3% of a step. This is the same VLM->detector
  distillation recipe as the 2026-08-07 result, applied to a scalar.
- **Use it as a POTENTIAL, never a reward.** F = gamma*Phi' - Phi
  telescopes, so swinging the camera to and fro earns <= 0; a one-way
  approach earns ~the change in potential. Clip the term (a distilled
  predictor is not noiseless) and suppress it across scene changes
  (two rooms are not two views of one thing).
- **The distilled potential saturates at the corpus.** The reasoner
  rarely scores a distant landmark above 4-5/10, and the CNN cannot
  predict values its labels never contained.

### The with/without comparison, and what it says (2026-08-11)

Matched protocol: one shared 20-min exploration corpus; both arms
resume the SAME checkpoint, load the SAME 23-savestate ring, run the
SAME config for 25 min. One term differs. Metrics were fixed in
`rl/compare.py` before either arm ran.

| | A: no reasoner | B: bridge |
|---|---|---|
| env steps / train steps | 109272 / 1608 | 119256 / 1764 |
| episodes | 96 | 112 |
| **scene advances (PRIMARY)** | **0** | **0** |
| novelty cells | 693 | 318 |
| median radius from centroid | 828 | 433 |
| explored span | 6823 | 4386 |
| mean potential over own frames | 0.044 | 0.076 |
| frames with potential >= .35 | 2.9% | 6.4% |

- **The bridge moved its own construct and not the objective.** Arm B
  looked at the referent about twice as much (its own number, so this
  is not independent evidence) and entered no new scene, same as the
  control. Two-sided binomial on 0 vs 0: p = 1.0. THE NORTH STAR WAS
  NOT REACHED.
- **It bought that by exploring roughly half as much**: novelty cells
  -54%, median radius -48%, span -36%. The shaping term out-competed
  the novelty bonus and the agent stopped covering ground.
- **Why, measured:** the distilled potential carries essentially NO
  positional information at this range. Over 1741 frames,
  |corr(potential, position)| <= 0.095 on every channel, and the
  top-decile-potential frames sit 238 units from the overall centroid
  in a 2000-unit spread. Prominence goes as 1/distance, so a landmark
  thousands of units away has a gradient far smaller than the swing
  from turning the camera. **The policy satisfied the reward with the
  camera instead of its legs, and that was the cheapest correct
  response to the signal it was given.**
- **The differential repair does not rescue it.** Regressing the CHANGE
  in potential on the CHANGE in position along the agent's own
  trajectories (differencing should cancel a shared camera state):
  pooled over 2542 pairs, R^2 = 0.0094, permutation p = 0.0025. Real
  but negligible, and the recovered direction is dominated by ALTITUDE
  (+0.82 on the vertical channel) -- climbing improves the view --
  rather than by approach.
- **The law this generalises to:** a visual-prominence potential has a
  usable gradient only within a neighbourhood of the referent whose
  scale is comparable to the current distance to it. Far outside that,
  it degenerates into an orientation signal, and an agent will satisfy
  it by aiming rather than travelling. Distilled prominence is a
  STEERING signal for a referent already close; it is not a
  navigation signal for one across the map. Anything built on it needs
  a second term that pays for locomotion, or a referent that grows as
  the agent moves.
- **Ring 1 agrees.** Fresh boots, pixels only, 3000 decisions, n=4 per
  arm: both reached the world 4/4, 0 stars, 0 scene changes. Arm B
  moved LESS on a fresh boot too -- median max displacement 1308 vs
  1906, median path 22098 vs 43637 -- which is the practice diagnosis
  showing up in the ring that counts. Cited against the frozen
  scripted BASELINE (.800 castle entry, 2026-08-08), not a re-run.
- **What is NOT refuted:** every stage before the potential worked and
  is reusable — recognition, naming, grounding-as-filter, the
  landmark/target split, spread-based referent selection, and
  distillation at Pearson 0.94 for 4.2 ms per vec-step. The failure is
  specific and located: the quantity chosen for the referent does not
  vary with position at the distances involved.

## Operational traps (binding; each cost hours)

- The SM64 title screen ANIMATES: velocity-band in-world detection is
  unfixable. Fixed prologue + START/A-on-static-UI is the working
  menu escape; intro cutscene costs ~200 ticks after file-click.
  Game-over returns to animated title: reprologue guard mandatory.
- UI clicking must happen from a pinned/known cursor position;
  file-select cursor is free-moving, persists on release,
  edge-bounded, full-deflection crossing <20 ticks.
- Windows os.replace fails while a reader holds the file: every
  cross-process write is best-effort try/skip, except durable
  ledgers, which go through the single-writer journal (options.py).
- TaskStop/kill does not kill bash trees; WMI Terminate on
  cmdline-matched processes; always check survivors.
- Never edit a bash script while it runs. Never pipe long jobs
  through grep/tail without `> log 2>&1` to a file first.
- 2080 Ti is the monitor GPU: select 4090s by NAME, always.
- One native-process lease at a time was the fleet rule; revisit
  deliberately (M0), never accidentally.
- VLM judge sampling: temp 1.0 / top-p .95 / top-k 64 (greedy
  degenerates); thinking budget high; never assert Mario's location
  in a prompt; put map facts as text beside frames.
- Level transitions are ACTIONS (contact-commit), never walkable
  space.
- Live-run discipline: standing STOP file honored by harnesses; no
  live fleet run without Asav's explicit go.

## Process lessons (why v3's process section is 10 rules)

- Sessions 24-26 spent their entire budget on ceremony: three FOSC
  attempts died in line-ending validation, commit-shape validation,
  and a preflight guard — zero models trained. Preregistration +
  immutability + audit law consumed the program.
- External-review loops (Sol rounds) without a stopping rule ate
  whole sessions; review is the owner's call, never a standing gate.
- Committing run evidence bloated the repo to 12k tracked JPGs and
  657MB of history. runs/ is local, period.
- Documents accreted law until no action was legal. Docs update by
  replacement; dead law is deleted, not amended.
