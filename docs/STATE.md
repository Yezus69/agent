# One on SM64

## The objective

**Big Bob-omb on the Summit, taken by the frozen network from power-on, in real time, with no LLM and no restore.**
Then the next star for less. **0/24 King stars on 11-22**, 0/288 over twelve canonical exams. The save holds Behind Chain Chomp's Gate, 1/120.

The latest experimental checkpoint played 24 bodies for 20 minutes each from power-on at 10 Hz, seed 512911. It entered Bob-omb Battlefield on 9/24 starts, passed on 0/1 gate contacts, and reached neither the summit nor the King. No pad missed its deadline in 288,000 decisions. Frame-to-pad p95 was 57.5 ms. Earlier reference exams had 4, 6 or 11 entrants, with 10, 17 or 22 contacts, on different seeds (R891). One contact is insufficient to compare crossing rates. The power-on result and its contact sheet are in `runs/lab/One-control/20261122/king/`.

**Core still runs the pre-experiment learner.** The experimental action-response policy, its chooser and all fitted weights are archived under `runs/lab/One-control/20261122/`. `candidate/base.txt` and `candidate/implementation.patch` reproduce its code in a separate checkout. In frozen lock-step play the requested motion changed relative to a shuffled fit; in the real-time exam the interval included zero. The chooser had no established benefit on held-out assignments. R911–R916 and R919 give denominators, controls and limitations. No checkpoint was promoted.

A blinded visual reviewer recognized six independently observed passages against matched failures in 17.5/18 comparisons. A read fitted on 276 separate teacher ratings scored 0.444 on those same matched tests. Eight of 32 groups mined from similar starting screens contained both a judged passage and a failure. The gameplay runs used zero teacher calls. The separate teaching study supplied no deployed signal (R915, R917). A direct policy update from those judgments also showed no gain in held-out three-second King approach (R920).

One 1,217-observation R614 star clip was recovered at the original 10 Hz. Its recorded archive and executed pads agree. Re-encoding the low-resolution frames changed the tokens, action probabilities were never logged, and hurt was unreadable. It remains in the lineage under `runs/core/one/kept/recovered/`, outside the active sampler. The default learner cannot mask that missing channel. R918–R919 and `runs/core/one/kept/provenance.jsonl` explain the verified recovery and the subsequent archival decision.

## The ladder

The star is the last rung. Work on the first rung that fails, name it before building, and judge the work on that rung.

| Rung | Frozen exam, 24 starts x 20 min | In lock-step play | Read in `scripts/summit.py` |
|---|---|---|---|
| Stays out of the moat | moat share 0.32 after 55 paid minutes; 0.65 for its start, 0.62 for the head (R891) | 0.47 of in-play time frozen, 0.33 after 45 paid minutes (R890) | `moat_share` |
| Enters Bob-omb Battlefield | 11 of 24 after 55 paid minutes; 4 for its start, 6 for the head, 3 to 8 over nine earlier exams (R891) | 26% of bodies in 15 minutes frozen, 45% after 45 paid minutes (R890); `h1` frozen 37% (142 of 384 body-sessions, R906) | `bodies_playing_bob`, `bob_visits_per_bh` |
| **Reaches the barred gate** | 22 contacts paid; 10 and 17 | 17 to 80 contacts a session frozen (128 bodies, 15 min, R890) | `wall_visits` |
| **Passes it** | 2 of 22 paid; 0 of 10 and 2 of 17; 5 passes in 264 starts | 3 passes in 234 contacts paid, 1 in 127 frozen (R890); 1 in 90 with a kept direction, 1 in 87 frozen (R906) | `past_wall` |
| On the slope beyond | 0 | 2 touches in the paid run (R890) | `slope_after_pass` |
| Stands on the summit | never | never | `summit_visits` |
| Grabs the King | never | never | `grabs` |
| Saves the star | 0 | 0 | `--exam`: `king_star_saved_bodies` |

**Odds of the King star in the next session: under 2%.** The summit and the three throws have never happened once.

**What binds first is not the map, it is what the body does with its time** (R924, frames in
`runs/lab/One-geo/20261122/frames/`). A body runs from power-on to the castle door in about 20 s. Then:
- 19 of 24 end in the moat (about a third of first falls are from the west edge of the causeway to the door) and float
  on one spot: 87 to 89% of moat frames. The body moves in water only when A is pressed, presses it on 1.6 to 2.8% of
  ticks, and 96 to 99% of its exits follow an A press. That is 62 to 65% of an exam. The pause is 1 to 3% of it.
- Inside the castle a body can push into a wall for 46 s; free, it goes door to painting in 15 s.
- In the course it takes 350 to 950 s from the entrance to the gate front, which is about 8 s of its own stitched play:
  it stands still, pushes walls and wanders. Power-on to the gate front is 310 ticks stitched (R921).

The two top rows moved on 11-21 in one exam (11 against 4 entrants, Fisher 0.06, not replicated), from a checkpoint that
also came out worse at the title and file-select screens. **From the course's entrance on, One has no signal:** what
looked like one on 11-21 was a clock (R895), and it is removed. On 11-22 no row moved (R906).

Where a session's ticks go, lock-step. The frozen start `h1` (R902, R906): about half of positioned time in the moat, 5%
to 13% with no position (menus, fades), 21% to 23% on a frozen picture. These are rates: from dry grounds a body is in
the moat within 10 s 6% of the time, and from the moat it is on dry ground within 10 s 2.4% of the time, about seven
minutes to get out. In live1's learning arms the same read 8% to 9% and 2.2% to 3.3%, with a frozen picture on 24% to
26% of ticks (R907). On live2's learning tape START was on 1.0% of drawn pads, about twice a body-minute, and the picture
was frozen on 14.7% of ticks (R900).

## What One is now

One network (`couch/agent/one.py`), resumed from the lineage head u151196 at `runs/core/one/head.pt`. Frozen DINOv3 eyes
turn each frame into tokens. The network's own eyes, a brain that reads 256 ticks back, a memory, a policy (stick, nine
buttons, hold or redraw), a critic, a world model and a depth read sit on top. Actors play and write tapes; the learner
trains every part from the tapes and publishes the network every 30 seconds.

Every tick of play teaches something, in three jobs:

- **What to represent (eyes and brain).** From the state and the pads that were executed, the forecast predicts the frame
  tokens 1 to 16 ticks ahead, whether a hurt, a counter rise or a death falls in those ticks, and where in the game the
  body is. From a later frame, hindsight says which pad was drawn.
- **What is good (the depth read, then the critic).** The depth read is learner-side and sees 3 seconds of frames. It
  says how many scene changes since power-on a view lies (a scene change is a dark run of three ticks; a 5% quantile, so
  a return counts as the scene it returns to). It is labelled on a session's first life only, from power-on to the first
  death the lives sense reports: the picture gives a later life away (the lives counter) and a return would read a scene
  deeper (R894). The frontier is the deepest scene that at least 5% of recent views lie in, from 30 s into it; so is any
  objective. The read's third output is the discounted chance of reaching the frontier in this life (lead 2,000 ticks).
  A death is worth what the next life's first view is worth, so dying costs the way back and no more.
- **What to do (policy).** `--depth-pay` pays the change of that chance, as an effective time, from tick to tick. A loop
  returns what it paid and standing still pays nothing. Inside the deepest scene nothing is paid, and leaving it costs
  the way back. The reward teaches the policy and critic; the anchor (weight 1) ties them to the brain.

A restart is a power-on for the network: its view and memory are cleared, in the actor and in the learner (commit
8a0cc8b4; on live restarts the menu share is 0.13 to 0.18 after a restart against 0.23 at the first power-on, R893).
Counters are not a drive (owner, 11-21). Hurt and death prices exist as flags and default to zero: a death is already
priced by the way back; a hurt is priced by nothing.

Not built: **a signal inside a scene** (the gate, the slope, the summit, the boss); nothing reads the brief and no
teacher is in the tree; the forecast does not pick a pad (its pad-specific part correlated 0.10 with what followed, bar
0.2, R888). A known cost of first-life labels: they thin out where deaths are frequent, which is where a frontier is.

## Measured on 11-22, afternoon (card One-geo, `runs/lab/One-geo/20261122`, bars in `RULE.txt`; no fleet, no change to the learner)

| What | Result | Record |
|---|---|---|
| The fewest ticks from power-on to a place, exactly, from telemetry | order right, moat shallow (gate front 310, moat p99 189); past the gate only +10 to +23 ticks: a hard step is a detour, not a distance | R921 |
| How late a place is reached, as the gauge-hidden read g1 gives it on tapes it never saw | past the gate 3.89 against 4.10 at its front, the slope 2.63: a fitted read is pessimistic about ground it has no frames of; 4,207 labelled rows past the gate exist and their labels are late | R922 |
| A perfect pick of a kept stick direction | 2.9 ticks of progress per 32-tick intent on dry ground (own draw 0.56), 0.2 in the moat | R923 |
| The learner's own credit on live2's tape | A drawn in the moat +0.39 sd, START -0.11 sd; A's share of moat ticks 1.4% on the tape, 1.8% in its exam, 1.6% in its parent's | R925 |
| What holds the policy | the anchor to the odds each replayed tick was played with: A stays at 1.95% at the learner's rate and at ten times it | R926 |
| The anchor tied to the published network instead | the policy moves as far with permuted advantages as with real ones: drift, not credit | R926 |
| The credit averaged before the policy moves (a head fitted by least squares on drawn-less-odds, the policy drawn to logits plus that head) | real advantages raise A on moat states 2.15% to 15-17% in 3,000 updates, permuted ones leave 1.9%; but self-referenced it drifts 0.23-0.38 nats either way, and referenced to the tape (drift 0.04-0.06) a closed tape caps it at 3.7-4.7% | R926 |

## Tried on 11-22 and taken out again (card One-intent, `runs/lab/One-intent/20261122`; code at tag `intent-2026-11-22`)

The owner's question (D080): every dense loss trains perception; where does a dense signal for behaviour come from? The
answer has three parts, each measured.

1. **Nothing can reach the policy at the pad's time scale.** The policy redraws a pad every 2.8 ticks. A later frame
   tells 0.063 nats of a freshly drawn pad at 0.1 s, 0.008 at 0.8 s and nothing after; for the few pads still held it
   grows to 0.17 at 3.2 s (R900). Hindsight, forecasts and credit had nothing to attach to. The dithering is mostly
   sampling: the stick odds themselves drift only 0.37 in total variation over 3.1 s (R909).
2. **A choice that lasts can be asked for, and it comes.** An intent was a stick direction the policy itself drew, kept
   3.2 s, taped, and withheld at random on a quarter of intents. Fed against withheld in the same bodies: 68% of ticks on
   the asked cell against 31%; the body ends in the asked 45-degree sector 24% to 29% of the time against 16.5% (R902,
   R907). Those two are the clean numbers. A probe also names the intent from the frame change better when it was fed
   (+0.15 nats at 3.2 s frozen, +0.26 to +0.36 in live1), but on withheld intents it names where the plain policy went,
   so that difference reads high. Asking, with a withheld arm, is a causal instrument: it resolves 0.7 points on a 2.4%
   rate in one run.
3. **Keeping the policy's own draw moved no rung in 55 minutes.** Pooled over directions, every transition of the ladder
   is the same fed or withheld (out of the moat, into the castle, into the course, out of the menus; R907). Beside two
   frozen plain controls, bodies entering the course a session were 19 against 37, 45 against 56, 56 against 49 of 128
   (R906). Whether a better-chosen direction would move one was left to a worth head valued at the intent's clock, and
   that is not established for this implementation: on play it never saw, one read cleared zero (+0.09, 0.02 to 0.17,
   minute 30) and the later one did not (+0.015, -0.10 to 0.14, minute 45; R908). What is plain from all of it: nothing
   One can ask for is a place.

| What | Result | Record |
|---|---|---|
| Outcome codes for "what the screen will show" | same spot turned 90 degrees against 800-1,500 units apart: 0.32 to 0.52 for token gists, the frame embedding and temporal-contrast fits (bar 0.80); within 300 against over 3,000 units 0.72 to 0.85 | R899 |
| Hindsight by lag | see 1 above; a smoothed outcome tells 0.0001 nats of a pad at every lag | R900 |
| Where the pad shows | menus 0.027 nats, moat 0.029, course 0.015, the gate 0.003 to 0.007: not a worth | R900 |
| Random tilts as intents | 311 against 296 units moved, START pressed 53% more, the intent named 7.2% of the time (chance 6.25%) | R901 |
| Scenery rarity inside the course | lowest at the gate's front (-0.08 sd), a turned view standing still its largest rise (+0.12 against +0.03 on the way in) | R904 |
| How much the screen shows what was asked | as much turning on the spot (+0.17) as travelling (+0.11), as much in the moat as on the grounds: it would pay a pose | R905 |
| The paid learner and the menus | the learning arms spent 0.18 to 0.29 of sessions 2 and 3 with no position against 0.06 to 0.13 frozen; fed and withheld intents leave the menus alike within 10 s; whether it comes with the learned weights or carries over from earlier fed intents is not separated | R906, R907 |

## Measured on 11-21, evening (card One-dense, `runs/lab/One-dense/20261121`)

| What | Result | Record |
|---|---|---|
| Where the head's exam goes | 62% of ticks in the moat, 8% in the castle, 15% in the course | R885 |
| What can mark the frontier | travel time cannot (the remote moat is as late as the course); scene changes since power-on can: grounds 1, castle 2, course 4 | R886 |
| The forecast's outcome targets, held out | hurt within 1.6 s 10% under the base rate, death 66% under; pads add nothing offline, 9.5% for hurt on the paid run's own tapes | R888, R890 |
| Paid run against two frozen control actors, 55 min (live2) | bodies entering the course per 15-minute session: 41, 46, 57 of 128 paid against 35, 26, 33 frozen; in-play moat share 0.45, 0.41, 0.33 against 0.53, 0.46, 0.47 | R890 |
| The frozen exam after that run | entered the course 11 of 24 against 4 for its start (Fisher 0.06) and 6 for the head; moat share 0.32 against 0.65. A regression: 17.7% of the exam at the title and file-select screens against 1.0%, 4 bodies stuck there | R891 |
| A restart was not a power-on | frozen bodies spent 36% of the next session at the title and file-select screens against 7%; fixed, and checked on live restarts | R890, R893 |
| The menus under that read | they read as a loss, so the pay does not teach the menu sink; `scripts/depth_read.py` grades positioned ticks only | R892 |
| Time into a scene is a clock | a 3-s view tells a visit's age from the lives counter, the health meter and the coin counter: the same map cell read 730 to 1,069 ticks deeper late in a visit; the way there fell 377 to 451 ticks per hurt and 14 to 36 per counter rise, which pays being hurt. With the gauges hidden the scene order holds and the whole course is worth about 160 ticks | R894, R895 |
| The frontier ranked by scene count alone (h1) | on tapes never fitted: moat 6,903, dry grounds 5,505, door 3,229, castle 1,536, painting room 1,271, course entrance 157, then 0 effective ticks; into the moat -674, out +264; inside a map cell the way there moves -3 ticks late against early, +1 per hurt, -9 per counter rise | R896 |
| Fits that failed | a fastest-ever by an asymmetric loss on bootstrapped values (four ways); a frontier mark that rises faster than it falls; a count of every scene change with no 30-second rule; the forecast picking the pad; time into the scene as depth | `docs/FAILED.md`, R888, R889, R895 |

## What is known about the gate and beyond

- Nothing built pays anything from the course's entrance on. live2's own read had the clock mildly: inside a map cell
  of the course its way there was 78 to 141 ticks shorter late in a visit, 29 to 61 per counter rise and 10 to 21 per
  hurt (the refit f1: 618 to 868 late, 308 per hurt), against steps of thousands on the way to the course (R898). So
  its count of bodies entering the course is the scene order's doing; its time in the course and its gate contacts (six
  times the control's in the third session) may owe something to that clock, and it passed the gate no more often per
  contact (3 in 234 against 1 in 127).
- Passes are few and uneven: one body crossing back and forth makes a session. In the two stopped runs, which are not
  results, frozen actors passed 3 of 29 contacts (d9) and 6 of 62 (another checkpoint).
- Crossings are luck along one heading: the pushes before the 25 recorded crossings are as scattered as before turn-backs
  (R840). Holding a direction for half a second does give control: 47 to 56% land in the stick's sector, chance 12.5%.
- No code told a turned camera from new ground (R845), so every novelty pay found a sink: camera turns, the start area, the
  moat, re-entering the course (R842, R844, R881). Travel time alone has the same sink (R886). Time into a scene reads the
  gauges (R895).
- Three drives have taken bodies to the mountain's foot and none climbed. Paying rarity of place: the effect lived only
  while paid (R510 to R513). A read the teacher ranked from frames of the agent's own lives: toward the mountain 14 to 16
  times as often as its frozen twin, then a stall at the foot; its peak sat in a side area and single-frame labels failed
  at the frontier (R637 to R641). True height paid, an oracle arm: bodies ran up a grass face and slid back (R538, R544).
  So a signal inside the scene is needed and has not been enough: the climb itself has never been produced once.
- Steering to a remembered view moved what the body saw and not where it stood (R874 to R876).
- Whether commitment helps at the gate is unresolved: with a direction kept 3.2 s, 4 of 415 intents begun at the gate
  were past it within 10 s against 0 of 133 withheld, too few to tell no effect from a threefold one, and the kept
  direction was the policy's own draw, which there is mostly into the bars; over the run 1 pass in 90 contacts against 1
  in 87 frozen (R906, R907).

## Next

The rung is **stays out of the moat**, and behind it the same lack everywhere: the body does not act on credit it
already has. The policy gradient follows one tick's advantage, which is mostly noise, and the anchor to the tape is what
stops that noise, so the policy cannot leave its own last 22 minutes of play (R925, R926).

1. **Averaged credit, live.** The one learner-side read that separated credit from noise (R926, third and fourth
   parts) is untested in play. The open question is its reference: the tape holds drift at 0.04 to 0.06 nats but lets
   the policy move only by exp(beta u) over the tape's own play, so it compounds only as the tape refreshes (a 22-minute
   ring drawn evenly). A 55-minute paid run beside two frozen control actors reads it. Primary, declared: A's share of
   moat ticks by session, at least three times control's by the third session; moat share; bodies entering the course.
   Harm: course entries not below control, title and menu share not above.
2. **New ground.** A fitted read charges the first bodies that reach a place it has no frames of (R922). Whatever pays
   inside a scene has to be taught the deepest lives first (rehearsed like kept objectives) or it works against the
   frontier.
3. **A teacher's coarse grading of time-ordered stretches** (R637 to R641) remains the owner's call.

Not next without a new reason: a pay on stitched time (R921), a graded arrival from a read fitted without frames of the
frontier (R922), a chooser over kept stick directions (R923), the anchor tied to the published network (R926), a second
run of the kept direction as built (R906 to R908).

## How to work here

The owner, 11-21: "over longer horizon LLMs loose focus and drift from the core problem and objective."

- First line of a session to him: the rung it works on, the odds of a new star, and what binds.
- One change per measurement. Delete before adding. No reward term per symptom, no counter as a drive, no hand-written
  behaviour, no teacher that points.
- Before anything is taught by what followed a choice, measure what the outcome tells of the choice by lag, split by
  whether the choice was still in force, beside a blind twin and a positive control
  (`runs/lab/One-intent/20261122/gate2.py`). Before a choice is given a value, show with a withheld arm that the choice
  moves what the value is made of (`intent_read.py`, `aim_read.py` and `agree_diag.py` in the same folder; they import
  the intent's code and run only at the tag `intent-2026-11-22`).
- A read of which choice was made takes its state from before the choice's first pad and is reported on choices never
  fitted. A density is counted in fixed cells or by neighbours, never over clusters.
- Read where the time goes before designing (`moat_share`, `castle_share`, `bob_share` in `scripts/summit.py`).
- Look at the frames before believing a share: `runs/lab/One-geo/20261122/look.py RUN BODY FROM TO OUT` makes a
  captioned sheet (one frame a second, with position, action, pad). One body's sheet is not a rate: the pause looked
  like a third of the moat on one body and is 1 to 3% across three exams.
- An oracle from telemetry before any fit of a potential: its order, its step at the place that binds against the
  read's jitter, and whether frames exist there. A fitted read is graded where it has had no frames.
- A change to the learner is run offline with the advantages permuted beside the real ones, and read on windows of the
  habit it could break (`runs/lab/One-geo/20261122/anchor_test.py`).
- Offline on recorded play first: `scripts/depth_read.py` grades a read against telemetry on a tape it never saw, by zone
  and inside map cells. A read that moves with a visit's age, a hurt or a counter rise is a clock, however good its
  zones look (R894 was written from zones alone and was wrong).
- Then a 3-minute smoke of the exact command, then live against a same-session control with two actors an arm
  (`CONTROL=2 scripts/train.sh ...`), and grade the running learner's read on its own tape at minute 10
  (`scripts/depth_read.py --ckpts RUN/pool/policy.pt --tape RUN/pool/A0-* --run RUN/A0`). A claim comes only from frozen
  real-time play.
- Tests run on SM64 (`COUCH_LIVE=1 ~/venvs/gpu/bin/python -m pytest couch/tests/test_one_sm64.py`, six minutes), never on a
  toy game.
- Nothing under `runs/` is deleted. Results go to `lab/results.jsonl`, failed ideas to `docs/FAILED.md`, and this file stays
  short and true. Earlier history is at the tag `pre-unify-2026-11-21`.

## Run it

```bash
CONTROL=2 scripts/train.sh RUN CKPT MINUTES [ACTORS=2] --depth-pay 0.5 --ratio 8  # learner + actors + frozen controls, then surgery and ladder
scripts/exam.sh RUN CKPT SEED                                                    # the King exam; writes RUN/row.json
~/venvs/gpu/bin/python scripts/one_surgery.py --start A --end B --tapes TAPE...  # what a run changed
~/venvs/gpu/bin/python scripts/depth_read.py --ckpts A --tape TAPE --run RUN --reference RUN...  # the depth read beside telemetry
~/venvs/gpu/bin/python scripts/summit.py [--window 9000] RUN                     # where the bodies of a run got to
```

Start a paid run from `runs/lab/One-dense/20261121/h1/net.pt`: the head after 17 minutes of offline fitting of every loss
and a depth read fitted under the scene-count rule. `runs/lab/One-intent/20261122/start*.pt` and `live1/learn/net.pt`
were built or trained with the intent's heads: evidence, not parents. `runs/core/one/head.pt` has no fitted depth read, and
`live2/learn/net.pt` (55 paid minutes) was trained under the clock and before the restart fix: evidence, not a parent.

A run's pool holds its tapes (19 KB a tick: 17 GB an actor at the default ring), the published network and a link to the
lineage's kept objectives; it lives on disk under the run, not in `/dev/shm`. Stop a run with
`touch RUN/A*/STOP RUN/C*/STOP RUN/learn/STOP`. `train.sh` switches every game off and on again each 15 game minutes, so a
tape always holds a power-on to count scene changes from. A learner resumed from a checkpoint keeps that checkpoint's
owed replay (`budget`): after a fit at `--ratio 40` it runs flat out. A tape from before 11-21 that kept its frame tokens
can be linked into a pool: it teaches the forecast and the depth read, anchors the policy to the network as loaded and
gives no policy credit.
