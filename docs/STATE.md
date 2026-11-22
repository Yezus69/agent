# One on SM64

## The objective

**Big Bob-omb on the Summit, taken by the frozen network from power-on, in real time, with no LLM and no restore.**
Then the next star for less. Today: **0/24** on the exam, 0 of 264 starts over eleven exams (R877, R882, R891). The save
holds 1/120, Behind Chain Chomp's Gate.

The exam is `scripts/exam.sh RUN CKPT SEED`: 24 bodies, 20 minutes each from power-on with the one-star save, 10 Hz, one
exam at a time on this host.

## The ladder

The star is the last rung. Work on the first rung that fails, name it before building, and judge the work on that rung.

| Rung | Frozen exam, 24 starts x 20 min | In lock-step play | Read in `scripts/summit.py` |
|---|---|---|---|
| Stays out of the moat | moat share 0.32 after 55 paid minutes; 0.65 for its start, 0.62 for the head (R891) | 0.47 of in-play time frozen, 0.33 after 45 paid minutes (R890) | `moat_share` |
| Enters Bob-omb Battlefield | 11 of 24 after 55 paid minutes; 4 for its start, 6 for the head, 3 to 8 over nine earlier exams (R891) | 26% of bodies in 15 minutes frozen, 45% after 45 paid minutes (R890) | `bodies_playing_bob`, `bob_visits_per_bh` |
| **Reaches the barred gate** | 22 contacts paid; 10 and 17 | 17 to 80 contacts a session frozen (128 bodies, 15 min, R890) | `wall_visits` |
| **Passes it** | 2 of 22 paid; 0 of 10 and 2 of 17; 5 passes in 264 starts | 3 passes in 234 contacts paid, 1 in 127 frozen (R890) | `past_wall` |
| On the slope beyond | 0 | 2 touches in the paid run (R890) | `slope_after_pass` |
| Stands on the summit | never | never | `summit_visits` |
| Grabs the King | never | never | `grabs` |
| Saves the star | 0 | 0 | `--exam`: `king_star_saved_bodies` |

**Odds of the King star in the next session: under 2%.** The summit and the three throws have never happened once.

The two top rows moved on 11-21 in one exam (11 against 4 entrants, Fisher 0.06, not replicated), from a checkpoint that
also came out worse at the title and file-select screens. **From the course's entrance on, One has no signal:** what
looked like one on 11-21 was a clock (R895), and it is removed.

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

## Next

1. **A signal inside a scene.** Before a live minute, any candidate passes three checks on a tape it never saw
   (`scripts/depth_read.py` prints them as `same_place` and by zone): the same 400-unit cell reads the same early and
   late in a visit; a hurt or a counter rise does not move it; remote corners do not outrank the route. Where it can
   come from: a place code that a turned camera and the gauges cannot move (R845 is the bar it failed); the first
   success, which the kept objectives already turn into a way there. A teacher ranking the agent's own views is a
   measured idea (R637 to R641), not a new one: it needs the same three checks and the lessons of that run.
2. **Dodging.** The forecast already learns hurt and death under the pads played; no price uses a hurt. Measure
   `--hurt-cost` beside the scene pay: hurts per minute in the course against a frozen control.
3. **Confirm course entry on the clean read**, if wanted: 55 paid minutes from `h1/net.pt` beside two frozen control
   actors, then the exam against 4 of 24, menus under 5%.
4. **Knowledge to action.** On the paid run's own tapes the pads explain 15% of the frame forecast at 1.6 s and 9.5% of
   the hurt forecast. Rerun the choice test of commit ae9f6c61 before any pull on the policy.

## How to work here

The owner, 11-21: "over longer horizon LLMs loose focus and drift from the core problem and objective."

- First line of a session to him: the rung it works on, the odds of a new star, and what binds.
- One change per measurement. Delete before adding. No reward term per symptom, no counter as a drive, no hand-written
  behaviour, no teacher that points.
- Read where the time goes before designing (`moat_share`, `castle_share`, `bob_share` in `scripts/summit.py`).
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
and a depth read fitted under the scene-count rule. `runs/core/one/head.pt` has no fitted depth read, and
`live2/learn/net.pt` (55 paid minutes) was trained under the clock and before the restart fix: evidence, not a parent.

A run's pool holds its tapes (19 KB a tick: 17 GB an actor at the default ring), the published network and a link to the
lineage's kept objectives; it lives on disk under the run, not in `/dev/shm`. Stop a run with
`touch RUN/A*/STOP RUN/C*/STOP RUN/learn/STOP`. `train.sh` switches every game off and on again each 15 game minutes, so a
tape always holds a power-on to count scene changes from. A learner resumed from a checkpoint keeps that checkpoint's
owed replay (`budget`): after a fit at `--ratio 40` it runs flat out. A tape from before 11-21 that kept its frame tokens
can be linked into a pool: it teaches the forecast and the depth read, anchors the policy to the network as loaded and
gives no policy credit.
