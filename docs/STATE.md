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
| **Stays out of the moat** | moat share 0.32 after 55 paid minutes; 0.65 for its start, 0.62 for the head (R891) | 0.47 of in-play time frozen, 0.33 after 45 paid minutes (R890) | `moat_share` |
| **Enters Bob-omb Battlefield** | **11 of 24** after 55 paid minutes; 4 for its start, 6 for the head, 3 to 8 over nine earlier exams (R891) | 26% of bodies in 15 minutes frozen, 45% after 45 paid minutes (R890) | `bodies_playing_bob`, `bob_visits_per_bh` |
| Reaches the barred gate | 22 contacts paid; 10 and 17 | 17 contacts a session frozen, 104 paid (128 bodies, 15 min) | `wall_visits` |
| **Passes it** | 2 of 22 paid; 0 of 10 and 2 of 17; 5 passes in 264 starts | 3 passes in 234 contacts paid, 1 in 127 frozen (R890) | `past_wall` |
| On the slope beyond | 0 | 2 touches in the paid run | `slope_after_pass` |
| Stands on the summit | never | never | `summit_visits` |
| Grabs the King | never | never | `grabs` |
| Saves the star | 0 | 0 | `--exam`: `king_star_saved_bodies` |

**Odds of the King star in the next session: under 2%.** The summit and the three throws have never happened once. What
moved on 11-21 is the bottom of the ladder, which nobody had measured: the lineage head swam in the castle moat for 62% of
its exam, and 17 of its 24 bodies never entered the castle (R885).

## What One is now

One network (`couch/agent/one.py`), resumed from the lineage head u151196 at `runs/core/one/head.pt`. Frozen DINOv3 eyes
turn each frame into tokens. The network's own eyes, a brain that reads 256 ticks back, a memory, a policy (stick, nine
buttons, hold or redraw), a critic, a world model and a depth read sit on top. Actors play and write tapes; the learner
trains every part from the tapes and publishes the network every 30 seconds.

Every tick of play teaches something, in three jobs:

- **What to represent (eyes and brain).** From the state and the pads that were executed, the forecast predicts the frame
  tokens 1 to 16 ticks ahead, whether a hurt, a counter rise or a death falls in those ticks, and where in the game the
  body is. From a later frame, hindsight says which pad was drawn.
- **What is good (the depth read, then the critic).** The depth read is learner-side and sees 3 seconds of frames and no
  clock. It says how many scene changes since power-on and how long into its scene a view lies (a scene change is a dark
  run of three ticks). The deepest 5% of views normally seen at least 30 s into their scene are the frontier; so is any
  objective. Its third output is the discounted chance of reaching the frontier in this life (lead 2,000 ticks). A death
  is worth what the next life's first view is worth, so dying costs the way back and no more.
- **What to do (policy).** `--depth-pay` pays the change of that chance, as an effective time, from tick to tick. A loop
  returns what it paid, standing still pays nothing, and the moment after a death can never be the frontier. The reward
  teaches the policy and critic; the anchor (weight 1) ties them to the brain.

A restart is a power-on for the network: its view and memory are cleared, in the actor and in the learner (commit
8a0cc8b4). The paid checkpoint of 11-21 (`runs/lab/One-dense/20261121/live2/learn/net.pt`) was trained before that and is
worse than the head at the title and file-select screens; it is evidence, not the lineage head. Counters are not a drive (owner, 11-21). Hurt and death prices exist as flags and default to zero: a death is
already priced by the way back.

Not built: nothing reads the brief, and no teacher is in the tree. The forecast does not yet pick a pad: its pad-specific
part of the paid read's change correlated 0.10 with what followed (bar 0.2), so that pull was removed (R888).

## Measured on 11-21, evening (card One-dense, `runs/lab/One-dense/20261121`)

| What | Result | Record |
|---|---|---|
| Where the head's exam goes | 62% of ticks in the moat, 8% in the castle, 15% in the course | R885 |
| What can mark the frontier | travel time cannot (the remote moat is as late as the course); scene changes since power-on can: grounds 1, castle 2, course 4 | R886 |
| The depth read on a tape it never saw | frontier all in the course; way there: moat 6,973, dry grounds 5,412, door 4,146, castle 1,711, painting room 1,538, course 265-407 effective ticks; into the moat -471, out +259, standing still -4 | R888 |
| The forecast's outcome targets, held out | hurt within 1.6 s 10% under the base rate, death 66% under; pads add nothing offline, 9.5% for hurt on the paid run's own tapes | R888, R890 |
| Paid run against two frozen control actors, 55 min | bodies entering the course per 15-minute session: 41, 46, 57 of 128 paid against 35, 26, 33 frozen; in-play moat share 0.45, 0.41, 0.33 against 0.53, 0.46, 0.47 | R890 |
| The frozen exam after that run | entered the course 11 of 24 against 4 for its start (Fisher 0.06) and 6 for the head; moat share 0.32 against 0.65; by moving time 31% of the exam in the course against 13%. And a regression: 17.7% of the exam at the title and file-select screens against 1.0%, 4 bodies stuck there | R891 |
| A restart was not a power-on | frozen bodies spent 36% of the next session at the title and file-select screens against 7%; fixed | R890 |
| Fits that failed | a fastest-ever by an asymmetric loss on bootstrapped values (four ways); a frontier mark that rises faster than it falls; a count of every scene change with no 30-second rule; the forecast picking the pad | `docs/FAILED.md`, R888, R889 |

## What is known about the gate and beyond

- Crossings are luck along one heading: the pushes before the 25 recorded crossings are as scattered as before turn-backs
  (R840). Holding a direction for half a second does give control: 47 to 56% land in the stick's sector, chance 12.5%.
- By the third session paid bodies reach the gate six times as often (104 contacts against 17) and over the run pass it no
  more often per contact (3 in 234 against 1 in 127, R890).
  Inside the course the paid read is flat: the frontier is "well into the course", so nothing yet pays the far side of the
  gate over the near side. On the head's exam the 2 passes read +84 and the 15 turn-backs -28 with no pass in the fitted
  tapes (R888); two is too few to lean on.
- No code told a turned camera from new ground (R845), so every novelty pay found a sink: camera turns, the start area, the
  moat, re-entering the course (R842, R844, R881). Travel time alone has the same sink (R886).
- Paying rarity of place moved bodies to the mountain's foot and they did not climb; the effect lived only while paid
  (R510 to R513).
- Steering to a remembered view moved what the body saw and not where it stood (R874 to R876).

## Next

1. **Keep paying, for hours, from the paid run's checkpoint.** The curve was still rising at minute 55. It decides whether
   the course rung saturates and whether the frontier then tightens inside the course by itself (the deepest 5% moves in as
   more bodies get there). Read it per session beside two frozen control actors, then by exam.
2. **The gate.** If passes per contact stay at 1%, the read needs resolution inside the course: a second chance with a short
   lead (about 200 ticks) beside the long one, graded first with `scripts/depth_read.py` on gate contacts.
3. **Knowledge to action.** On the paid run's own tapes the pads explain 15% of the frame forecast at 1.6 s and 9.5% of
   the hurt forecast. Ask the forecast for a quiet target (a scene change within the horizon, the short-lead chance) and
   rerun the choice test of commit ae9f6c61 before any pull on the policy.
4. **The brief.** The one place a teacher fits without pointing: which of the deepest views count as the frontier. A few
   calls per new frontier, none at play.

## How to work here

The owner, 11-21: "over longer horizon LLMs loose focus and drift from the core problem and objective."

- First line of a session to him: the rung it works on, the odds of a new star, and what binds.
- One change per measurement. Delete before adding. No reward term per symptom, no counter as a drive, no hand-written
  behaviour, no teacher that points.
- Read where the time goes before designing (`moat_share`, `castle_share`, `bob_share` in `scripts/summit.py`).
- Offline on recorded play first (`scripts/depth_read.py` grades the depth read against telemetry on a tape it never saw).
  Then a 3-minute smoke of the exact command, then live against a same-session control with two actors an arm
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

A run's pool holds its tapes (19 KB a tick: 17 GB an actor at the default ring), the published network and a link to the
lineage's kept objectives; it lives on disk under the run, not in `/dev/shm`. Stop a run with
`touch RUN/A*/STOP RUN/C*/STOP RUN/learn/STOP`. `train.sh` switches every game off and on again each 15 game minutes, so a
tape always holds a power-on to count scene changes from. A learner resumed from a checkpoint keeps that checkpoint's
owed replay (`budget`): after a fit at `--ratio 40` it runs flat out. A tape from before 11-21 that kept its frame tokens
can be linked into a pool: it teaches the forecast and the depth read, anchors the policy to the network as loaded and
gives no policy credit.
