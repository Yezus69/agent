# One on SM64

## The objective

**Big Bob-omb on the Summit, taken by the frozen network from power-on, in real time, with no LLM and no restore.** Then the next star for less.
The save holds Behind Chain Chomp's Gate, 1/120. 0 King stars so far. The history of this file up to 11-24 morning is at commit 3190b3cb (`docs/STATE.md`
there, 590 lines); the ledger (`lab/results.jsonl`) and `docs/FAILED.md` hold every result and failed idea.

## Where it stands (11-24, card One-unify, `runs/lab/One-unify/20261124/RULE.txt`)

**0 King stars. Nobody has stood on the summit.** The leg numbers below are lock-step training reads (192 learning bodies, 64 frozen control bodies
playing the leg's start network, the same session), counted by telemetry after the fact, in game body-hours; the claim is the frozen real-time exam.

| leg (minutes) | what changed | real plank crossings a body-hour, learning / frozen control | climbs above height 2,000 (learning), best height |
|---|---|---|---|
| 1 (60) | the 11-23 recipe (depth + wonder) from L3's w1 | 0.045 / 0.041 | (not counted), 1,820 from the King |
| 2 (60) | the unified code: place pay 0.5 | 0.103 / 0.041 | 6, 2,712 |
| 3 (60) | 41-cell stick, self-imitation (unconfirmed) | 0.076 / 0.075 | 52, all by the bars' wall glitch; 2,947 |
| 4 (90) | teacher-confirmed self-imitation | 0.184 / 0.113 | 75 (69 bars, 1 plank); 3,075 |
| 5 (90) | the teacher beside the run (`TEACH=1`: confirm and place every 30 min) | 0.201 / 0.177 | 128 by 82 bodies (103 bars); 3,132 |
| 6 (90) | continuation, the teacher beside the run | 0.891 (208 crossings by 129 of 192 bodies) / 0.339 | 59 (40 bars, 9 plank); 3,000 |
| 7 (85) | continuation | 1.270 (280 by 148 of 192 bodies) / 1.499 (113 by 56 of 64) | 76 (51 bars, 8 plank); 2,917 |

**The claim (R1014): the frozen network of leg 7, in real time from power-on with no LLM (24 bodies x 20 minutes, seed 241124), beside last night's exam of
w1 (same seed):** 0 of 24 King stars (w1 0), no summit, no grab. It crosses the plank, which w1 never did (59 visits, 6 real crossings by 6 bodies, against
8 and 0), gets nearer the King (2,173 units against 4,008) and higher (top 2,508 against 1,800); 1 body above 2,000 (bar: 3, failed); parked share 0.15 and
0.21 by session (w1 0.15, 0.18); deaths 5.0 and 4.0 a body-hour against 1.8 and 2.5; frame-to-pad p95 57 ms, no late decision. Teacher tokens all session:
2.11M Astra (gpt-6.2-astra; weekly meter 93% -> 95%); Haiku about 2.6M in tests only.

- **The plank was the gate and it opened.** In the morning about one attempt in twenty reached its far end (R1007; "crossings" counted before 11-24 were
  upper bounds): bodies ran on at full speed holding one stick cell 17 to 35 degrees off the plank's axis. By leg 7 one visit in six crosses, and 148 of 192
  learning bodies crossed at least once. The frozen controls (each the end of the leg before) cross at 0.041 (w1: 2 crossings in 49 body-hours), 0.041,
  0.075, 0.113, 0.177, 0.339 and 1.419 a body-hour (leg 6's end: 107 in 75), in lock-step; frozen and in real time the end network crossed 6 times in 8
  body-hours where w1 crossed 0. The rise came over legs 4-6 (rehearsal of confirmed clips, the teacher beside the run, more training: not separated);
  within leg 7 learning no longer beat its frozen start. Crossings are counted with direction (near half of the plank, then its far end).
- **The mountain is climbed mostly by the bars' wall glitch** (51 of 76 climbs above 2,000 in leg 7; 8 by the plank, from none in the morning). On the path
  bodies dodge or meet the rolling balls, reach the hollow in the mountainside (the warp to the summit) at about 2,600, walk past it, and go over the edge
  between 2,800 and 3,132. Nobody has stood on the summit.
- **Bodies that cross the plank hover at its far end and fall back** within half a minute; two of 22 went on toward the fence opening.
- The ladder pays the castle chain and the plank where they are, a real crossing only sometimes (the reader reads the far bank's first seconds "off the
  way"), and since leg 5 the first mountain places (leg 7: 1,231 steps on to the mountain's foot, 1,012 on to the lower spiral).

## What One is now (since 11-24)

One network (`couch/agent/one.py`), resumed and never re-initialised; actors play, a learner trains every part from their tapes and publishes the
network every 30 s (`scripts/one.py`, `scripts/train.sh`). Frozen DINOv3 eyes turn each frame into tokens; the network's own eyes, a brain over 256
ticks, a memory, the policy (a stick of 41 cells: centre, 8 walking and 32 running directions 11 to 13 degrees apart; nine buttons; hold or
redraw), the critic, the credit head and the world model sit on top. Every tick teaches three things:

- **What to represent:** the world model forecasts the frame tokens 1 to 16 ticks on under the pads played, what the pads lead to (hurt, counter
  rises, death), the pay, and hindsight names the pad that led to a frame. Six small heads on the rolled latent forecast how the state will change
  1.6 s on; their disagreement is what the model does not know.
- **What is good: four general pays, each a read of the agent's own experience.**
  - *objective*: a rise of the objective counter read from the screen (`--objective-pay`, 50);
  - *depth*: getting nearer the deepest scene reached since power-on, by scene changes (`--depth-pay`; silent inside a scene);
  - *place*: a step along the goal's ladder of places (`--place-pay`). The teacher writes the ladder once from what it knows of the game (16 places
    from the castle lawn to the summit star, `runs/core/one/places/goal.json`); the network reads from each frame where on it the body is
    (`net.where`, fitted in the learner on the frames the teacher has placed); the actor tracks each body one place at a time (`Ladder`): a step on
    to the next place needs the present place read within the last 5 s of play, so a place that only looks like the next one is never paid; a step
    back costs what the step on paid;
  - *wonder*: inside the deepest scene, the model's disagreement over its typical value (`--wonder-pay`).
- **What to do:** the critic learns the pays; the credit head says which drawn pads did better than the odds they were played with and leans the
  anchor that moves the policy. `--front F` keeps the 2 minutes before every step on to a place the fleet has rarely stepped on and rehearses them
  (an eighth of a batch), as the lineage's star clips are rehearsed (`runs/core/one/kept`): a first success changes the next try.

The teacher (`scripts/coach.py`, gpt-6.2-astra, training only): `snap` picks moments of a run's play without telemetry, `ask` has the teacher place
them on its ladder (twelve 6-second stretches a call, about 1.1k tokens each), `fit` fits the reader. Its cost falls as the reader agrees: it is asked
about new ground only. The trained agent plays with no LLM: the ladder lives in the network's reader and the actor's tracker.

What is known about the teacher (R1003, R1004): it places the plank, the Chomp's bend and the trench right; it calls the field the pit's lift leads to
"the far bank" (only the ladder's order keeps that from being paid); Claude Haiku misplaces the trench and the far bank and is not a teacher.

## Next

- **The star-select screen, first.** About half of leg 7's course entries chose act 6 ("Behind Chain Chomp's Gate"), where King Bob-omb is not on the summit
  (leg 1: 1 in 7). None of the pays tells the acts apart, so the choice drifted. The next ladder should carry the star-select screen with the goal's star
  highlighted as a place, written by the teacher; the labels after it shift by one. Until then no amount of climbing gives this star to half the fleet.
- **Keep it running.** The recipe of legs 5-7 (`TEACH=1`, place 0.5, `--front 20`) resumes from `runs/lab/One-unify/20261124/leg7/learn/net.pt`; the
  teacher's cost is about 106k Astra tokens a 30-minute round (the weekly meter stood at 95% at the end of 11-24, its cap 96%; it resets Thursday).
- **From the far bank to the mountain by the game's way.** The plank is crossed now; bodies then hover at its far end, fall back, or wander the upper
  field. The fence opening and the mountain's foot (9 to 10) are the next steps of the ladder to learn by the plank route.
- **The hollow.** Bodies on the mountain path pass the hollow in the mountainside (the warp to the summit, place 12) without entering it; the loop has no
  label of the hollow or the upper spiral (12, 13) yet. Mountain frames are rare in play; the loop finds them as bodies spend longer up there.
- **The fight** has never been reached. The ladder holds its stages (14 to 16) and the star pays 50.
- **Architecture still missing next to Dreamer and MuZero:** the critic and the policy learn only from what was really pressed, never from imagined
  rollouts of the latent roll; and the place reader reads one frame (look-alikes are kept apart only by the ladder's order; a reader on the network's
  state, which holds the last 25 s, is the next step if the order is not enough).

## How to work here

- First line to the owner: the rung, the odds of a new star, what binds. One change per measurement where time allows; say when it does not.
- Look at the play first: `runs/lab/One-unify/20261124/step_sheet.py` (frames around paid ladder steps), `plank_heading.py`, the plank and the upper
  level by the way taken (`runs/lab/One-acts/20261123/plank.py`), `scripts/summit.py`.
- Grade a pay against telemetry before paying it (`ladder_read.py`: every step the tracker would pay, by walk distance). Telemetry grades and never
  picks what the teacher sees. The tracker's constants (6 s stuck jump, 5 s recency) and the teacher's "within one place" were chosen that way on 11-24.
- A claim is the frozen real-time exam (`scripts/exam.sh`), beside its start network, same seed.
- Unit tests: `~/venvs/gpu/bin/python -m pytest couch/tests --ignore=couch/tests/test_one_sm64.py` (90 seconds); the real game:
  `COUCH_LIVE=1 ... couch/tests/test_one_sm64.py`.

## Run it

```bash
TEACH=1 TEACH_ARGS="--n 72 --far 24 --round 30 --windows 120" CONTROL=1 CONTROL_TAPE=0 GPUS=1,2 \
  scripts/train.sh RUN CKPT 90 3 --depth-pay 0.5 --wonder-pay 0.01 --place-pay 0.5 --front 20 --ratio 8    # as legs 5-7 (runs/lab/One-unify/20261124/leg.sh)
~/venvs/gpu/bin/python scripts/coach.py snap --run RUN --n 192     # moments to place, picked without telemetry
~/venvs/gpu/bin/python scripts/coach.py ask --n 192                # the teacher places them (tokens and the weekly meter in runs/core/one/places/rounds.jsonl)
~/venvs/gpu/bin/python scripts/coach.py confirm --run RUN          # the teacher confirms the frontier clips the learner kept (TEACH=1 does it every round)
~/venvs/gpu/bin/python scripts/coach.py fit --ckpt CKPT --out OUT  # fit the place reading on the store (the learner also fits it live)
scripts/exam.sh RUN CKPT SEED                                      # the King exam; writes RUN/row.json
```

`train.sh` links the lineage's placed frames (`runs/core/one/places`) and confirmed frontier clips (`runs/core/one/front`, 152 at the end of 11-24) into every
run's pool. A run writes about 75 GB (three actors' tapes at 18,000 ticks and frames at 320 px); say the free disk before a launch. Stop a run with
`touch RUN/A*/STOP RUN/C*/STOP RUN/learn/STOP`. A network from before 11-24 is widened to the 41-cell stick and gets a place reader when loaded.
