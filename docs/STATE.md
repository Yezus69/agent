# One on SM64

## The objective

**Big Bob-omb on the Summit, taken by the frozen network from power-on, in real time, with no LLM and no restore.**
Then the next star for less. Today: **0/24** on the exam, 0 of 216 starts over nine exams (R877, R882). The save holds
1/120, Behind Chain Chomp's Gate.

The exam is `scripts/exam.sh RUN CKPT SEED`: 24 bodies, 20 minutes each from power-on with the one-star save, 10 Hz, one
exam at a time on this host.

## The ladder

The star is the last rung. Work on the first rung that fails, name it before building, and judge the work on that rung.

| Rung | Frozen exam, 24 starts x 20 min | In lock-step play | Read in `scripts/summit.py` |
|---|---|---|---|
| Enters Bob-omb Battlefield | 3 to 8 of 24 over eight exams (R877); 6 of 24 on the unified code (R882) | 1.1 to 1.7 visits a body-hour | `bodies_playing_bob`, `bob_visits_per_bh` |
| Reaches the barred gate | 3 to 48 contacts an exam; 17 on the unified code | 0 to 6 contacts in 8 body-hours | `wall_visits` |
| **Passes it** | **3 passes in 216 starts** (1 in the eight old exams, 2 of 17 contacts in R882) | about 3 per 100 body-hours (R842) | `past_wall` |
| On the slope beyond | 0 | about 1 per 50 body-hours | `slope_after_pass` |
| Stands on the summit | never | never | `summit_visits` |
| Grabs the King | never | never | `grabs` |
| Saves the star | 0 | 0 | `--exam`: `king_star_saved_bodies` |

**Odds of the King star in the next session: under 2%.** The gate is the one rung a session can move. The slope, the summit
and three throws have never happened once, and between the gate and the King the game shows nothing a sense can read.

## What One is now

One network of 20 million weights (`couch/agent/one.py`), resumed from the lineage head u151196 at
`runs/core/one/head.pt`. Frozen DINOv3 eyes turn each frame into tokens. The network's own eyes, a brain that reads 256
ticks back, a memory, a policy (stick, nine buttons, hold or redraw), a critic and a world model sit on top. The head's
world model is untrained: every checkpoint fitted on 11-21 under `runs/lab/One-unified/20261121` started from the 11-20
network u76012 and is evidence, not the lineage.

- Actors play the game through its adapter and write tapes of what was seen and done: frame tokens, pads, screen events.
- The learner trains every part from the tapes and publishes the network to the actors every 30 seconds.
- **The eyes and brain learn from the forecast:** from the state and the pads that were executed, predict the frame tokens 1
  to 16 ticks ahead; and from a later frame, say which pad was drawn. Every tick is a target; no reward is needed.
- **The policy and critic learn from the reward:** screen events at the learner's prices. The prices are the lineage's last
  recipe: an objective pays 50, nothing else pays or costs. Until a star is taken nothing is paid, and the policy only holds.
- **The anchor ties the two:** the policy must stay near the policy that played each tape (weight 1), and that pull reaches the
  eyes and brain. Without it the forecast reshapes the state and the policy is lost (R880).

Counters are not a drive (owner, 11-21). A cost for deaths or hits with no positive pay beside it teaches waiting where
nothing hurts (11-21, runs p4 and p5). Both prices exist as flags and default to zero.

## Measured on 11-21 (diagnostics: none of this is better play)

| What | Result | Record |
|---|---|---|
| New play path against the old code | states identical, logits within 1e-5 | R878 |
| Dropping the reach inputs the old policy read | 0.17 to 0.24 nats on u151196 (0.02 to 0.04 on u76012) | R878 |
| Learner's copy of the policy the actor played | 0.002 nats with 448 ticks of warm-up; 2 nats with under 64 | R878 |
| Frozen real-time play | 0 late of 288,000 decisions at 24 bodies, frame-to-pad p95 57 ms (12 to 44 ms at 8 bodies) | R882 |
| Forecast on tapes not trained on, after 15 minutes | 0.93, 0.73, 0.63 of the copy-last-frame error at 4, 8, 16 ticks | R879 |
| What the pads tell the forecast | 1% of its error at 1 tick, 11% at 16 | R879 |
| Hindsight on the network's own play | 0.11 to 0.15 nats a drawn pad; no on/off control was run | R879 |
| Course position read from the state (linear, half the bodies) | head: R2 0.07 (grounds 0.78). The 11-20 network: 0.05 to 0.11 after 15 minutes of forecast; height 0.13 to 0.50 | R879 |
| Policy moved in five joint minutes on the head | 0.40 nats at body rate 1e-4, 0.11 at 3e-5, same forecast | R883 |
| Novelty from disagreeing forecast heads | fails: camera turns standing still read 1.25 to 1.38x | R881 |

## What is known about the gate and beyond

- Crossings are luck along one heading: the pushes before the 25 recorded crossings are as scattered as before turn-backs
  (R840). Holding a direction for half a second does give control: 47 to 56% land in the stick's sector, chance 12.5%.
- Nothing marks a crossing when it happens. No counter moves, so there is no reward, no kept clip and no credit.
- Tapes that hold frame tokens (about 175 body-hours: `runs/lab/One-depth/20261120/cap{1,2}/pool` and the runs of 11-21)
  hold at most 71 gate contacts and 2 passes; both passes are on the tape of the head's exam,
  `runs/lab/One-unified/20261121/exam-head`. The 25 crossings of R840 are on tapes without tokens.
- No code told a turned camera from new ground (R845), so every novelty pay found a sink: camera turns, the start area, the
  moat, re-entering the course (R842, R844, R881). The frozen state did hold heading (3.6 degrees) and position on familiar
  ground (260 units), and lost both past the gate (R833, R841).
- Paying rarity of place moved bodies to the mountain's foot and they did not climb; the effect lived only while paid
  (R510 to R513).
- Steering to a remembered view moved what the body saw and not where it stood (R874 to R876).

## What is missing, in the owner's order (D076)

1. A representation that keeps learning from own play. *Built on 11-21; measured over minutes, not hours.*
2. A drive that cannot be farmed. *Missing. The one tried on 11-21 failed the camera test.*
3. Credit over minutes. *Unchanged: a few seconds.*
4. One success must change behaviour. *An objective is kept in `runs/core/one/kept` and rehearsed in every batch of every
   run, untested on a real one. The folder is empty: the old vault held the brain's activations, not frames, so the
   Chain Chomp clips are no longer rehearsed. A gate crossing is not kept, because nothing marks it.*

## Next

1. **The map, for hours.** `scripts/train.sh` from the head. It decides whether the state comes to hold the course the way it
   holds the grounds (the head's position R2 is 0.78 there and 0.07 in the course; `scripts/state_read.py`). Stop rules:
   `kl_from_start` in `surgery.json`, and the first two rungs in one exam beside the head's (R882).
2. **A mark the agent gives itself for new ground, which a camera turn cannot collect.** It has to be read from the learned
   state, not from the view. Bars before building, on a tape the network did not train on, graded against telemetry: rank
   correlation with the rarity of the body's place at least 0.3 inside the course; a camera button held standing still in a
   common place reads at most 1.1x; nothing for the moat, the start area or re-entering the course; shuffled reads zero.
   Then live: gate passes per gate contact against a frozen copy, several actors an arm, about 200 contacts an arm.
3. **A crossing must stay.** Once marked it is kept and rehearsed like an objective, and its credit must reach the approach.

## How to work here

The owner, 11-21: "over longer horizon LLMs loose focus and drift from the core problem and objective."

- First line of a session to him: the rung it works on, the odds of a new star, and what binds.
- One change per measurement. Delete before adding. No reward term per symptom, no counter as a drive, no hand-written
  behaviour, no teacher that points.
- Offline on recorded play first. Then live against a same-session control with several actors an arm: the same frozen
  checkpoint read 18 and 26 course visits in two 10 body-hour sessions. A claim comes only from frozen real-time play.
- Tests run on SM64 (`COUCH_LIVE=1 ~/venvs/gpu/bin/python -m pytest couch/tests/test_one_sm64.py`, six minutes), never on a
  toy game.
- Nothing under `runs/` is deleted. Results go to `lab/results.jsonl`, failed ideas to `docs/FAILED.md`, and this file stays
  short and true. Earlier history is at the tag `pre-unify-2026-11-21`.

## Run it

```bash
scripts/train.sh RUN runs/core/one/head.pt MINUTES [ACTORS=2] [learner flags]   # learner + actors, then surgery and ladder
scripts/exam.sh RUN CKPT SEED                                                    # the King exam; writes RUN/row.json
~/venvs/gpu/bin/python scripts/one_surgery.py --start A --end B --tapes TAPE...  # what a run changed
~/venvs/gpu/bin/python scripts/state_read.py --ckpts A B --tape TAPE --run RUN   # position read from the state
~/venvs/gpu/bin/python scripts/summit.py RUN                                     # where the bodies of a run got to
```

A run's pool holds its tapes (19 KB a tick: 17 GB an actor at the default ring), the published network and a link to the
lineage's kept objectives; it lives on disk under the run, not in `/dev/shm`. Stop a run with `touch RUN/A*/STOP RUN/learn/STOP`. A tape
from before 11-21 that kept its frame tokens can be linked into a pool: it teaches the forecast, anchors the policy to the
network as loaded and gives no policy credit.
