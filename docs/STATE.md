# State (core, 2026-11-10 noon): every pay tried is maximised at its cheapest point, never on the path. True height: a dash up a dead-end face (R548, corrects R538/R544). Pixel new ground: the camera (R543, R549). The learner follows its pay within an hour; no pay yet means the path. RUNNING: O114-cells and O115-nocam, both end about 13:25

## The owner's direction (his words)

- 11-10, D063: "Build the critic that sees minutes ahead as the next step." and "significantly increase our odds of getting
  stars ... stay focused on fixing the core system". The D062 line continues: one mechanism, no LLM, judge or teacher (H7),
  the same code for every star; stars are the measure.
- Odds given and kept: a learned new star this session a few percent (none so far).
- 11-10 12:20, mid-run: "are you sure the compute you are spending is worth spending" and the bar as true learning: the
  next star cheaper than the last, an understanding of the world (gravity, physics), persistence toward a goal, nothing
  brittle, every part a learning signal. Answered: not sure, and for O114/O115 mostly no. NOTHING NEW IS LAUNCHED until he
  says what next; the question of the thinker as judge (asked 11:15) is also open.
- Offline after the launch (runs/lab/O116-reach/20261110-121217/read): the pay O114 and O115 share (rarity capped at 5)
  puts recorded path lives at a median 83rd percentile of life pay; uncapped rarity or visit counts put them at the 98th.
  The token-matching comparator missed its bars (R551). Score a pay offline before any round.

## The ground, for evaluation only (looked at on 11-10; runs/lab/O113-told3/20261110-093326/read/where_stood.png)

- The path winds round the mountain: a landing at about 1,640 (x 2,600, z -2,500), then 1,800-2,000 at x 5,300, 2,000-2,400
  along z -6,300 to -6,900, 2,683 at x 460, z -5,260, where an alcove warps to 3,835 near the top (x 1,680, z -5,520). One
  body took that warp, in O106-told; frozen play and the 11-09 runs reach 2,334-2,741 on the path.
- East of the 909 plateau a steep grass face (x above 7,300) rises to a fence at 1,870 and is a dead end.
- Read reach with scripts/climb_read.py path_held_5s (height held 5 s at x under 7,000, warps). Never the any-tick peak,
  and not 'within 5,000 of the summit' either: that radius took the east face for the mountain.

## What was found on 11-10 (R530-R549)

- **The critic (R534).** Far (couch/agent/far.py): three layers of 1,024 on the trunk state, the life's record and the
  sense now; values at 10, 33, 200 s. Its worth is a short trace: agreement of the credit-weighted gradient across held-out
  groups, deep / linear / none 0.213 / 0.191 / 0.131 at trace 0.5, 0.128 / 0.090 / 0.087 at 0.8, about 0.01 at 0.99.
- **Place senses (R533, R542).** Still (closed form) and Place (a small net copying it; runs/lab/O105-spot/20261110-080154/
  fit/spot.pt key place): place across lives 0.93 / 0.98 against 0.89 for pooled tokens. A first-person look still reads as
  a new place, and so does turning or zooming the camera while walking.
- **True height is the wrong pay (R538, R544, R548; oracle, quarantined).** Paid for rises of the life's record of height,
  the learner left the path within an hour and ran up the east face: 99 percent of its ground ticks above 1,200 are there,
  151 of 155 such lives fell back within 4 s, none held 1,400 on the path, none stood above 2,000 in 247 lives. Raising the
  layer's cap from 3.0 to 6.0 changed nothing (28 of 180 lives above 1,600 against 8 of 67). What these runs show is that
  the pooled learner maximises a pay it can see, fast and in every process; they do not show it climbing the route.
- **Pixel new-ground pay is farmed through the camera (R539, R543, R549).** Sustained rarity: stands in first person. Ground
  new to this life, in the still sense and in the place sense: holds C-up and C-right while walking (C-up 0.17 to 0.60 of
  course decisions, pressed on 57 percent of ticks against the twin's 18), 1.2 percent of course ticks on the mountain
  against 4.4. Five tries to make a sense blind to the camera failed (R536, R542, R545).
- **R530:** the 11-09 pay gave climbing lives nothing, so R526-R529 said nothing about the learner.
- **My faults today:** called an airborne 4,198 the summit; read a dead-end face as the mountain for five hours because I
  had not looked at one sheet (R548); a scratch script starved two runs for 22 minutes; a name collision killed two
  launches at tick one (R546, R547); the critic trainers of O112/O113 died of GPU memory at minutes 42 and 50 (fixed: the
  trainer no longer keeps a second copy of its data).

## Running, and exactly what to do next

- O114-cells (oracle, quarantined; 5 x 24): the same new-ground pay on a perfect place sense - the true position of the
  ground last stood on (--oracle-place 400, couch/agent/far.py true_place; start memory scripts/true_mem.py). Asks whether
  a place pay sends this learner up the path at all when no camera can move the sense.
- O115-nocam (diagnostic, per-game knowledge, never the mechanism; 5 x 24 + twin): O112-plain's pixel pay with the four
  camera buttons never pressed or credited (--pad-off 3,4,5,6). Asks whether the camera is the only hole.
- Read both at the end: path_held_5s lives above 1,400 / 1,600 / 2,000 / 2,600 and share of course ticks on the path above
  1,400 against frozen play (O112-plain's twin, O103-dump b09 arms, O115's own camera-off twin); the map
  (read/map.py beside O113-told3) and one sheet of the highest life before any number is believed.
- Built and not yet run: --pay-nodes (count-based place pay: a place new to this life pays one over the root of all
  lives' body-seconds there; scripts/one.py Nodes). Then nothing, until the owner answers.
- Beside live runs: twelve processes leave 18 GB of RAM and no swap; a smoke card for any new play-loop wiring.

## The mechanism (scripts/one.py Bouts, Dump, OwnRecord, Fresh; scripts/far_train.py; 30 plumbing tests)

- Held decisions, pooled steps written as far as groups of bodies agree (11-09). Flags: --far (credit r + g V(next) -
  V(now) from the critic the trainer republishes), --pay-own (rises of the life's record on the pay sense), --pay-new (ground
  new to this life x rarity), --novelty-space still|place --spot, --dump; diagnostics --oracle-up, --oracle-place, --pad-off.
- Offline: far_fit.py (fit + agreement read), spot_fit.py (place senses), pay_read.py (a sense as a pay against truth).

## How to run, weights and data

- O114-cells.md / O115-nocam.md are the templates. Twelve processes of 24 bodies fit at 105-118 ms per tick; trainers on
  cuda:0 / cuda:1 at --rate 2. A script that trains must go through a card.

- Start of every arm: runs/lab/O56-three/20261108-013218/merged (net.pt, writer.pt); the trunk state is 384 wide.
- O103-dump (runs/lab/O103-dump/20261110-043217, 99 GB): an hour of frozen held-pad play, nine arms, tokens + states + pads
  + pay + positions.

## Still true

- 1 of 120 stars, never learned; no rung passed. Nothing has stood within 2,480 of the summit; the boss is untouched.
