# One on SM64

The persistent save holds one of 120 stars, Behind Chain Chomp's Gate. No new star. On November 18 One was given three
things and one of them survived its measurements: a memory of places that says how far from power-on a frame lies and is
not fooled by the moat. The follower built the same afternoon (reach a remembered view, follow a stored life) steers a
short fork and nothing more, and is set aside. A first run that pays the plain learner for depth on that memory is the
work in hand (pilot10). Everything is under `runs/lab/One-reach/20261118/` ([NOTE.txt](../runs/lab/One-reach/20261118/NOTE.txt)
is the run log, `solid/RULE.txt` the log of the offline reads); results R714-R722 in the ledger. Built with Astra
(GPT-6.2 Astra through the Codex CLI), which wrote the exam, the physical readers and the audits that ended the follower
and the first depth signal.

The morning's work (reach as an exploration pay, the recurrent-memory bug of the rewrite and its fix, the corrected frozen
parent: 309 barred-wall visits, 57 past, 10 on to the slope, nearest 4,931 units from King Bob-omb in 48.4 body-hours) is in
this document at commit 56761635 and in R709-R713.

## What was measured on November 18 (afternoon and evening)

- The state One learns from keeps what the stick did for about a second (R714).
- The follower (R717-R720, R722). Frozen, real time, physical arrival within 100 units, commanded minus the other goal:
  at a fork (the view another body reached 1-4 s after a matching start) +0.19 against -0.01 untrained (+0.198 [0.120,
  0.303]), +0.28 on references 300+ units apart; already +0.16 after pilot3's 28 minutes and not clearly higher three hours
  later. An own earlier view: flat (+0.003 [-0.068, +0.075]). Following a stored life live (pilot9, 126 body-hours): 0 of
  287 stored tips beyond the barred wall reached in order; from outside the tip +0.32 points [-1.23, +1.90] over watched
  bodies; re-finding the life after a miss chose a frame over 300 units away four times in ten; the stored life's own pad,
  copied twice as often, changed arrival by nothing. pilot9 failed the pass line written for it.
- Why nothing moved at the wall (pilot8): a stored life that crosses it was in an actor's five-minute memory half the time
  on one actor and a tenth on another, a slope life never; a body at the wall was handed a crossing life 20 times in 82;
  handed one, it passed 5 times in 21 against 54 in 306 for free bodies.
- Travel depth, the signal pilot7-pilot9 used to choose which stored life to follow, pointed into the castle moat: its top
  1 percent lay wholly in the grounds and courtyard, two thirds under water (R721). A frame that matches nothing counted a
  tick; FAILED.md records the same sink for appearance novelty and temporal-distance novelty.
- The view as a witness of place (R721). By the 300-unit yardstick written first, nothing One computes recognises a second
  visit beyond the wall (view, trunk state, step embedding, mean token, late interaction over patches). At the resolution
  of an area it does: a view cosine of 0.80 matches 44 percent of frames beyond the wall with 94 percent of matched pairs
  within 600 units; 0.904, used until then, matches 3 percent.
- The place memory (`couch/agent/atlas.py`). Replayed over all of pilot9 with three actors sharing one store: the deepest
  1 percent of frames is 80 percent in a course in the first ten minutes and 99.5 percent after (beyond the wall 72.5
  percent against 1.4 percent of all frames); median depth beyond the wall 71 hops, wall 59, courtyard 45, Whomp's
  Fortress 41, castle inside 25, grounds 12; under water 0.2 percent of the top. Half the frames beyond the wall carry a
  depth; on the slope 30 of 999. Astra's independent replay of the earlier ring version reproduces the ranking (85 and 90
  percent in a course). Open: the store does not settle (582,186 views after 50 minutes, one frame in ten still new), and
  the thresholds were chosen on this one run.
- What depth pay would have paid on pilot9's own play, record carried through death: a wall visit that passes 4.8 hops, one
  that turns back 1.05; under water 0.41 hops a minute, standing still 0.50, beyond the wall 5.8; the minute after a death
  1.3 hops. With the record reset each life a death is followed by 16 hops: that rule is not used.

## The learner

Frames go through the frozen DINOv3 encoder and the frozen causal trunk with g6's recurrent memory; the plain policy is g6.
- `Atlas` ([the place memory](../couch/agent/atlas.py)): every distinct view any body has seen is stored once (nothing
  closer than a view cosine of 0.80 to a stored view is added). A stored view is reproduced once a frame of another life
  resembles it, and only reproduced views carry a depth: the count of hops from power-on by the shortest reproduced way,
  held within one hop of the body's own count so that a look-alike cannot be a wormhole. A view that never repeats is
  never counted and is the first overwritten. One store for all actors of a pool.
- `--deep-pay`: a body is paid for every hop deeper than its own record since power-on; the plain learner (V-trace on g6)
  learns from that, coins, stars, deaths and hits. The body's depth is written beside the telemetry (column `deep`).
- Kept in the code and off: `Goal` and `Flow` (the follower: reach a view from memory, plan with a model of what a held
  pad does to the view), stored-life following with its arms, and reach (the morning's pay; its head is still an input of
  the policy).

## Not done

No run has yet shown bodies getting further because of anything learned today. pilot10 is the first to try: 64 paid bodies
and a 32-body frozen control in the same session, 50 minutes, pass lines in NOTE.txt (17:15); a policy at this learning
rate moves little in 50 minutes, so it is a check for farming and a first sign, and the run that could move the course
yardstick is hours long. The place memory has to be bounded. Depth sees places, not the game's other progress: a hit, a
grab, a counter. The slope and everything above it have almost no depth yet because almost no body has been there twice.

## Running One

Latest launcher: [pilot10/launch.sh](../runs/lab/One-reach/20261118/pilot10/launch.sh) (learner on cuda:1, actors on cuda:0
and cuda:2, through `capped`). Offline reads of a place memory: `solid/atlas_replay.py`, `atlas_grade.py`, `atlas_pay.py`.
Course yardstick: `scripts/summit.py`. Frozen exam of the follower: `exam4.sh`, read by `scripts/reach_exam.py`.
Stop a run with `touch <run>/A*/STOP <run>/learn/STOP`. The checkpoint needs `--reach-init runs/lab/One-explore/20261118/psi_gated.pt`.

The append-only ledgers and prior evidence live under `lab/` and `runs/`.
