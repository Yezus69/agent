# State (2026-11-10, 14:00): the owner handed the codebase over (D065). The learner is rebuilt as ONE world-model agent trained end to end. From nothing it learned to enter the castle in half an hour by curiosity alone (R556); its world model learns SM64 from recorded play (R554). RUNNING: W4-main (from recorded play, cuda:2) and W6-scratch (from nothing, cuda:0), six actors on cuda:1, both until stopped

## The owner's direction (his words, 11-10)

- 12:20: "are you sure the compute you are spending is worth spending" - and the bar: true learning, the next star cheaper
  than the last, an understanding of the world (gravity, physics), persistence toward a goal, nothing brittle, every part
  a learning signal, action choices that improve as it plays. He then stopped the two running pay-sense runs (D064).
- 12:30, D065: "This codebase is yours: what it's for and how it's built are your call, and you'll keep building on it.
  ignore all of the questions and lab stuff. we want a real solution, a true general game playing agent. that could learn
  any hard games. test bed is sm64 for now".
- Kept: his hard constraints H1-H7 (AGENTS.md). Set aside: the protected question, cards as a gate, verdict classes. Kept as
  habits: a frozen copy beside every learner, play looked at before a number is believed, nothing deleted, a pay or a
  sense scored offline before a run. The launcher is still how a script that trains or plays must start:
  scripts/lab.py launch <card> --override D065 (cards now carry charter c4e53746f436; a run may last up to 240 h).

## Why the rebuild

- Until noon the learner was one linear layer on a frozen network inside 3,500 lines of pay rules (scripts/one.py). It
  maximised any pay within an hour and every pay was cheapest off the path (R538-R553; memory project-told-vs-seen). It
  could not learn the world, carry a skill to the next star or keep a goal.
- The record (runs/review_2026-10-25/CATALOGUE.md A02, A05, A44, A48): world-model agents were tried four times and never
  trained past 17,289 updates; the published method needs millions. This box now plays 1,000-2,600 ticks a second.

## The agent (couch/agent/world.py, scripts/learn.py, scripts/act.py, scripts/watch.py; couch/tests/test_world.py, 8 tests)

- Eyes: frozen DINOv3 tokens (15 x 20 x 64 per frame) and six numbers read off the screen (health, lives, coins, stars).
- World model (98 M parameters, size M): a recurrent latent state (2,048 deterministic + 32 x 32 categorical) that predicts
  the next frame's tokens, reward and whether the life goes on, from the pad. A tick whose frame is missing is filled from
  the prediction, so recorded play with a frame every third tick and late frames in real time both work.
- Actor and two critics learn in imagination: 15-tick rollouts inside the world model from every remembered moment (the
  practice the constraints allow in place of restores), lambda returns, gamma 0.997.
- Reward, only what the agent senses: a new star 1.0, a coin 0.02; a death ends the value horizon. Curiosity: the
  disagreement of eight predictors of the next frame's embedding, its own critic, weight 0.3. No hand-made pay, no place
  sense, no telemetry in the loop.
- Memory (learner GPU): newest play, a fair sample of all play ever, and every segment that led to a star.
- Actors (act.py) play with the published policy, stamp deaths, coins and stars on the tick they happened (60 s held back)
  and write 250-tick chunks; the learner (learn.py --online 1) takes them in, updates, republishes every 30 s.
- With --tapes the world model also learns from recorded own play and the actor copies its pads (own replay, H3): the new
  actor then starts as the old policy and is improved from there.

## Evidence so far (11-10; R554-R556)

- **The world model learns this world (R554, W1-world).** Fit on four recorded arms, read on a fifth: after eight frames
  and then only the pads, the frame predicted 3 / 6 / 15 / 30 ticks ahead is off by 0.31 / 0.38 / 0.52 / 0.67 per token
  dimension against 0.43 / 0.61 / 0.86 / 1.05 for 'nothing changes' and 0.44 / 0.57 / 0.80 / 0.97 with another body's
  pads. Recorded pads 1.05 nats a tick (chance 8.07). 30,000 updates in 63 minutes.
- **From nothing, curiosity alone (R556, W3-scratch; training-time play, looked at on a sheet).** Random pad, no recorded
  play: no body of 72 left the castle grounds in the first 20 game-minutes; by minutes 30-56 they spent 17-29 percent of
  their time inside the castle, 29 of 72 had been in, and the courtyard appeared from minute 40. Net travel per 30 s
  median 930 to 1,020-1,180.
- **The copied actor is a partial copy (R555, W5-start).** Frozen from power-on at 10,000 updates: castle, course and
  courtyard reached, at about a quarter of the old policy's course rate (0.05-0.09 against 0.27-0.30) and twice its
  deaths. At 30,000 updates its pad habits match the old policy's (the main arm's start; not yet read frozen).
- The tests caught one real fault before any run (the value read-out drifted off zero in float32). A resumed learner ran
  a 4090 out of memory (checkpoint copy left on the GPU); fixed.

## Running, and exactly what to do next

- **W4-main** (runs/lab/W4-main/20261110-134729; state in runs/agent/main/pool, saves in runs/agent/main/saves): from
  W1's weights, a quarter of updates on the recording at first (falling to none by update 200,000), critics 2,000 updates
  before imagination moves the actor; learner cuda:2 (7 updates per s, 64 of 72 GB), three actors of 24 on cuda:1.
- **W6-scratch** (runs/lab/W6-scratch/20261110-135125; state in runs/agent/scratch/pool): W3-scratch continued on the
  same code; learner cuda:0 (5 updates per s, 22 of 24 GB - watch it), three actors on cuda:1 (130 ms per tick with six).
- Both run until stopped: touch STOP in each actor directory and in the pool; a relaunch of the card resumes the network.
- Read every hour or two: scripts/watch.py <run> [n] --moved (levels, course share, net travel, path height held,
  deaths, coins, stars; telemetry is for reads only), one sheet of frames
  (runs/lab/W3-scratch/20261110-125759/read/new_sheet.py), then a frozen read of the pool's world.pt (card W5-start is the
  template) against the arm's start. Judge by play, not losses.
- Not built yet, in my order: frozen reads on the real-time fleet (H5); a teacher in training (H7 allows it: the thinker's
  preferences over the agent's own clips distilled into a reward head, calls falling) if curiosity stalls short of a star;
  goals the agent commits to; saving the learner's memory across restarts; moving the senses out of scripts/one.py and
  deleting the old learner.

## Honest odds

- A star from the new agent this week: perhaps one in five. That its curve of play rises against its own start: likely.
  1 of 120 stars so far, never learned.
