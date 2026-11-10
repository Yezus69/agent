# State (2026-11-10, 13:05): the owner handed the codebase over (D065). The learner is rebuilt as ONE world-model agent trained end to end; its world model learns SM64 from recorded own play (W1) and its whole loop runs (W2). RUNNING: W3-scratch (the agent from nothing, 72 bodies) and W1-world (ends about 13:47); next the agent that starts from recorded play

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

## Evidence so far (11-10)

- W1-world (runs/lab/W1-world/20261110-124325; four recorded arms, read on a fifth; 30,000 updates, 8 per s): at 6,000
  updates the frame predicted 3 / 6 / 15 / 30 ticks ahead is off by 0.39 / 0.46 / 0.62 / 0.78 per token dimension against
  0.43 / 0.61 / 0.86 / 1.05 for 'nothing changes' and 0.42 / 0.54 / 0.75 / 0.90 with another body's pads: it predicts this
  world and the pads matter. Recorded pads: 1.43 nats per tick against 8.07 for chance.
- W2-smoke: the whole loop ran 10 minutes without a fault (two actors, 5 updates per s, weights taken up, deaths stamped).
- The tests caught one real fault before any run: the value read-out drifted off zero in float32; fixed.
- W3-scratch (runs/lab/W3-scratch/20261110-125759): fresh model, random actor, no recorded play; learner on cuda:0 (3.5
  updates per s, 23 of 24 GB - watch it), three actors of 24 on cuda:1 (1,090 ticks per s). Its first 20 minutes are its
  own control. Read: scripts/watch.py <run> [n] [--moved].

## Exactly what to do next

- When W1 ends: launch the main arm on cuda:2 - learn.py --online 1 --init <W1 fit/world.pt> --tapes b09a b33a
  --actor-after 2000 --gb 36, three actors on cuda:1 with persistent saves; card W4 to write (template W3-scratch.md).
- Read both arms every hour or two: net travel, levels and course reached, path height held, deaths, coins, stars
  (watch.py --moved; telemetry is for reads only), one sheet of frames, and a frozen read (act.py --frozen) against the
  arm's own start. Judge by play, not losses.
- Not built yet, in my order: frozen reads on the real-time fleet (H5); a teacher in training (H7 allows it: the thinker's
  preferences over the agent's clips distilled into a reward head, calls falling) if curiosity alone stalls; goals the
  agent commits to; saving the learner's memory across restarts; removing scripts/one.py once its senses are moved out.
- To stop a run cleanly: touch STOP in each actor directory and in the pool directory.

## Honest odds

- A star from the new agent this week: perhaps one in five. That its curve of play rises against its own start: likely.
  1 of 120 stars so far, never learned.
