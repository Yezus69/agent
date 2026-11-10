# State (2026-11-10, 14:15): NOTHING RUNNING. The owner rejected the Dreamer-style rebuild as a known recipe at its known price (14:05); on his measure he is right - 1.1 M played ticks before the first body went through the castle door (R558), and imagination made the copied policy worse within 20 minutes (R557). Both arms stopped by me. Next is thinking, not a launch: where sample efficiency comes from and what of it can be built under H1-H7

## The owner's direction (his words, 11-10)

- 12:20: "are you sure the compute you are spending is worth spending" - and the bar: true learning, the next star cheaper
  than the last, an understanding of the world (gravity, physics), persistence toward a goal, nothing brittle, every part
  a learning signal, action choices that improve as it plays. He then stopped the two running pay-sense runs (D064).
- 12:30, D065: "This codebase is yours: what it's for and how it's built are your call, and you'll keep building on it.
  ignore all of the questions and lab stuff. we want a real solution, a true general game playing agent. that could learn
  any hard games. test bed is sm64 for now".
- 14:05, after my report: "why are you trying to solve a problem same ways others have tried and failed? there exist no
  solution to this problem and you need to solve it. our agent needs to be extremely sample efficient ... we did get a star
  once before with LLM but that shit was expensive ... dont waste your and my time".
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

## Stopped, and exactly what to do next

- **R557, W4-main (from the recorded-play fit): the learner made the copied policy worse.** Within 20 minutes of
  imagination moving the actor the bodies stood still 0.6-0.7 of the time (0.13-0.17 before), A and Z held; course time
  stayed at the weak copy's level. Likely cause, not yet tested: a strictly positive curiosity bonus that standing and
  pressing also earn, and a critic still climbing (v_int 32 to 451) while it steered the actor.
- **R558, W6-scratch: the sample cost is the finding.** 1.1 M played ticks (32 body-hours) to the first castle entry, 2.75 M
  before a fifth of the time was inside; restarted from power-on the skill was slow again. A person: under a minute.
- Networks kept: runs/agent/main/pool, runs/agent/scratch/pool (world.pt). The code stays in the tree; the world model
  itself is sound (R554) and may be a part of what comes next. Do not relaunch these arms as they are.
- **Next, before any code or run:** an answer with numbers to where a player's sample efficiency comes from (priors,
  remembering a single experience, goals understood from what the game shows, practice aimed at what just failed) and
  which of it can be built under H1-H7 - including why the LLM-taught stars of 11-05 (R402-R405) worked and what made
  them expensive. State for any proposal the played ticks a named skill should cost, against a person and against R558.
- To stop a run cleanly: touch STOP in each actor directory and in the pool directory.

## Honest odds

- With what exists today: no route to beating the game. 1 of 120 stars so far, never learned.
