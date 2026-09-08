# AGENT — a slow teacher, a fast body, a learner in the weights

**Status (2026-09-08): v7 is the live design and the only code in `src/agent/`.** Run it with
`python src/agent/run.py live`.

## 0. The objective

An autonomous learner enters an unfamiliar interactive 3D world, discovers what its controls do, keeps beliefs
and goals, experiments, learns from mistakes, retains useful behaviour and keeps making progress without a human
repairing rewards or writing routes. The same code must play SM64, a PC shooter, an open-world game or a fresh
Isaac Lab environment given only a per-game adapter (frames in, pad out, and a brief). No human gameplay data.
No privileged state: the agent sees frames and holds a controller, like a person on a couch. No savestates or
state restore inside the agent: a live game has none. Two RTX 4090s, 10 Hz play, learning fast enough to matter
in hours.

## 1. The principle

A vision-language model is the slow TEACHER. It is asked one question about one screen, continuously, about once
a second: which step of the mission is next, the one visible thing to go to now, its box, what to do on reaching
it, where the controlled body is, and the situation. The fast BODY turns the box into a ground point, carries it
through the world's motion between answers, and walks to it without stopping; the teacher re-detects the thing,
it does not re-choose it. On arrival the adapter's program for the thing runs (push into a door, a held jump at a
painting, a button on a menu) until the scene changes or the teacher reports the mission a step further; the
teacher then judges what it led to. The learned STUDENT is two networks trained by backpropagation from the
body's own record: the pilot (how to reach a point, and the entry skills, by hindsight) and the critic (what a
point is worth, from the mission's judged rewards). The pilot takes walks over by Thompson sampling as its
arrival rate earns them; the critic names walks when the teacher names nothing. Game knowledge lives only in the
adapter: what the game is, how its controls work, the mission a player would know before sitting down, the
programs a thing can be entered with, and the reflexes for a dialog, a menu or water.

## 2. The parts

| Part | Module | What it does | Learns from |
|---|---|---|---|
| **Eyes** | `place.py` | frozen DINOv2-small grid features of every frame (4608-d) | nothing (frozen) |
| **Ground** | `ground.py` | per decision: the background homography (KLT + RANSAC), the body's screen position (SAM2 video identity seeded from the teacher's body box, colour and template fallback), a 2×2 stick→motion **servo** by recursive least squares from a universal prior (stick right moves the body right on the screen, stick up moves it up) | its own motion |
| **Body** | `navigator.py` | keeps one request to the teacher in flight per instance; carries the named thing through the homographies; walks to it with the servo **or the pilot**; runs the adapter's program on arrival; reflexes (the situation's program, a wall-push escape, two camera turns then a walk when nothing is in view, a step forward when the body itself is out of sight); exports feet, homography, target and acting arm for the replay | outcomes of its own walks and programs (successes per arm) |
| **Mind** | `mind.py` | `see`: stage, target, box, how, body, situation, message, in one call; `judge`: whether a scene change or an interface change was progress, a setback or nothing (independent counter reads before any HUD reward) | the adapter's brief and mission, the body's memory of judged progress and recent outcomes |
| **Pilot** | `pilot.py` | two thumbnails + eye feature + goal geometry (point, feet, kind) → GRU → pad chunks; an action-effect model predicts movement and picks the stick that reduces target error | **backpropagation**: hindsight imitation of its own walks (the feet k decisions later, carried back into the frame) and of judged entries (the thing entered, with the program's kind); camera-compensated movement labels from free walking only |
| **Critic** | `critic.py` | thumbnail with a candidate point drawn in + eye feature + geometry → P(reach), the return of walking there, and P(the teacher would name it); scores candidate rings of the current frame | **hindsight**: a future foothold was reached, a point at the same distance was not; returns are discounted novelty plus judged events, Monte Carlo; the teacher head from every point the teacher named against a point far from it |
| **Replay** | `replay.py` | rows of feature, thumbnail, action, feet, homography, target point, arm, flags, visual place, novelty, judged event, valence and the teacher's point; a ring, a per-place reservoir and a valued store of judged entries (short segments allowed) | — |
| **Events** | `events.py` | from pixels only: scene cuts, black loading frames, HUD changes, freezes | thresholds |
| **Life** | `life.py` | the loop, the two learner threads, valence from judgements, checkpoints, the owner's sealed scoreboard | — |

The adapter (`sm64_env.py`, `mock_env.py`) supplies frames, the pad as an `ActionSpace`, and a `GameSpec`: the
`brief` (the game, its controls, how things are entered), the `mission` (numbered steps toward the first goal),
the `programs` (the teacher's `how` vocabulary: which button, how often, held how long, pushing or standing),
the `reflexes` (situation → program) and whether a body is visible. The prompts themselves name no game.

## 3. One decision (10 Hz)

1. `Navigator.act`: a returned answer is reconciled with the frame it saw (its body box confirms or reseeds the
   tracker there; its target box is carried through the motions since); the walk follows the target; reflexes
   take priority (the situation's program, a stuck escape, a camera turn); the servo or the pilot steers; the
   program's button overlays the stick once the thing is within `ENTER_PX`.
2. `Replay.add`: the frame's feature, thumbnail, action, feet, homography, target point and arm; the row's
   visual place and its novelty.
3. `fleet.step`: three native frames.
4. Eyes, events, `Navigator.observe`: the homography of this transition, every carried point transported with
   its uncertainty, the body tracked, servo samples taken while walking (immediately under a confident video
   identity, otherwise until the next answer confirms it). A camera press marks the next four rows as having no
   homography: an orbit around the body is not one, and no hindsight goal is carried through it.
5. A black load (a program just ended: a crossing; none: a death's respawn or a load the body did not cause), or
   the teacher reporting the next mission step three answers in a row, is judged (a cut without a load is a
   camera cut): the mind judges the frames before against the frame after. A verdict of progress is a claim: it becomes memory and reward only once the teacher, reading the new
   screen without being told, reports the mission a step further twice (three answers that do not refute it).
   Confirmed progress writes the event on the row where it happened (the critic's reward), smears valence over
   the decisions before it (the pilot's weight, exp(3v); a setback ahead zeroes a window), pins a valued window
   under the mission step and program (its `kind`), and is added to the memory the teacher reads. A crossing into
   a visual place entered before is a return, never progress. A HUD counter is worth at most a quarter of a
   crossing, 1/√n the n-th time. A program the adapter marks `judged` (a fight has no cut) is judged every eight
   seconds on its own strip under a strict rubric: an effect on the thing or harm to the body, never approach.

Two learner threads start after `learner_warmup_steps`: the pilot at 5 updates/s and the critic at 2. Batch
assembly is vectorised numpy (64 candidate windows per draw); a Python loop there starves the loop of the
interpreter lock. Reach windows come only from decisions made by walking arms (idle, servo, pilot, babble): a
reflex, a camera turn or a program pushing against a wall is not a way of reaching a point. Movement labels for
the action-effect model exclude those rows and a stick held without movement.

## 4. What learns, and what improves with more play

- The servo (RLS) calibrates in seconds and is the teacher of locomotion.
- The pilot imitates every walk by hindsight and every confirmed entry with its program's kind; it is deployed
  by Thompson sampling over arrivals with a 10% floor, hands a stalled walk back to the servo, and never presses
  the camera head. Programs are arms of their own: the adapter's scripted program is the prior the servo runs;
  once any arm has succeeded at a program, the pilot competes for it and runs it its own way, pad and buttons,
  from what it imitated of those successes (`navigator.program_arms`). This is how a fight the body has won
  once by the script becomes a skill in the weights. `Hindsight.ready` requires held-out first-action accuracy
  over shuffled goals, or an action-effect model that predicts held-out movement better than zero and shuffled
  actions.
- The critic learns the worth of screen points from the mission's judged rewards and novelty; once
  `Valuation.ready` it names exploration walks while the teacher names nothing, superseded the moment a target
  appears. Its positives include the target point of a judged entry whose body vanished in the door.
- The critic's teacher head learns, from every answer, where the teacher points in a frame; once it is right
  three times in four on 200 labelled frames (`Valuation.teacher_ready`, `acc_teacher` in `life.jsonl`) it
  proposes the walk when the teacher names nothing: the body needs the teacher less the longer it plays.
- The servo steers from its prior on the first decision; the body never stands to calibrate. When the body is out
  of sight it keeps its last heading for two seconds, then the walk is lost; unseen for six seconds with nothing
  to do, it steps forward to change the view. In water with nothing named it strokes forward until the teacher
  names the bank.
- The memory the teacher reads (judged progress, recent outcomes, on-screen messages) lives in the life only.

## 5. Commands

```bash
python src/agent/run.py live --out runs/agent/<run> --envs 1 --minutes 15 --hz 10     # SM64 with the VLM
python src/agent/run.py live --out runs/agent/<run> --mock --envs 4 --minutes 5       # the mock and its scripted mind
python src/agent/run.py status --out runs/agent/<run>
python scripts/probe_nav.py runs/agent/<run>          # sealed: what the body did during each destination, per arm
python scripts/curve.py runs/agent/<run>              # the learning curve from life.jsonl
python -m pytest tests -q
touch runs/agent/<run>/STOP                           # ends a life cleanly, writes a checkpoint

# the VLM server (PCI 2 on this box)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 llama-server.exe -m <gemma.gguf> --mmproj <mmproj.gguf> \
  --host 127.0.0.1 --port 8090 -np 2 -c 32768 -ngl 99 -fa on --jinja --image-max-tokens 1120 -b 4096 -ub 4096
```

Outputs under `<out>/`: `life.jsonl` (status every 30 s), `result.json`, `pilot.pt`, `critic.pt`, `replay.npz`,
`visible/goals.jsonl` (one row per walk with outcome, how, arm and chooser), `visible/navigator.json`,
`visible/mind/sees.jsonl` and `judgements.jsonl` (every answer; every fifth answer drawn on its frame as
`see_*.png`), `visible/play.mp4`, and the owner-only `score.jsonl` / `score_rows.npy`.

## 6. What is measured

- `navigator.transition` / `not_entered` / `arrived` / `lost`: what the walks came to; `navigator.stage`,
  `achieved`: the mission as the teacher and the judge see it; `mind.see_rtt`: the teacher's round trip.
- `learner.eval_acc_move` vs `eval_acc_move_shuffled_goal`, `eval_effect_skill` / `eval_effect_cos`: the pilot on
  held-out blocks; `src_valued`: the share of training windows that are judged entries.
- `critic.acc_reach` / `value_corr` / `acc_teacher` (EMAs), `replay.places`, `replay.valued_windows`, `valued_keys`;
  `navigator.program_arms`: successes per program and arm; `navigator.choosers`: walks per chooser (mind, critic,
  teacher head).
- `events.progress` / `setbacks` / `returns`: what the judge decided, and crossings refused as returns.
- The sealed scoreboard (scenes entered, stars) is the owner's, never the agent's.
