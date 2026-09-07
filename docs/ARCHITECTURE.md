# AGENT — one body, one mind, one learner

**Status (2026-09-07): v6 is the live design and the only code in `src/agent/`.** The previous split between a
map-and-pilot stack and a navigation-by-sight stack is gone; what remains is the stack that entered the castle,
with the learned pilot rebuilt to share its goal representation. Run it with `python src/agent/run.py live`.

## 0. The objective

An autonomous learner enters an unfamiliar interactive 3D world, discovers what its controls do, keeps beliefs
and goals, experiments, learns from mistakes, retains useful behaviour and keeps making progress without a human
repairing rewards or writing routes. The same code must play SM64, a PC shooter, an open-world game or a fresh
Isaac Lab environment given only a per-game adapter (frames in, pad out). No human gameplay data. No privileged
state: the agent sees frames and holds a controller, like a person on a couch. No savestates or state restore
inside the agent: a live game has none. Two RTX 4090s, 10-20 Hz play, learning fast enough to matter in hours.

## 1. The parts

| Part | Module | What it does | Learns from |
|---|---|---|---|
| **Eyes** | `place.py` | frozen DINOv2-small grid features of every frame (4608-d) and a finer patch grid | nothing (frozen) |
| **Ground** | `ground.py` | per decision: the background homography (KLT + RANSAC), the body's screen position (SAM2 video identity, colour and template fallback), a 2×2 stick→motion **servo** by recursive least squares, walkable-ground appearance, traversability of patch features, floor geometry from monocular depth | its own motion |
| **Body** | `navigator.py` | carries the mind's screen target through the homographies, re-measures it by template, steers it with the servo **or the pilot**, runs reflexes (overlays, freezes, escapes), controller experiments when an approach stalls, hazards per visual place, sinking/return, and exports feet, homography, objective and acting arm for the replay | outcomes of its own destinations |
| **Pilot** | `pilot.py` | the learned controller: two thumbnails + eye feature + (goal point, feet, error, goal kind) + previous action → GRU → a 4-decision action chunk for every pad head and a temporal-distance head | **hindsight**: where the feet stood k decisions later, back-projected through the stored homographies into each frame, is the goal; the actions executed are the targets; weighted by reachability advantage and by the mind's judgements |
| **Replay** | `replay.py` | rows of feature, thumbnail, action, feet, homography, objective, arm, flags, valence; segments cut at scene changes; a ring, a per-place reservoir and a valued store of windows judged progress | — |
| **Mind** | `mind.py` | the VLM with three jobs: `plan` keeps a notebook (goal, plan, step now, lessons, controls, places); `look` picks the next visible target given the notebook and remembered experience; `judge` says whether a scene change or a HUD change was progress, a setback or nothing | the adapter's one-sentence brief, the notebook, the body's outcomes and measurements |
| **Experience** | `experience.py` | before/after pictures of executed approaches with geometric recall into the current view; regions and crossings; messages read on screen; the mind's judgements of crossings | its own play |
| **Motor memory** | `motor_memory.py` | a contextual bandit over button programs tried when an approach stalls, with camera-compensated, baseline-subtracted effects | its own trials |
| **Events** | `events.py` | from pixels only: scene cuts, black loading frames, HUD changes, freezes | thresholds |
| **Life** | `life.py` | the loop, the learner thread, valence from judgements, checkpoints, the owner's sealed scoreboard | — |

The adapter (`sm64_env.py`, `mock_env.py`) supplies frames, the pad as an `ActionSpace`, and a `brief`: what is
true of the whole game (its name, what progress means, how its controls work, how things are entered), overridable
per run with `--brief`. That brief is the only game knowledge the agent is given; nothing in it or in the prompts
is scene-specific, because scene knowledge would have to be rewritten for every room.

## 2. One decision (10 Hz)

1. `Navigator.act` — a pending look or judgement is collected; a destination is created, kept or closed; the
   arm for a new walk is chosen (servo, or the pilot once it is ready and by its share); reflexes take priority;
   otherwise the servo chooses one of eight stick directions from the carried target, or the pilot returns a chunk
   (two decisions committed) from the same target.
2. `Replay.add` — the frame's feature, thumbnail, executed action, feet, homography, objective and arm.
3. `fleet.step` — three native frames.
4. Eyes, events, `Navigator.observe` — the homography of this transition, the body carried and measured, the
   target and objective carried with their uncertainty, medium and traversability labels queued until a later
   look confirms the body's identity.
5. HUD changes and completed scene changes go to the mind's `judge` (asynchronously, cached per HUD region);
   a verdict marks valence on the rows that led to it and pins a valued window (kind *enter* for a crossing).

The learner thread starts after `learner_warmup_steps` and trains the pilot at 5 updates/s from the replay. It
shares the interpreter with the loop: measured on this box, each update per second costs the loop about 3% of
its decision rate (10 Hz alone, 7 Hz at 8 updates/s). With the native protocol the game is frozen between
decisions, so this is wall-clock only; for a real-time game the learner belongs in its own process over a
shared-memory replay, which is the next engineering step.

## 3. Why the goal is a screen point

The mind chooses a ring on the picture. The servo walks to that ring. The pilot is trained to reach the point on
the picture where its own feet later stood. Live and training goals are the same object, in the same frame, with
the same uncertainty story (a missing homography is a still camera; too many make the goal unusable). Under a
follow camera or in first person the geometry holds: the fixed feet point back-projected through the world's
motion is the ground the player reached. Nothing in the pilot's goal depends on a map, a level id or a game.

## 4. How the pilot earns control

`Hindsight.ready` becomes true after `ready_updates` once stick accuracy on rows where the stick moved beats
accuracy on shuffled goals by `ready_margin` (goal use, not momentum). `Navigator._pick_arm` then chooses the arm
for each new walk by Thompson sampling over both arms' arrivals, with a 10% floor for the pilot so it keeps
getting the walks it learns from. A pilot walk that stalls for `BLOCKED_AFTER` decisions is handed to the servo
and its controller experiments and counts as a pilot failure. Every row of `goals.jsonl` records the arm that
started the walk, how many decisions the pilot drove, how many held the stick neutral and what it pressed;
`scripts/probe_nav.py` joins that with the sealed track per arm.

## 5. The mind's context

`look` receives the brief, the notebook's goal/plan/now/lessons, the last outcomes, the lasting objective and
where it went, and the experience recall (attempts at matched targets, crossings, backtracks, exhausted targets,
messages) with a memory sheet of pictures. `plan` runs at the start, after every judged scene change, when a
look sets `replan`, and every 40 looks; it receives the outcomes, the experience summary, the motor memory's
measured control effects and the messages read. Prompts are general; the model is asked to use what it knows
about games of this kind and to trust the screen over that knowledge.

## 6. Commands

```bash
python src/agent/run.py live --out runs/agent/<run> --envs 1 --minutes 15 --hz 10     # SM64 with the VLM
python src/agent/run.py live --out runs/agent/<run> --mock --envs 4 --minutes 5       # the mock and its scripted mind
python src/agent/run.py status --out runs/agent/<run>
python scripts/probe_nav.py runs/agent/<run>          # sealed: what the body did during each destination, per arm
python scripts/curve.py runs/agent/<run>              # the learning curve from life.jsonl
python -m pytest tests -q                             # ~3 min; the two slow tests train the pilot on the mock
touch runs/agent/<run>/STOP                           # ends a life cleanly, writes a checkpoint

# the VLM server (PCI 2 on this box)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 llama-server.exe -m <gemma.gguf> --mmproj <mmproj.gguf> \
  --host 127.0.0.1 --port 8090 -np 2 -c 32768 -ngl 99 -fa on --jinja --image-max-tokens 1120 -b 4096 -ub 4096
```

Outputs under `<out>/`: `life.jsonl` (status every 30 s), `result.json`, `pilot.pt`, `visible/goals.jsonl`
(one row per destination with outcome and arm), `visible/navigator.json`, `visible/hazards.npz`,
`visible/experience/`, `visible/mind/notebook.json`, `visible/mind/{looks,plans,judgements}.jsonl` with every
annotated frame the model saw, `visible/play.mp4`, and the owner-only `score.jsonl` / `score_rows.npy`.

## 7. What is measured

- `learner.acc_stick` vs `acc_stick_shuffled_goal`: the gap is the pilot's use of the goal.
- `navigator.arms`: goals and arrivals per arm, hand-offs, and `pilot_share`.
- `events.progress` / `events.setbacks` / `replay.valued_windows`: what the mind judged and what the replay kept.
- The sealed scoreboard (scenes entered, stars) is the owner's, never the agent's.

On the mock (`tests/test_pilot.py`): after 900 hindsight updates on a scripted walker's data the pilot closes
~85% of the distance to fresh screen goals it never saw (an oracle closes 93%, random none). On the mock life
(`tests/test_life_mock.py`) two instances cross the bridge, enter the room and take the star inside 1500
decisions while the learner trains beside them.
