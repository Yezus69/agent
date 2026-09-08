# AGENT — one body, one mind, one learner

**Status (2026-09-07): v6 is the live design and the only code in `src/agent/`.** The previous split between a
map-and-pilot stack and a navigation-by-sight stack is gone; what remains is the stack that entered the castle,
with the learned pilot rebuilt to share its goal representation, and beside it the critic: the second learned
part, which chooses where to walk from the agent's own record of what each walk was worth (§4b). Run it with
`python src/agent/run.py live`.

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
| **Pilot** | `pilot.py` | two thumbnails + eye feature + goal geometry → GRU and a direct goal path → pad chunks; a separate action-effect model predicts movement without seeing the goal and selects the stick that reduces target error | **backpropagation** from hindsight actions and observed one/two-decision camera-compensated movement; a learned global control term plus a regularized visual residual discourages image memorization |
| **Critic** | `critic.py` | the learned chooser: the thumbnail with a candidate point drawn in + eye feature + the pilot's goal geometry → P(reach) and the return of the way there; scores the candidate rings of the current frame and names a destination at once, so the body walks while the VLM thinks | **hindsight**: a future foothold carried back into the frame was reached, a point at the same distance was not; the return is the discounted novelty (the first sight of a visual place pays 1, its n-th entry 1/√n) plus the mind's judged events along the way, Monte Carlo, no bootstrap |
| **Replay** | `replay.py` | rows of feature, thumbnail, action, feet, homography, objective, arm, flags, visual place, novelty (on entering the place), judged event (once, where it happened) and valence (the same verdict smeared over the decisions before it); segments cut at scene changes; a ring, a per-place reservoir and a valued store of crossings judged progress | — |
| **Mind** | `mind.py` | the VLM with three jobs: `plan` keeps a notebook (goal, plan, step now, lessons, controls, places); `look` picks the next visible target given the notebook and remembered experience; `judge` says whether a scene change or a HUD change was progress, a setback or nothing, reading the interface region before and after | the adapter's one-sentence brief, the notebook, the body's outcomes and measurements |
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
   with nothing to walk to and the critic ready, the critic names a destination among the candidate rings of the
   current frame; otherwise the servo chooses one of eight stick directions from the carried target, or the pilot
   returns a chunk (two decisions committed) from the same target.
2. `Replay.add` — the frame's feature, thumbnail, executed action, feet, homography, objective and arm; the row's
   visual place and its novelty, which is credited to the walk under way.
3. `fleet.step` — three native frames.
4. Eyes, events, `Navigator.observe` — the homography of this transition, the body carried and measured, the
   target and objective carried with their uncertainty, medium and traversability labels queued until a later
   look confirms the body's identity. A still picture with no fit carries a point unchanged; a walk is given up
   as uncertain only when its error exceeds half the remaining distance (at least 45 px), and arrival tolerates
   the carried error (10 px plus it, up to 22 px): on plain ground no template ever renews it.
5. HUD changes that have lasted a second and completed scene changes go to the mind's `judge` (asynchronously,
   cached only for identical crop pixels; independent reads of the full-resolution before/after crops must
   verify changed printed integers before any HUD reward, and a cut back to a view seen
   before or a respawn is never progress). A verdict writes the event once on the row where the change happened
   (the critic's reward; the row is addressed by its fleet step, so a verdict that arrives after the next cut,
   the star counter before the star's fade, still lands), smears valence over the decisions before it (the
   pilot's weight) and, for a crossing judged progress, pins a valued window (kind *enter*). An interface counter
   is a resource: worth at most a quarter of a crossing, and 1/√n of that the n-th time the same counter changes
   the same way. The body's own measurement counts too: sinking into a slow medium is a setback of −0.5.

SAM's image encoder batches active instances; every instance still receives a mask for every frame with its own
tracking history. Two successive independent disagreements can correct a persistent bad body identity. The
disputed feet are invalidated in every replay tier and learning starts a new segment, without a scene reward.
Crossing verdicts retain their last pre-cut decision through loading and VLM latency. Event and valence updates
reach reservoir copies too; valued crossing windows include the final controller action that caused entry.

Two learner threads start after `learner_warmup_steps`: the pilot at 5 updates/s and the critic at 2, each with
its own batch producer and random generator. They share the interpreter with the loop: measured on this box, each
update per second costs the loop about 3% of its decision rate (10 Hz alone, 7 Hz at 8 updates/s), provided the
CPU tensor pool is one thread (`torch.set_num_threads(1)` in `Life`: with the default pool the two learners cost
the loop 27% of its rate, with one thread 6%). With the native protocol the game is frozen between decisions,
so this is wall-clock only; for a real-time game the learners belong in their own process over a shared-memory
replay, which is the next engineering step.

## 3. Why the goal is a screen point

The mind chooses a ring on the picture. The servo walks to that ring. The pilot is trained to reach the point on
the picture where its own feet later stood. Live and training goals are the same object, in the same frame, with
the same uncertainty story (a missing homography is a still camera; too many make the goal unusable). Under a
follow camera or in first person the geometry holds: the fixed feet point back-projected through the world's
motion is the ground the player reached. Nothing in the pilot's goal depends on a map, a level id or a game.

## 4. How the pilot earns control

One fifth of 128-decision blocks is held out from pilot backpropagation, including the previous thumbnail and
complete future path. Original decision identities keep this split intact in reservoir and valued copies.
`Hindsight.ready` requires either accurate first-decision actions that beat equal-distance shuffled goal
directions, or an action-effect model that predicts held-out movement better than both zero movement and
shuffled actions, with directional cosine at least 0.5. Both routes require `ready_updates` and repeated
evaluations. Action-effect steering optimizes the actual screen goal; the model itself never sees that goal.
The visual residual is used only when its held-out error beats the global model by 5%; both keep learning.
The controller mode is fixed for each walk, so an evaluation fluctuation cannot switch it mid-walk.
The recurrent state advances every decision, including the second action of a committed chunk.
`Navigator._pick_arm` then chooses the arm
for each new walk by Thompson sampling over both arms' arrivals, with a 10% floor for the pilot so it keeps
getting the walks it learns from. A pilot walk that stalls for `BLOCKED_AFTER` decisions is handed to the servo
and its controller experiments and counts as a pilot failure. Every row of `goals.jsonl` records the arm that
started the walk, how many decisions the pilot drove, how many held the stick neutral and what it pressed;
`scripts/probe_nav.py` joins that with the sealed track per arm.

## 4b. How the critic earns walks

The critic is what makes more hours of play worth more: it turns every walk the body ever made into a lesson
about which visible place is worth walking to, and it answers in a forward pass, so the body never stands while
the VLM thinks. `Valuation.ready` becomes true after `ready_updates` once its reach accuracy is at least 0.75 and
its predicted values correlate at least 0.1 with the realised returns (EMAs; `acc_matched`, reached against
unreached at the same distance, is reported beside them: it says how far the picture alone foretells the walk).
From then on an instance with no destination and no reflex claiming it gets one from the critic: the candidate
rings of the current frame (the same generator the mind is offered, with the same hazard, ground and interface
filters), with one ring in seven chosen uniformly (the critic knows only where it has been). Exploitation weights rings by
P(reach) × exp(value / temperature), so a zero-reach ring does not get unit mass from exponentiation.
Training mixes short and full-range horizons to cover the distances of live candidate rings.
Every pick of the mind draws once between
the two choosers by Thompson sampling over the share of each chooser's walks that founded a place never seen
before, with a 10% floor each: when the mind wins, its pick supersedes a running critic walk at once; when the
critic wins, the mind's pick is only its opinion this time and the critic walks instead. The mind's lasting
objective, its enter goals and its scans are untouched by critic walks. `goals.jsonl` records `chooser`, the
novelty a walk gathered and the places it founded; `navigator.choosers` and `critic_share` are the arms' record.

While sunk, the critic can choose recovery walks and revisit known routes across unfamiliar medium. Endpoint
hazards still apply. Return anchors require independent ground confirmation; speed alone cannot label swimming
as firm ground. Two ground observations clear sinking even while stopped, and periodic escapes do not interrupt
a progressing recovery or an active controller experiment.

## 5. The mind's context

`look` receives the brief, the notebook's goal/plan/now/lessons, the last outcomes, the lasting objective and
where it went, and the experience recall (attempts at matched targets, crossings, backtracks, exhausted targets,
messages) with a memory sheet of pictures. `plan` runs at the start, after every judged scene change, when a
look sets `replan`, and every 40 looks; it receives the outcomes, the experience summary, the motor memory's
measured control effects and the messages read. Prompts are general; the model is asked to use what it knows
about games of this kind and to trust the screen over that knowledge.
An independently absent target overrides a planner's claim that it is visible and triggers another view.
Each resumed game replans from its actual opening frame, while retaining learned controls and experience.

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

Outputs under `<out>/`: `life.jsonl` (status every 30 s), `result.json`, `pilot.pt`, `critic.pt`, `replay.npz`, `visible/goals.jsonl`
(one row per destination with outcome, arm and chooser), `visible/navigator.json`, `visible/hazards.npz`,
`visible/experience/`, `visible/mind/notebook.json`, `visible/mind/{looks,plans,judgements}.jsonl` with every
annotated frame the model saw, `visible/play.mp4`, and the owner-only `score.jsonl` / `score_rows.npy`.

Reusing the output directory retains model/optimizer weights and all occupied replay tiers, visual-place counts,
and event counts. It starts a new continuous game, with fresh replay segments and no state restore. Use the same
fleet/replay dimensions. Model checkpoints pause updates while writing, then replace files atomically; shutdown
allows pending judgements up to 30 seconds before saving their rewards and examples.

## 7. What is measured

- `learner.eval_acc_move` vs `eval_acc_move_shuffled_goal`: paired first-action accuracy on held-out blocks.
- `learner.eval_effect_mse`, `eval_effect_zero_mse`, `eval_effect_shuffled_mse`, and `eval_effect_cos`: movement
  prediction on held-out blocks and whether the actual control explains it. Training loss alone is insufficient.
- `critic.acc_reach` / `acc_matched` / `value_corr` (EMAs): the critic's calibration, how far the picture alone
  foretells the walk, and whether its values follow the point; `replay.places`: the visual places seen so far.
- `navigator.arms`: goals and arrivals per steering arm, hand-offs, and `pilot_share`; `navigator.choosers`:
  walks and places founded per chooser, and `critic_share`. With more play the critic's share should rise and
  the places founded per hour should not fall.
- `events.progress` / `gains` / `setbacks` / `replay.valued_windows`: what the mind judged (crossings, resources,
  losses) and what the replay kept; `valued_keys` should hold crossings, never interface counters.
- The sealed scoreboard (scenes entered, stars) is the owner's, never the agent's.

Live validation on 2026-09-08 used fresh native SM64 lives and their retained replay, without state restore or
mock environments. On 1,116 held-out movement labels, the learned global control term reduced error by 28%
relative to zero movement, with directional cosine 0.673. In the subsequent four-minute two-instance life,
the pilot completed 18 of 61 walks without servo handoff. Of the 15 arrivals with at least two sealed position
samples, none were motionless; median net movement was 360 game units. The runs had not entered the castle or
earned a star. The final 2.5-minute run with global/visual model selection completed another 5 of 12 pilot walks
without a handoff; all four arrivals with sufficient sealed samples showed real movement. Its final held-out
movement MSE was 2.935, versus 4.437 for zero movement and 4.646 with shuffled actions, cosine 0.566.
These establish learned control and live movement, not reliable mission completion or a guarantee
that more compute alone will beat the game. The critic's calibration and long-horizon progress remain unproven.
Artifacts are under `runs/agent/live_improvement_20260908/` (ignored run data, not source or tests).
