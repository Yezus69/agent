# AGENT — architecture v5: a TV, a controller, and a mind that learns from its own play

**Status: v5 (2026-09-05) is the live design and the only code in `src/agent/`.** The v4 coach path
(Go-Explore archive, coach-written reward programs, savestate curricula, per-skill PPO bodies) was removed on
2026-09-05 because its advantages came from information a commercial game does not provide; what it
established is summarised in `docs/RETROSPECTIVE.md`. Run v5 with `run.py live`.

## 0. The objective, restated

An autonomous learner enters an unfamiliar interactive 3D world, discovers what its controls do,
keeps beliefs and goals, experiments, learns from mistakes, retains useful behaviour and keeps
making progress without a human repairing rewards or writing routes. The same code must play SM64,
a PC shooter, an open-world game or a fresh Isaac Lab environment given only a per-game adapter
(frames in, pad out). No human gameplay data. No privileged state: **the agent sees frames and holds
a controller**, like a person on a couch. No savestates or state restore inside the agent: a live
game has none. Two RTX 4090s, 10-20 Hz play, learning fast enough to matter in hours.

What v4 got wrong against that bar: its practical advantages came from information and reset
mechanisms a commercial game does not provide (coordinates for the archive key, coach-written reward
programs over telemetry, savestate reverse curricula, one PPO body per skill, a hand-picked
`holds_boss` counter). A pixel-only low-level policy did not make the rest of the system pixel-only.

## 1. What the agent is (the fly with a cortex)

The male fruit-fly connectome (Berg et al., Cell 2026: 166,700 neurons that navigate a 3D world)
is the structural inspiration: a fixed sensory periphery, a narrow descending command bottleneck
onto a nerve cord that holds the motor programs, a central complex that keeps heading and goal
vectors, a mushroom body that learns valence in one shot, neuromodulators as drives. Structure over
scale. Each part maps to a small, measurable module:

| Fly | Module | What it does | Learns from |
|---|---|---|---|
| optic lobe (fixed) | **Eyes** `place.PlaceEmbedder` | frozen DINOv2-small grid features of every frame (4608-d), shared by everything downstream | nothing (frozen) |
| central complex | **Atlas** `atlas.py` | a topological map: nodes = bags of views, edges = transitions taken (walk/cut/death/drop) with counts, durations and success; a forward-filtered **belief** localises each instance; Dijkstra plans; frontier scores say where to go next | its own visits and leg results (no gradients) |
| descending command + nerve cord | **Pilot** `pilot.py` | ONE goal-conditioned policy for the whole game: eye feature, motion, three breadcrumb goal views, previous action, a tiny CNN on two 45x80 thumbnails → GRU → a 4-decision **action chunk** for every pad head, a temporal-distance head and an inverse-dynamics head | hindsight goal-conditioned supervised learning (GCSL) on its own replay, weighted by reachability advantage (WGCSL) and by event valence |
| mushroom body | **Replay valued store** + node valence | windows that ended in an event with positive valence are kept forever and sampled at a fixed share; the nodes that led there are credited; a valued window's actions can be replayed open-loop from its start node | events |
| retina/periphery of the game | **Events** `events.py` | from pixels only: scene CUTs, BLACK loading, HUD changes (low temporal variance while the world moves AND edges in the average picture), FREEZEs (dialog/cutscene); reset = a cut that lands on a known start place (death or level exit) | nothing (thresholds) |
| neuromodulators | **Arbiter** `arbiter.py` | intents per instance: BABBLE (control discovery), FRONTIER (go somewhere new by skill, then babble), OBJECTIVE (go where something good happened), REPLAY_ROUTE, EXPERIMENT (a cortex proposal), REHEARSE; legs of at most 8 hops with budgets; stuck detector | counters |
| higher centres | **Cortex** `cortex.py` | the local VLM (Gemma-4-26B on the second GPU, ≤ 1 call / 20 s): labels each event key once (name, kind, valence), ranks frontier thumbnails, proposes experiments (a button bias at a node), keeps a notebook; its picks are scored and its weight halves when it under-performs the mechanical frontier | nothing; it is consulted |
| memory | **Replay** `replay.py` | features-only tiers: a recent ring, a per-node reservoir (no region of the world is ever fully evicted), the permanent valued store; ~20 KB per decision so hours fit in RAM. Retention, not the loss, is the anti-forgetting mechanism | – |
| the body's life | **Life** `life.py` | the loop, one decision late so the eyes and pilot overlap the emulators; learner and cortex threads; checkpoints; the **sealed Scoreboard** (telemetry read only for the owner's milestones and the probes, never by the agent) | – |

Principles that changed from v4: nothing privileged anywhere in the agent; one policy for the whole
game (goals, not skill ids); no reward programs and no PPO in v1 (hindsight supervision plus valence
weighting); places are beliefs over views, not coordinates; deaths and doors are what the screen
shows; the cortex labels and prefers, it never presses buttons and never produces a reward.

## 2. The loop, at 10 Hz per instance

```
frame t ─ eyes ─┬─ events (cut/black/HUD/freeze)  ─┐
                ├─ atlas belief update, minting     ├─ arbiter: intent, leg, waypoints ─ pilot chunk ─► pad (executes t+1→t+2)
                └─ replay row (feature, thumb, action executed t→t+1, node, flags)
learner thread: GCSL windows from ring/reservoir/valued (60/20/20) ─► pilot weights, actor refreshed
cortex thread : label pending event keys → rank frontiers every 60 s → notebook every 10 min
```
Every instance lives one continuous life. A cut starts a new replay segment, so hindsight windows
never span a death (else "jump off the cliff" is the way to reach the spawn). A cut that lands on a
start place (the boot place, or a place cuts from several places land on) is a reset: danger is
written along the preceding decisions and a death edge the planner never traverses. A cut into a new
place is provisionally progress (+0.5) until the cortex labels it; the window that led there is
pinned and its actions become a route.

## 3. Gates (each a minutes-long probe; no long run until they pass)

| gate | probe | first result (2026-09-05) |
|---|---|---|
| mechanism: pilot learns to reach hindsight goals | `tests/test_pilot.py` on the mock (babble → GCSL → arrival vs babble) | pilot 3-5x babble arrival (0.13-0.16 vs 0.03); the featureless mock aliases most goals |
| end to end on the mock | `tests/test_life_mock.py` (4 instances, 4000 steps, pixels only) | maps 200+ places, door crossed, cut event credited, deaths caught, learner and legs active |
| live throughput | `run.py live` status line timers | 148 → 111 dec/s at first (eyes 24 ms, arbiter 22 ms, emulators idle); after the fused output layer, cv2 downsampler and the learner on the second GPU: 216 → 156 dec/s over 6.5 min (eyes still ~20-30 ms: DINO plus a GPU sync) |
| live events | scoreboard deaths/levels vs detected; `hud_mask.png` | false cuts 0/min after the camera-babble fix; the HUD mask found exactly SM64's lives, star and camera icons; the cortex labelled the camera icon 'camera_cut, neutral' and the death iris 'skull screen'; deaths caught by landing near a start node (smoke 6: 27 resets seen vs 19 sealed deaths, the surplus are level exits and one mislocalised landing) |
| live atlas | `scripts/probe_localisation.py` (within 600 units of the node centroid, purity) and `probe_stalls.py` (units walked while the node stays put) | first tuning (0.92, view bags, soft emission): 45-51% within 600, median 580-690 units, and 1,040 units walked per stuck node. Tuned (0.94, no view creep, emission 0.015, elsewhere prior 0.10): **88% within 600, median 137 units, purity 1.0, 0.2% of nodes spread over 1,500**; stuck-node walks fell to 243 units |
| live castle entry (TV mode) | scoreboard `castle_inside` | entered in smokes 2 (min 4), 3 (min 8), 4 (min 5) and 6 (min 20); not in 5. Each entry is a filmed cut event credited +0.5 and pinned as a valued window; the lobby became an objective |
| pilot hop rate live | legs arrived / started and hops in the status line; leg films in `clips/leg_*.png` | smoke 3 (coarse atlas): 0/259 arrived, 46 hops. smoke 4 (tuned atlas): 1/194, 124 hops, 146 legs lost to 'no plan' (fixed: reverse-walk planning). smoke 5 (+re-ranking on a feature-space forward model, which learned nothing: 0.90 vs 0.88 'nothing changes'): 6/426, 2.4 hops per leg. smoke 6 (forward model on the feature CHANGE, delta-cosine 0.2; policy overridden only above a 0.15 margin; larger budgets): **14/453 arrived, 4.6 hops per leg**, a filmed arrival inside the castle lobby; 343 of 432 failures are budget overruns, many spent swimming in the moat. smoke 7 (stationary views, slow-place discount, black-gated credit): 12/498, 3.4 hops per leg, castle entered at min 20, atlas 90% within 600 units (median 155) |

## 3.1 Where it stands (2026-09-05, end of the first day) and what the next compute buys

What is demonstrated, sealed and filmed, in pure TV mode: the agent maps the castle grounds and lobby from
pixels (88% of decisions within 600 units of their place, purity 1.0), grounds its controls in minutes (inverse
dynamics 0.8), finds the HUD and names its parts through the cortex, enters the castle by exploration in four of
six runs, credits the door as progress, catches its deaths, and navigates planned legs with a learned pilot that
arrives a few percent of the time and makes ~4-5 hops per leg. What is not yet demonstrated: reliable navigation
(arrivals), the painting, the mountain, the fight, the star.

The bottleneck is the pilot's steering, and the evidence says why: hindsight imitation of a random walk cannot
learn to turn toward a goal (its goals are always downstream of its motion; shuffled-goal accuracy sits within
0.1 of the real one), and a forward model in eye space only starts to help once it is trained on the feature
CHANGE. The next steps, in order, each gated by the hop probe (`scripts/curve.py`, leg films):
1. Forward model capacity and horizon: predict the change over 2 and 4 decisions, more data per update (the learner
   makes ~4 updates/s: batch assembly is the limit, move it to a worker), and score candidates over 8-decision
   rollouts (two chunks) instead of one.
2. Self-imitation of arrivals: an arrived leg is a valued window; sample them at a fixed share so the pilot learns
   from its own successes rather than from babble alone (the store exists; the share is 20% of batches).
3. Water and other slow, self-similar regions: the frontier discount by hop duration is in; measure whether the
   moat stops absorbing legs.
4. Then the lobby: the painting is a cut event with a black frame; the cortex ranks lobby frontiers; every
   painting entry pins a route the mushroom body replays.
A first star from power-on in TV mode needs all four legs of the route to be repeatable; the day's evidence
supports spending compute on step 1-2 now (minutes-long probes decide), not on a long run yet.

## 4. Running v5

```bash
"C:/Program Files/Python310/python.exe" -u src/agent/run.py live --out runs/agent/<run> --envs 8 --minutes 15 --discovery-steps 1500 [--cortex]
"C:/Program Files/Python310/python.exe" scripts/probe_localisation.py runs/agent/<run>     # sealed atlas probe
"C:/Program Files/Python310/python.exe" scripts/atlas_sheet.py runs/agent/<run>            # thumbnails of the map
"C:/Program Files/Python310/python.exe" scripts/cortex_check.py runs/agent/<run>           # the VLM on the run's own clips
```
`--cortex` needs the llama-server line from `run.py coach --help` on the second GPU. `touch <run>/STOP`
ends a life cleanly (checkpoint written). Every run leaves `life.jsonl` (status every 30 s),
`score.jsonl` and `score_rows.npy` (sealed), `clips/` (event and death filmstrips), `atlas/`,
`pilot.pt`, `hud_mask.png`.

---

## 5. History

Three stacks preceded v5 and are summarised in `docs/RETROSPECTIVE.md`: the legacy `mind` (one world-model policy
for the whole game; 5.2 M decisions, 0 stars), AUTODIDACT v3 (infrastructure that never learned live), and the v4
coach path (a privileged VLM coach writing reward programs over telemetry, savestate reverse curricula and
per-skill PPO bodies; body-alone castle entry 12/16 from power-on, King Bob-omb grabbed by babble, 0 stars). v4's
gym (`sm64_env.py`), pad (`actions.py`), eyes (`place.py`), game contract (`gamespec.py`), mock (`mock_env.py`)
and LLM client (`llm.py`) carry on in v5; everything privileged was removed.
