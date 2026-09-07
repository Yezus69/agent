# AGENT — architecture v5: a TV, a controller, and a mind that learns from its own play

**Status: v5 (2026-09-05) is the live design and the only code in `src/agent/`; since 2026-09-06 evening the live navigation is by sight (section 3.3, `run.py live --visible --hz 12`).** The v4 coach path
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
| central complex (map) | **Atlas** `atlas.py` | a topological map: nodes = bags of views, edges = transitions taken (walk/cut/death/drop) with counts, durations and success; a forward-filtered **belief** localises each instance; Dijkstra plans; frontier scores say where to go next | its own visits and leg results (no gradients) |
| descending command + nerve cord | **Pilot** `pilot.py` | ONE goal-conditioned policy for the whole game: eye feature, motion, three breadcrumb goal views, previous action, a tiny CNN on two 45x80 thumbnails → GRU → a 4-decision **action chunk** for every pad head, a temporal-distance head and an inverse-dynamics head | hindsight goal-conditioned supervised learning (GCSL) on its own replay, weighted by reachability advantage (WGCSL) and by event valence |
| eyes on the screen, hand on the stick | **Navigation by sight** `navigator.py`, `ground.py` (live since 2026-09-06, `--visible`) | the slow mind (one VLM look, ~1.7 s) names ONE ground point on the screen to walk to, a lasting objective and the body's box; the fast loop keeps the destination as a screen-space belief carried by each decision's background homography, re-measured by its own template, and chooses the stick by a learned 2x2 map from stick to the body's motion against the ground; a collapsed pace tries the buttons and keeps the one that helps; outcomes go back to the mind | its own motion (recursive least squares), the mind's feedback |
| mushroom body | **Replay valued store** + node valence | windows that ended in an event with positive valence are kept forever and sampled at a fixed share; the nodes that led there are credited; a valued window's actions can be replayed open-loop from its start node | events |
| mushroom body (every hop) | **Route memory** `routes.py` | every walked hop stores the view it set off from, the presses, and the view it arrived with; a leg replays the route whose start view matches the current view (same camera frame), steers a hop planned BACKWARDS by the opposed stick sum of the recorded walk when the arrival view matches, and hands the rest to the pilot; routes that keep failing are retired | its own walks (no gradients) |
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

## 3.1 Where it stands (2026-09-05, evening) and what the evidence says

The day's first reading (above) was that the pilot's steering was the bottleneck and that arrivals measured it. A sealed
critique of run v5g and a sealed offline benchmark built the same evening say otherwise on both counts. Everything in
this section is measured with instruments the agent never reads (`scripts/record_stream.py`, `scripts/probe_steering.py`,
`scripts/probe_hops.py`; see section 4).

**What the arrival count was hiding (sealed analysis of v5g, three independent critics).**
1. After discovery the fleet lived in the moat: 63% of all rows in water, three instances at ~90%, 48 of 56 filmed legs
   starting in water. The pilot treads water at 0.3 units per decision (babble 9.5); on land it moves at babble speed.
   Legs are planned INSIDE the water (nearby frontiers are cheap on paper), so an instance that falls in stays in:
   in v5h 34% of babble rows but 62% of leg rows were in water, and 91% of a swimming instance's leg goals were water nodes.
2. The death fade was credited as progress: a screen-wide fade keyed as HUD event `hud:0:0:+`, the cortex called it
   "moving to a new part of the level" (+0.5), and 67 of 108 valued windows and 8-13 of 23 objectives were drowning sites.
   The OBJECTIVE quota sent instances to drown. Fixed: a HUD event must be local and not a global luminance shift, and
   VALENCE BY CONSEQUENCE: any event followed by a reset within 60 decisions is unpinned, uncredited, its objective
   withdrawn, and a key that keeps preceding resets is relabelled as danger. In v5h the valued store held only door cuts.
3. Atlas nodes were headings, not places (1.2 views per node; nodes within 100 units have view cosine 0.77), so a third of
   planned hops (reversed or turn-in-place) aimed at a view the pilot could never see on arrival. Added: standing still
   means still here (views join the node; a belief flip while still writes a "same" edge that planning, arrival credit and
   goal views honour) and a look-around on arrival. First effect small (v5h: 1.09 views per node, 33 same edges) because
   babble rarely stands still; the lever needs the look-around to fire more often.
4. Smaller: the GRU state was never reset (now reset at leg start and death); one respawn's black flicker counted as
   five deaths (refractory 40 decisions); babble never held a button, so nothing demonstrated swimming (buttons are now
   held sometimes: hold_button_p 0.25). Sealed deaths doubled in v5h (36 in 20 min vs 17 in 25) - the holds are suspect.

**The steering benchmark (`probe_steering.py` on a 12-minute babble recording, 3000 hindsight pairs, camera yaw
recovered from babble's own displacements; score = cosine between the direction the chosen stick implies and the
direction to the goal's sealed position).**

| policy | all pairs | bend pairs (goal off the current motion, k >= 6) |
|---|---|---|
| babble's own action (the imitation label) | 0.86 | 0.03 |
| previous action (pure momentum) | 0.83 | -0.24 |
| random | -0.01 | -0.08 |
| best of the 8 directions (ceiling) | - | ~0.97 |
| **mean of the agent's own stick vectors over the remaining path (the heading label)** | 0.83 | **0.47** |
| base pilot (imitation, 1500 updates) | 0.62 | -0.15 |
| + turn-point weighting / + 12x12 cell correspondence / both | 0.58-0.62 | -0.12 to -0.13 |
| k-NN hindsight over stored rows | 0.20 | 0.00 |
| edge memory (rows at u whose future reached v; 5% coverage) | 0.33 | -0.24 |
| heading head on the GRU (1500 / 5000 updates) | 0.67 / 0.47 | -0.06 / +0.17 |
| v5h's live pilot (heading on the GRU), exact-frame goals / stored-node-view goals | 0.50 / 0.42 | +0.03 / -0.04 |
| heading head on the GRU with bend weighting (5000 updates) | 0.41 | +0.03 |
| **heading head on the static view+goal features only (3000 updates)** | 0.42 | **+0.19** (hit 31%) |

Three conclusions. (a) Momentum scores 96% of the label on hindsight pairs, so hindsight imitation of a random walk has
almost no incentive to read the goal; every representation or weighting variant of imitation failed on bends because the
LABEL is a detour: bend pairs are windows where babble turned later, and its action at t points the old way. (b) A
telemetry-free relabelling fixes the label: the mean of the agent's own axis vectors over the remaining path is the direct
camera-relative direction (0.47 on bends, 0.83 overall, still 0.58 when the camera turns more than 55 degrees). The pilot
now has a HEADING head trained on it; legs hold the movement axis where it points. (c) The head must not see momentum:
on the GRU (previous action, motion) it learned momentum anyway, scored +0.4 offline on babble's previous action, and live,
fed its own previous action, walked a fixed camera-relative direction (v5h: progress cosine -0.23 on land while moving).
The head now reads only the current view and the goal views.

**Live, v5h (20 min, every fix above except the static head and the escape rule):** castle entered at minute 3; 317 legs,
6 arrived; progress cosine -0.115 (a random walk scores 0); water 58%; 36 sealed deaths; learner 4.6k updates (the batch
prefetch thread later took an update from 201 to 118 ms). Navigation is NOT better than v5g yet; the fade fix, the
consequence retraction and the reset refractory are.

**Live, v5i (20 min, static head + escape rule + refractory + prefetch):** 268 legs, 5 arrived; progress cosine -0.05
(land and moving: -0.14, v5h -0.24); the static head reads goals live (accuracy 0.77 vs 0.26 with shuffled goals); sealed
deaths 15; but water share 89% in the second half, seven of eight instances - fewer drownings meant fewer respawns, and a
respawn was the only way out of the moat. The escape rule fired 4 times in 10 minutes (hops in water are camera swings,
so legs there are rarely hop-less). Even the pure-babble recording spent 57% of its held-stick rows in the moat: the moat
is an absorbing region for the random walk itself. Two pixel-only "slow region" detectors were tried and refuted on
sealed data: near-duplicate count at minting (water median 10 vs land 9) and eye-feature change per decision (water
changes FASTER: waves). Deaths in v5h were drownings on the moat floor (56 of 69), 78% during pilot legs.

A steering inversion remains on land (-0.14 while the head demonstrably reads goals). Top suspect: reversed hops (39% of
planned hops walk an edge backwards); the waypoint's stored view then faces toward the agent, which in hindsight training
only ever meant "you turned around", so the head answers "turn back". Run v5j logs each leg row's hop kind (forward edge,
reverse edge, same place) into the sealed rows; `probe_hops.py` splits the land progress cosine by it. **Confirmed (v5j,
11 min): on land while moving, forward-edge hops score +0.08 (3,062 rows), reverse-edge hops -0.32 (4,907 rows, the
majority), same-place hops +0.33 (52 rows).** A reversed hop hands the pilot a view that faces it; the hindsight-trained
head answers "turn back" and Mario walks away. v5j also saw the first painting entered in TV mode: an instance crossed the
lobby into Bob-omb Battlefield (200 sealed visits) and the courtyard, by exploration, at 150 legs / 3 arrived.

**Route memory (the evening's last change, run v5k).** The agent already held what it needed to navigate: every edge in
its atlas was walked by itself, from a known view, with known presses. `routes.py` keeps, per walked hop, the start
view, the presses and the arrival view. A leg replays the route whose start view matches the current view (cosine >=
0.90: the camera looks the same way, so the camera-relative presses transfer), steers a backwards-planned hop by the
opposed stick sum of the recorded walk when the current view matches that walk's arrival view (the frame of reference
matches, and the way back is the way it came), and only otherwise asks the pilot. Legs are 4 hops (8 compounded a ~70%
hop into ~2% legs); after 3 failed legs an instance aims at far frontiers with a double budget, after 6 it babbles its
way out ballistically (long straight holds: a straight walk leaves a region, a jitter does not). A forward replay
starts with a 3-decision pre-roll of the route's first stick (the recorded walk was already moving that way). A
backwards hop is a two-phase program: hold "back" until the picture stops rotating (the avatar turned and the follow
camera swung behind it), then replay the recorded walk's sticks in REVERSE order - with the camera now facing the
other way, camera-relative sticks read the same, so the way back is the walk rewound. Arrived legs pin their last
window into the valued store ("arrive", mild valence): the pilot imitates its own successes, not only babble. The
cortex's frontier ranking also names tiles where exploring is WASTED (open water, void, sky, walls) and the atlas
discounts every node that looks like them, now and at minting.

| live run (20 min, 8 instances, sealed) | legs / arrived | land progress cosine: forward / reverse hops | by mode: replay / backwards / pilot | water, 2nd half | deaths |
|---|---|---|---|---|---|
| v5g (start of the day) | 498 / 12 (2.4%) | - | - | ~63% | 17 (25 min) |
| v5j (static heading head) | 150 / 3 | +0.08 / -0.32 | - | 84% | 15 (11 min) |
| v5k (route memory, 4-hop legs, cortex) | 330 / 29 (8.8%) | -0.00 / -0.20 | - | 86% | 7 |
| **v5l (+ turn-then-rewind, pre-roll, ballistic escape)** | **330 / 38 (11.5%)** | **+0.08 / +0.00** | **+0.10 / +0.07 / -0.03** | 74% | 6 |
| v5m (+ wasted regions, arrival pinning) | 341 / 34 (10.0%) | +0.05 / +0.02 | +0.07 / +0.10 / -0.05 | 36% at 10 min, 76% at 20 | 9 |

The mock life test now arrives 17-19 of ~70 legs (was ~7 of 19) and, in one run, took the mock's star.

**What next compute buys, in order (revised after v5m).** (1) The moat is the remaining sink of time: the cortex's
wasted-region discount kept water at 36% through minute 10 of v5m but instances drift in later (76% at 20); the
escape must be earlier and longer, and legs from a region whose legs never arrive must target exits the atlas already
holds (edges from water nodes to land nodes). Arrivals are 10-11.5% per leg in three consecutive runs (2% before route
memory); the castle was entered in v5k and v5m. (2) Route replays succeed 16% per hop as counted (the target place exactly);
closed-loop replay - abort when the current view stops matching the route's expected view at that offset - needs the
routes to keep a coarse view every few steps. (3) The pilot: with arrivals pinned it now sees its own successes;
the static heading head's bend score (+0.19 offline) should rise with them. (4) Then the lobby and the painting,
which exploration has already reached twice today.

**Earlier plan (kept for the record).** (1) The static heading head live, with the escape rule (two hop-less legs in a row
end planning and babble the instance out of the region); judge by `probe_hops.py` progress cosine on land, then arrivals.
(2) Reversed hops ARE the inversion. For a hop planned backwards no valid goal view exists (nobody arrived at the
waypoint from this side), so: plan forward edges only when the heading head drives, and let same-place edges plus the
look-around make places bidirectional; or steer reversed hops by edge memory (the recorded traversal's stick, opposed).
Judge by the hop-kind split of `probe_hops.py`: reverse hops must leave the negative. (3) The moat: the agent needs a region-level notion of futility it can see - legs that never ARRIVE from a region
(not hop credits), and frontier targets outside it; and exits: the transitions that took babble from water to land are
in the atlas as edges, so a leg from water should target a land node it has reached from water before. (4) Make places:
the look-around must fire on mints in new regions, not only on arrival, until views per node passes 3. (5) Only then
the lobby and the painting.
## 3.2 Removed path integration experiment (2026-09-05, night)

Every steering attempt above learned from pairs of views; the sealed benchmark ceilinged that at +0.19 on bends and
live legs arrive one time in ten. The fly does not learn its bearings: its central complex integrates self-motion
(optic flow turns a heading ring, the efference copy of its own steps advances a position) and landmarks reset the
compass. The removed odometry module attempted the same:

* **Heading** from the FAR band of the picture (rows 12-45%, above the horizon): the band's whole shift by phase
  correlation, divided by the focal length (70 degrees horizontal, the value the port's frames implied on the sealed
  recording; a claim of 96 degrees from the renderer's aspect code was refuted by the data). A following camera
  orbits the avatar, so the near ground barely moves in a swing while the far field carries the rotation.
* **Displacement** from the efference copy: the stick's magnitude times a movement evidence read off the frozen eye
  feature's frame-to-frame change (a wall or a ledge silences it: a quarter of babble's held-stick decisions on land
  move Mario less than 3 units). Ground optical flow is unusable at 160x90: the camera is high and far and the ground
  under it flows well under a pixel per decision; no reader separated standing from running (sealed).
* **Frames** start at every cut; **FrameLinks** relates them when a place is recognised (views in the atlas carry the
  heading and frame they were tagged with), and the same tags are a **compass**: localised on a strongly matching
  tagged view, the heading is pulled toward the tag (gain 0.25 per decision). Without it the heading is random
  within a minute of babble (turns read ~15-25% short, and babble turns through thousands of degrees a minute).
* **Routes** store the walked displacement in the departure camera frame with the departure and arrival headings;
  `RouteStore.reckon` turns any hop with a recorded walk - forwards or backwards - into a point in the current
  camera frame, and the arbiter walks to it by dead reckoning, re-aiming every decision (hop mode 3). Arrival stays
  belief-based: an odometric arrival would be self-confirming (a critic's fatal point, accepted).

**The instrument trap.** The sealed camera yaw recovered as "displacement angle minus stick angle" is wrong exactly
on the rows it calls turns: Mario slides down the moat's banks, bounces off walls or carries momentum while the stick
is fixed, and the camera does not turn (frame strips verified). Judged that way the flow looked useless (30-degree
errors on "turns"). On CLEAN samples (stick held five decisions, steady running 25-40 units per decision, flat land,
no buttons; 948 of 86k rows) with sample-to-sample windows the far-band yaw reads: median error 1 degree over 3
decisions, 2 over 6, 4 over 12, 5 over 50 (p90 30), sharp turns ~25% short, measured on the recorded grey frames
in `runs/agent/rec2` (8 min). TELEMv1 carries no camera yaw.

**What the label test says.** Hindsight pairs starting on clean rows, scored like the steering benchmark: babble's
own action 0.12 on bends, the mean-stick label 0.37-0.46, the odometric bearing 0.47-0.49, ceiling 0.96 - a tie within
noise (31-41 bend pairs), so the pilot's label is unchanged for now.

| live run (10 min, 8 instances, cortex) | legs / arrived | hop modes reckon / pilot / replay / rewind | land progress cosine: reckoned / pilot | water 2nd half | notes |
|---|---|---|---|---|---|
| v5m (20 min, before) | 341 / 34 (10%) | - / 3636 / 1689 / 4499 | replay +0.07, rewind +0.10, pilot -0.05 | 76% | |
| v5n (odometry, no compass) | 141 / 12 (8.5%) | 2837 / 479 / 17 / 20 | **+0.07 / -0.03** | 61% | reckoned point reached 653 times, hop credited 185; the heading was random relative to the routes' recorded headings (drift + short turns, no correction within a frame) |
| v5o (+ compass at cosine 0.90) | 131 / 9 (6.9%) | 2726 / 475 / 6 / 12 | +0.05 / -0.05 | 51% | 30,000 corrections; a 0.90 match pins the heading only to ~9 degrees with a heavy tail: the compass made the heading WORSE than the flow alone (offline emulation: 23 -> 52 degrees over 200 decisions) |
| v5p (+ composed leg-long targets, corrected speed model) | 131 / 18 (13.7%) | 2391 / 422 / 381 / 42 | -0.04 / -0.04 | 63% | per walk (`probe_reckon.py`): straight (0.91) but random in direction; when a walk declared arrival the goal was a median 596 units away |
| v5q (+ view-anchored reckoning, compass at 0.95) | 135 / 11 (8.1%) | 1679 / 1076 / 396 / 181 | +0.03 / -0.03; replay +0.16 | 12% | the view-matched replay is the best mode of all |
| v5r-v5u (plan and walk logs; walks hold the stick only) | 82 / 8 (v5u, 6 min) | 1044 / 508 / 205 / 108 | +0.05 / -0.12 | - | see the microscope findings below |

**What the sealed microscope on single walks found (`reckon_log.jsonl`, `probe_reckon_plans.py`, scratch `diag_walks.py`).**
The chain is self-consistent up to the pad: the agent's own odometric walk goes toward the planned point (cosine 0.88 in
its frame), recorded routes describe the true walk in the departure camera frame (0.90), the stick handedness and the
flow's yaw sign agree through the sealed data. What defeats it on the castle grounds: (1) many "routes" record a
node flip with zero true displacement (the camera turned, the place did not change - the atlas's nodes-are-headings
problem, now made visible by the odometry); (2) with the imitated chunk's buttons, walks crawled under Z, punched with
B and spun the camera with C (fixed: a walk holds the stick only); (3) on the moat's banks Mario slides at ~95 units
per decision, three times running speed, with no stick control, while the odometry counts a running step per held
decision; (4) targets one hop away are shorter than a place's localisation region, so the walk circles a point
(fixed: no reckoning under 3 map units). Legs still arrive 7-14% of the time; the view-matched replay remains the
only mode with positive progress (+0.13 to +0.16).

**Cleaned up (2026-09-06).** Everything that did not deliver was removed from the agent: the dead-reckoned hop program
(arbiter modes 3/4, the reckon logs), the route geometry and its recall (`reckon`, `reckon_path`), the atlas's
heading-tagged views with the compass and frame links, the replay's odometry columns, and the reckoning probes
(`probe_reckon.py`, `probe_routes.py`, `probe_reckon_plans.py`). `arbiter.py`, `routes.py`, `atlas.py` and `replay.py`
are back at their 2026-09-05 state. The unused odometry module, its probe and test, grey-frame recording, and
obsolete camera fields and scoreboard analysis have also been removed.

What the per-walk and per-route probes established: a recorded route is the walk from where the agent left one place to
where it entered the next (~150 units, 2-6 decisions) while the places' centres sit ~500 units apart and a place's
localisation region is ~137 units in radius, so one hop's point lies inside the start uncertainty (offline: bearing
agreement 0.02 even 20-60 decisions after recording); the recorded shapes are roughly right (`probe_routes.py`:
magnitude 35% short, turn angle within ~20 degrees for two thirds); and a view match at cosine >= 0.95 pins the camera
heading to ~2 degrees (0.90-0.93: 9 degrees, heavy tail), which is why the heading relation between a route's recording
and its use must come from the route's own start (or arrival) view, not from an integrated heading corrected at 0.90.

The historical live check compared odometry with the sealed track: per step the
odometric direction changes match the true ones (median error 12 degrees; turns > 20 degrees read 29 vs 33), speed
reads 0.58 of the truth on average - but nothing corrected the heading between a route's recording and its use.

## 3.3 Navigation by sight (2026-09-06, evening): the slow mind says where, the fast loop walks there

Everything above learned steering from pairs of views and arrived one time in ten. A person on the couch does not:
they look at the screen, decide where to walk, push the stick toward it, and keep the destination in mind while
the camera swings and the character runs over it. The day's other attempt at that (a "visible" controller that
pressed one input for three decisions, released it, waited for the camera to settle, measured a tracked pixel
against a segmented body and stored the effect in a per-context memory) measured 87% of its time standing still
and 153 of 251 trials lost to the pixel trackers; its protocol, not the idea, was the flaw, and it was removed
(`visuomotor`, `transport`, `embodiment`, `segmentation`, `objective`, `landmarks`, `intent`). What replaced it:

* **`ground.GroundMotion`** fits, every decision, ONE homography that carries the previous picture's background
  onto the current one (KLT corners per cell, forward-backward checked, RANSAC; 5-9 ms on the CPU at 320 px) and
  reports how well it fits. Sealed study on 12,000 real frames: with an inlier ratio >= 0.8 the residual on fresh
  corners is 0.3 px (median over the whole recording 0.9 px, p90 21 px); a point carried through 10 decisions of
  babble lands a median 7-15 px (2-5% of the width) from where KLT tracked it. The frames it cannot fit are SM64's
  camera CUTS (the camera jumps to a new angle near walls and corners) and walls of one colour: those widen the
  belief, they do not end it; only the event detector's cut does.
* **`navigator.Navigator`** keeps a destination as a BELIEF in screen coordinates: carried by the homographies
  (so it survives the body walking over it, the camera swinging it out of the frame, untextured grass), and
  measured again whenever its own 21x21 template is found near the carried point (or anywhere in the picture
  once the belief has grown vague). A destination ends arrived (at or just past the feet), blocked, cut, lost
  (carried far outside the picture) or timed out, and the outcome goes back to the mind.
* **`ground.ServoModel`** learns the 2x2 map from the stick to the body's velocity against the ground (pixels
  at the feet), by recursive least squares on every moving decision - the servo is ready after ~40 moving
  decisions and keeps adapting - and picks the stick direction whose predicted motion best aligns with the
  screen-space error. The map is anisotropic under a follow camera (sideways ~11 px per decision, forward ~3), so
  only its directions are used. Handedness and foreshortening are never told.
* **`navigator.Mind`**: one VLM call per look (~1.5-1.8 s: the screen and the same screen with numbered rings on
  one textured point per cell of a 4x8 grid) returns the ring to walk to, a lasting objective, the step's purpose
  and the controlled body's box (Gemma answers coordinates on a 0-1000 grid; both conventions are read). The body
  between looks: `ground.BodyTrack` carries the box by the flow inside it. The next look is requested before the
  current destination ends, so the body keeps walking through the mind's latency.
* **Pace, not "blocked".** Each destination's closing pace is compared with the pace destinations usually close
  at; when it collapses the loop tries the pad's two-valued buttons one at a time (10-decision taps) and keeps
  the one that restores the pace for the rest of the way, else reports blocked. In the moat this discovered the
  A button (swim strokes) 52 times in one run, with no name for water anywhere in the code. When nothing moves
  the body for 80 decisions an escape reflex pushes one way with a button tapped for 60 decisions.
* **Refuted on the way (sealed, `runs/agent/walks1`)**: discovering the body from motion statistics. "The region
  the background homography does not explain" is the HUD, the parallax of near trees and walls, and whichever
  plane RANSAC missed; "the region whose residual obeys the stick" is the same set again (any plane the fit missed
  moves with the stick), and under a follow camera the body is as screen-fixed as the animated camera icon. The
  mind that chooses destinations can see which thing it controls; the loop only has to keep it.
* **Screen-fixed things** (counters, the air meter that appears while swimming, the animated camera icon) are
  learned as the cells whose corners do not move while the background does (`GroundMotion.fixed_mask`) and are
  never offered as destinations; the variance-based HUD mask alone missed the animated ones and the mind walked
  toward "the blue star icon" until this was added.

Sealed probe (`scripts/probe_nav.py`: each destination joined with the owner's telemetry; one instance, the mind
on the second GPU):

| run | minutes | destinations | arrived | median decisions per arrival | net units per arrival | farthest from start | notes |
|---|---|---|---|---|---|---|---|
| GPT-6 visible 618 (for scale) | 20 | 251 trials | 74 settled | - | - | 3,596 | 87% of the time stationary |
| nav2 | 5 | 40 | 10 | 8 | 175 | 7,104 | fell in the moat at minute 2 and stayed; the servo re-fitted itself to swimming |
| nav3 | 5 | 49 | 8 | 39 | 314 | 10,800 | pace/button trials: 73 trials, 16 helpers (A in water) |
| nav4 | 8 | 121 | 50 (41%) | 24 | 291 | 14,118 | look-ahead requests; 244 trials, 52 helpers; 30 timeouts, 25 lost |
| nav5 (12 Hz real time, screen-fixed mask, escape reflex) | 8 | 54 | 21 (39%) | 15 | 180 | 9,454 | at real time a look spans ~20 decisions instead of ~45; look-ahead picks carried through a walk landed at the picture's edge (now rejected at birth); in the moat from minute 2 |
| nav6 (+ walkable-ground appearance from under the feet, hazard memory by place) | 10 | 64 | 36 (56%) | 32 | 513 | 10,644 | first run that stayed out of the moat for 3.5 min; 17% of arrivals trivial (was 32-40%); in the water the appearance filter left no candidates (59 looks answered to an empty picture: now falls back to the unfiltered set) and the servo's re-fit to swimming hid the crawling, so no hazard was marked |
| nav7 (+ objective belief carried across looks, failures by place and cell) | 10 | 84 | 39 (46%) | 15 | 120 | 9,265 | the objective 'entrance to the castle' was kept for 144 decisions and off the picture (the mind chose ground toward where it went); at minute 1.5 the mind chose 'the blue platform to continue exploration' - the moat seen from the hill - and swam for the rest of the run |

What the film shows: on land the body walks to the ring and over it, the destination re-measured dozens of times
on the way (a textured ring) or carried blind (grass) and still reached; a third of "arrivals" are trivial (a ring
the mind chose a body-length away, or one that slid under the feet as the camera dipped) and the sealed net
displacement says so (32% under 60 units). The remaining sink is the moat: the mind is drawn to edges ("the edge
of the visible ground", "the base of the castle wall"), falls in, and underwater cannot even find the body; the
prompt now names edges, drops and water as unreachable and the context reports when the body has been crawling.
The mind's objectives are still weak ("explore the environment"); the castle door has been approached but not
entered by intent.

**What next compute buys.** (1) The moat, still: every run of the evening ended swimming. The mind chooses the water
as a destination when it does not look like water (a flat blue "platform" seen from the hill), the walkable-ground
filter cannot veto it while the body stands on the hill (the path to it is grass), and once in, the servo re-fits
itself to swimming within a few hundred decisions so nothing reads as crawling and no hazard is written. The
honest fix is at the level of the body's own history: the servo's gain over the last minute against its gain on
the first land it walked (a body that moves at a third of its former speed for a minute is in the wrong medium),
which should mark the destination that led there as a hazard from its place and tell the mind so; and a way out
that does not depend on the mind's eyes: the bank the body entered by (the belief carried backwards). (2) The
objective belief works; give it a template so it is re-measured like a destination, and let the loop walk toward
an objective that is in the picture without a look. (3) Then the door, the lobby, the painting - each a cut event
the atlas and the valued store already credit.

## 3.4 The body judges the ground (2026-09-06, night)

Every run of section 3.3 ended in the moat, and the film showed why in two parts. The entry: the mind picked a ring
on the castle wall beyond the fence, the pace collapsed at the fence, the button trial adopted A, the jump cleared
the fence into the water. The stay: in the water the flow-carried body box slid onto the scrolling texture within a
second, the servo re-fitted itself to that garbage, its predicted-motion arrow pointed at the camera while the mind
correctly asked for the grassy shore, and the body swam in circles facing the viewer for four thousand decisions.
The sealed recording (`runs/agent/walks1`, 12,000 frames) says the water's own scroll is under a pixel per decision
mid-screen and the water surface tracks the stick like ground (R^2 0.51), so water stays in the background fit;
what fails in a slow medium is the body, not the plane. The owner's brief for this session adds that the same
architecture must play online games full of other agents: nothing may assume a static world or a visible avatar.

What was built (commit 713cbe8 and after; all in `ground.py` and `navigator.py`):

* **The body by its own appearance** (`ground.BodyTrack`). The mind names the body every look; from those boxes
  the loop learns a colour likelihood ratio (the pixels inside the mind's boxes against the pixels outside them),
  and every decision the body is the densest body-sized window of body-coloured pixels near where it was, with a
  colour template cut from the frame the mind saw as the fallback (under water the colours fade, the template cut
  there still matches). The flow inside the box is only a prior. Trust is by measurement (unknown after 8
  unmeasured decisions). A first-person view has a fixed feet point instead of a body. Sealed on the recording
  (red-cap ground truth, a jittered 19 px box every 25 decisions as the mind's look): a template alone hits the
  feet within 12 px on 42-52% of land decisions and ages within five decisions; the hybrid gives fresh readings
  on 79% of land and 71% of water decisions, a quarter to a third of them more than 20 px off.
* **The mind confirms the body.** The mind's own boxes jump a median 28 px between consecutive looks (34% over
  38 px), so the track is judged against each new look at 18% of the width: what was learned since the previous
  look (ground labels, a sinking verdict) is committed only when the look agrees, dropped otherwise. Live, a box
  glued to the sand had read a running body as sunk and taught 332 false negatives (nav9).
* **A reference servo map and the MEDIUM ratio** (`ground.ServoModel`). The fast map keeps adapting; the reference
  follows it only while the body behaves as usual; the medium ratio (achieved speed over the reference's
  prediction, read only in directions that move the picture by 2 px or more) is about 1 walking, 0.3 swimming,
  0 against a wall. In a slow medium the fast map is noise, so steering uses the reference: under camera-relative
  control the stick's directions do not change with the medium, only its gain.
* **Traversability from the body's own motion** (`ground.Traversability`, patch features from the frozen eyes at
  13x23 over the 320 px picture, `PlaceEmbedder.patches`, 10 ms). The patch under the feet is labelled walkable
  or not by the medium ratio; a destination that ended in a sinking labels the ground the mind chose, its
  immediate approach and the obstacle in front of an adopted helper button. In this patch space same-class
  nearest neighbours sit at cosine 0.82-0.93 and cross-class ones at 0.67-0.78 (measured), so a patch is known
  only above 0.8 and vetoed only when the close neighbours vote against it; unknown ground is never vetoed.
  A veto at look time and a halt one step ahead apply only from ground that is not itself known bad: once the
  body is in the bad medium every ring is bad and the way out crosses them (nav8 spun on this).
* **Sunk, return, escape.** Twelve slow readings while still moving declare the body sunk; the walk that led there
  is closed as "sunk" and labels its ground; the loop first walks back to the last firm ground it stood on (a
  point carried by the homographies), then, if the sinking persists, pushes straight in a new direction each time
  for 80 decisions with the helper button that moved the body in this medium (a person who cannot see the exit
  swims straight until a shore stops them), alternating with the mind's looks.
* **No leap into the unknown.** A button is tried at a blockage only when the ground beyond the obstacle is known
  walkable; otherwise the walk is blocked and the obstacle is labelled.
* **Entering.** After arriving next to the objective the loop walks INTO it until the scene changes ("entered"),
  and walks toward an objective in the picture without a look. A still picture with the stick pushed (or with no
  body known, for longer) gets the buttons tapped in turn: menus and dialogs.

Sealed results (`analyze_nav.py` in the session scratchpad joins goals.jsonl with the owner's rows: outcomes by
kind, water share by minute, each sunk/recovered verdict against the sealed y):

| run | minutes | what changed | water share | sunk verdicts true / false | entries | notes |
|---|---|---|---|---|---|---|
| nav8 | 5 | body template, medium ratio, traversability, sunk/return, enter, reflex | 0.91 | 5 / 0 | 0 | fell in at 20 s (fence jump); recovered readings were false (a forward swim reads as usual: the reference gain along the camera axis is small); the memory collapsed to all-bad (149 neg vs 33 pos at a 0.62 known threshold) |
| nav9 | 3.5 | colour template, stillness 1 px, ratios above 1.5 are slides, looks supersede lost bodies | 0.00 | 0 / 1 | 0 | never in water; a box glued to the sand read a running body against a slope as sunk; 332 false negatives |
| nav10 | 10 | conservative vote, reference steering, helper carry-over, jump guard, straight-push escapes, mind confirms the body | 0.69 | 9 / 3 | **castle door entered at minute 9** (level 16 -> 6), then walked back out through it | got out of the moat several times; track disagreed with the mind's box in 101 of 121 looks; 67 reflexes fired on lost bodies (now longer) |
| nav11 | 10 | learned-colour body finder with the template as fallback; entered needs a load (black frame) | 0.68 | 5 / 3 | a camera cut near the wall was counted as an entry (now needs a black frame) | on land 100 s before the moat, the box on the body in the film; still 116 of 146 looks "wrong" - a bug in the agreement test: the mind's feet were carried through the look's latency by the background homographies, but under a following camera the body stays put while the world moves; the gate then cleared every sinking and dropped most labels (32 positives in 10 min) |
| nav12 | 10 | the agreement test compares the mind's feet uncarried | 0.57 | 2 / 3 | none | 3.3 minutes dry (the longest: 20 s, 33 s, 100 s before), the jump guard refused 9 leaps into the unknown, escapes fired 10 times but the sinking still flaps at looks and the body swam at the surface for the last 4.5 minutes; 62 of 165 looks agreed with the track (17% before); 317 negatives vs 53 positives again, and the halt fired 58 times, mostly from the water |

**Where it stands and what next compute buys.** The door has been entered by intent once (nav10). Every run still
ends in the moat, later each time. Three things gate the rest, in order: (1) the body: the mind's boxes and the
learned-colour finder agree in 38% of looks; until a track is trusted most of the time, the medium ratio, the ground
labels and the sinking verdicts flap and the memory fills with false negatives (317 vs 53 in nav12) - the next lever
is a body model the mind and the loop share (the mind could be asked to confirm or correct the loop's box on its
annotated picture, which costs nothing extra), and readings should be discounted, not dropped, when the two
disagree; (2) the moat exit: with a stable track the straight pushes must be allowed to run their 80 decisions
(a sinking cleared by a wrong-track verdict ends them early) and the mind's rings while sunk should be far ones;
(3) then the lobby, the painting, and the star-select freeze (the button reflex), which the enter program and the
scene-change credit already cover in code but have never been exercised past the door.

## 3.5 Causal visual observations across cameras (2026-09-06, late night)

The next contribution repairs the observation/learning contract shared by navigation in any game. Inspection
found that the live source still background-carried the mind's avatar coordinates, despite the nav12 note
above saying otherwise. It also waited for a destination to end before accepting a body correction. More
fundamentally, `feet - H(feet)` measured only background motion: an avatar walking across a fixed-camera
picture produced no movement lesson. These are architecture errors, not missing SM64 routes.

* `perception.VisualHistory` retains 96 working-resolution RGB/gray frames, motion fits and body observations
  by exact decision number. Snapshots are immutable; missing frames, expired observations and intervening
  cuts reject a delayed result. At 320x180 this is about 22 MB per instance and does not grow with play time.
* A body result is consumed immediately, independently of the destination. Agreement compares the mind's
  box with the track in the **same original frame**. The corrected body is seeded there and its own tracker
  replays the intervening images to the present; background homographies still carry world destinations.
  Long walks and recovery programs request a fresh body observation every 24 decisions. The VLM sees the
  track annotated on its picture, but explicit returned coordinates take precedence over a "confirmed" word.
* `Motion.relative_velocity` measures `feet_now - H(feet_previous)`, using two consecutive reliable body
  observations. It works with fixed, following and independently moving cameras. Missing/poor transforms
  supply no lesson; a still background is valid. The servo's lessons wait for identity confirmation, and
  lessons after a corrected frame are recomputed from the replayed endpoints and the actions actually taken.
* The body tracker preserves the size and feet offset of its observed box. Repeated confirmations no longer
  enlarge it by 1.6x. Explicit HSV-bin lookup replaces OpenCV's ambiguous interpretation of the 3D histogram
  as an image with channels, which returned zero for some strongly recognised body colours on this runtime.
  Colour can correct a drifted flow prior; a competing template wins only near a recent body measurement.
  A temporarily hidden character or menu is unknown. Only an explicit first-person observation establishes
  fixed screen-relative feet.
* Ground appearance and traversability learn from timestamped, physically observed patches under confirmed
  feet. A predicted halt, an unknown landing, or a destination the body has not reached cannot create negative
  appearance examples. In nav12, 58 predictive halts plus 9 jump refusals had reinforced that very belief;
  clearing pending foot labels could not retract those immediate target/path negatives. A contradicted body
  observation discards uncertain learning but cannot claim recovery from sinking. Timed escape also works
  when no remembered firm-ground point is available.
* A calibrated servo stays ready when its fast gain collapses, provided its learned reference still predicts
  usable motion. The old readiness check disabled the controller precisely when `M_use` was meant to fall
  back to that reference. Cold startup still requires actual movement and enough samples.

Regression gates cover identical controller learning under three camera regimes, moving avatars and
same-colour distractors, occlusion, delayed corrections during active goals, cut rejection, immutable history,
temporal learning boundaries, and preventing a classifier's own veto from becoming its training label.
This improves the common visual/control foundation; combat, aiming, interaction sequencing and a first SM64
star remain separate empirical milestones. No game coordinates, named terrain colours, routes, savestates,
or owner-scoreboard values were added to the controller or its learning targets.

Live validation uses fresh, continuous lives, not restored game states. `nav13_causal` was stopped after
50 seconds when the model returned "confirmed" together with different body coordinates: trusting the word
had overwritten its coordinates with the track itself. `nav14_causal` ran six minutes at 12 decisions/s:
21 arrivals, 69 lost destinations, 36 confirmed positive ground labels and 4 negative labels, zero stars,
and no castle entry. The sealed arrival probe measured median net displacement 137 units; 48% were below
60 units. This run exposed a stricter colour/template arbitration regression, so its results are diagnostic,
not evidence of improved navigation. The body still drifts, and visible target choices remain a bottleneck.

The tracker ablation (`runs/agent/nav14_causal/tracker_ablation.*`, evaluation only) compared the old and final
trackers on the same first 400 recorded frames with identical periodic visual body seeds. Against the same
visual proxy, known-body coverage rose from 79.2% to 98.5%, median feet error fell from 18.7 to 7.2 pixels,
and the share within 20 pixels rose from 52.8% to 83.5%. This is a small paired tracking diagnostic, not a star
or cross-game gameplay result. The proxy is confined to the evaluation script; body colours in the agent are
learned from its own mind's boxes. The colour-fix live run is `nav15_causal`.

`nav15_causal` (six minutes, 12 decisions/s, corrected colour lookup) confirmed 143 body observations and
contradicted 26, recorded only 7 no-body decisions, and committed 2,680 motion lessons. It still earned no
star and did not enter the castle: 13 arrivals, with 62% below 60 sealed units, and prolonged recovery in the
moat. The fast gain fell below one between minutes 2.5 and 4, disabling steering despite a usable reference;
this exposed the readiness bug above. `nav16_causal` validates that final fix in a fresh life. Reliable tracking
is a measured improvement; reliable objective completion has not yet been established.

`nav16_causal` (final code, four minutes, 12 decisions/s) kept steering ready at fast gains of 0.57, 0.60 and
0.18, confirmed 96 body observations versus 21 contradictions, and committed 2,171 motion lessons. It had
9 arrivals (median sealed net displacement 98 units), no death, no castle entry and no star. Sealed height
stayed 260..1007 and the pictures show dry ground, yet the medium estimator repeatedly declared sinking and
committed 94 negative patches with zero positives. **The next blocker is confidence/calibration of the medium
estimate**, not another body-tracking threshold: a single early reference gain is being treated as evidence
of bad terrain despite camera, animation and contact changes. A verified body identity does not by itself
verify that interpretation of its movement. Recovery then takes over the lasting objective. Do not use these
traversability weights as evidence that the ground is truly bad, or call this a first-star success.

Validation: 62 focused perception/navigation/controller regressions pass; all 120 tests outside
`test_life_mock.py` pass, as do targeted Ruff and whitespace checks. The unchanged stochastic mock exploration
test passed in the initial full run, failed in a repeated full run and in isolation on its castle-entry
assertion, and passed on a clean export of HEAD. Its assertion was not weakened. That unresolved integration
variability and the zero-star live result remain visible alongside the measured tracking improvement.

## 3.6 The mind's word, not the loop's guess (2026-09-07, night): the castle entered by intent at 75 s

Three critics (control, the mind, transfer) reviewed the plan against the sealed outputs of nav7-nav16 and
verified, on those outputs, defects that no run had shown on its own:

* **The mind copied the example ring id from the prompt's return template.** `"candidate":12` in the template
  was the ring chosen in 40-70% of looks in four runs (nav10 56/139, nav12 76/177, nav14 87/186, nav16 83/120);
  ring 12 sits in the horizon row on the right, and the goal text said "the castle is out of the picture to the
  left" while the ring was at the far right edge. Much of the walking of section 3.3-3.5 was a prompt artifact.
  Fixed: the template holds placeholders only; the reply must give `candidate_at` [x,y], which must lie within
  one grid cell of the chosen ring (else the ring at that position, else a failed look); rings are numbered by
  distance from the feet and never placed within 5% of the left/right border or 8% of the top. nav19 after the
  fix: picked ids 13, 11, 14, 1, 5 ... with no dominant id.
* **The helper carry-over made "sunk" self-fulfilling.** In nav16 the pace trial adopted the crouch button, the
  carry-over re-attached it to every new goal and every escape push while sunk, the body crouch-crawled for
  2,200 decisions, and the medium ratio stayed low by construction. Removed: a helper is re-earned by a
  ten-decision trial per goal; escapes cycle the buttons.
* **The screen-space feet speed is not a medium sensor.** An owner instrument (every medium reading joined with
  the sealed track, `probe_medium.py`, nav17) measured on land: the feet's pixel speed correlates with the true
  speed at 0.37; while running the ratio read 2.3 because the reference was copied at a bad moment (4 px
  predicted, 13 achieved); 12% of running readings read "slow"; in water a swim with strokes reads as fast as a
  run. Sinking is now the MIND's verdict: every look names `body_state` (ground / slow / air / hidden, judged
  from the picture); two looks of "slow" sink, one of "ground" with a usual pace recovers; ground labels follow
  the state. nav19-nav21: every sinking verdict true against the sealed track, 0 false negatives on land.
* **The prompt hijacked the objective** ("the only worthwhile step is the nearest firm ground" made the mind
  rewrite its lasting purpose), and the purpose text was dropped with its screen point, after which the mind
  invented "explore the world" (nav19: 69 of 71 looks). Now recovery is a step and the purpose is copied
  unchanged; the purpose outlives its point; the context says which side the objective went and, per atlas
  place, where it was seen from; a walk "along the obstacle toward the side a way around is likelier" is asked
  for explicitly; after three blind looks with nothing to walk to the camera head is tapped and the mind looks
  again; after an entry the purpose moves on ("further in from ...").
* A button is tried at a blockage only into known ground, including when nothing is known yet; the appearance
  memory learns from every confirmed step on solid ground; "entered" requires a load (a black frame).

| run | minutes | change | dry before the moat | sinkings true / false | castle |
|---|---|---|---|---|---|
| nav17 | 5 | the medium instrument | 30 s | 7 / 1 | no |
| nav18 | 3.5 | body_state by the mind | 50 s (fence jump through an unguarded trial) | 1 / 0 | no |
| nav19 | 2.4 | prompt template, no helper carry-over, jump guard when nothing is known | all dry | 0 / 0 | no (the purpose was lost: "explore the world") |
| nav20 | 10 | the purpose persists | 5 min (the longest) | 3 / 0 | no: the castle out of sight, the body wandered west |
| nav22 (seed 1) | 2 (stopped) | the purpose moves on after an entry | 1.5 min | 1 true | no: an ENTER goal at the fence tried the buttons and jumped the fence into the moat (enter goals now never try buttons and start only when the way looks walkable) |
| nav23 (seed 1) | 3 (stopped) | no buttons while entering | all dry | 0 | no: walked along the hill wall with the castle out of sight; the look-around never fired (it was checked after the look request had gone out; moved ahead of it) |
| nav24 (seed 1) | 3 (stopped) | look-around before the look | all dry | 0 | **entered at step 775 (65 s)** after a scan; then EIGHT entries and eight exits within a hundred decisions each: from inside the mind names the way in as "the doorway" and walks into it |
| nav26 (seed 2) | 4 (stopped) | walk onto the way in refused; overlays | all dry | 0 | no: against the hill wall with the castle's carried point off the picture, and the look-around only fired when the point was gone (now: when it is not in view) |
| nav27 (seed 2) | 12 | look-around when the objective is out of view; the way in refused; overlays | 1.5 min | 1 true | into the moat from a blocked walk at the fence, four minutes swimming, OUT by minute 6.5 (the mind's shore picks and the pushes), **entered the castle at step 5130**, bounced once, re-entered at 5815 and STAYED INSIDE three minutes, passed five dialogs by the overlay program, and at step 8095 went through a lobby door into the courtyard (level 26): the first door entered from inside |
| nav25 (seed 2) | 3 (stopped) | no entering from the entry place; the mind told the nearest doorway leads back out | all dry | 1 false (a dialog) | stuck 1 min in the game's own cutscene dialog (a text box; a button tap from an escape push got past it by luck), **entered at step 1891 (2.6 min)**, bounced out once through a WALK goal aimed at the door, then the mind said "explore away from the entrance toward other openings, stairs or rooms" |
| nav21 | 4 (stopped) | side memory, look-around scan | 3 min | 1 true, 1 false (a stall read as "slow": the definition now excludes pushing against things) | **entered at step 900 (75 s)** by walking along the fence to the bridge and into the door, then twice more (steps 1025, 1250), walking back out through the same door each time within 75 decisions (the purpose move-on came after); then the moat |

Three seeds in a row entered the castle within 65-160 s (nav21, nav24, nav25), and nav27 went on from the lobby
through another door into the courtyard. What remains between the lobby and
the painting, in the order it was met: the door bounce (a walk or an entry aimed at the way in from the entry place
is now refused, and the mind is told), the game's own text boxes and menus (the mind now reports an `overlay`
and the loop taps a button until it is gone), then the lobby's doors and the picture on the wall (the enter
program) and the star-select screen (an overlay). The moat exit remains unsolved and matters less now that the
door comes before the moat.

## 4. Running v5

```bash
"C:/Program Files/Python310/python.exe" -u src/agent/run.py live --out runs/agent/<run> --envs 8 --minutes 15 --discovery-steps 1500 [--cortex]
"C:/Program Files/Python310/python.exe" scripts/probe_localisation.py runs/agent/<run>     # sealed atlas probe
"C:/Program Files/Python310/python.exe" scripts/atlas_sheet.py runs/agent/<run>            # thumbnails of the map
"C:/Program Files/Python310/python.exe" scripts/cortex_check.py runs/agent/<run>           # the VLM on the run's own clips
```
```bash
"C:/Program Files/Python310/python.exe" scripts/record_stream.py --out runs/agent/rec1 --envs 8 --minutes 12   # babble through the agent's pipeline + sealed positions
"C:/Program Files/Python310/python.exe" scripts/probe_steering.py runs/agent/rec1 --variants heading_static --updates 3000   # the offline steering benchmark
"C:/Program Files/Python310/python.exe" scripts/probe_steering.py runs/agent/rec1 --pilot runs/agent/<run>/pilot.pt --lag 1 --atlas runs/agent/rec1/atlas   # a live pilot, act-time goals
"C:/Program Files/Python310/python.exe" scripts/probe_hops.py runs/agent/<run>          # sealed: progress toward goal nodes, water share, valued composition
```
`--cortex` needs the llama-server line in `run.py` (LLAMA_SERVER_HINT) on the second GPU. `touch <run>/STOP`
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
