# AGENT — architecture v5: a TV, a controller, and a mind that learns from its own play

**Status: v5 (2026-09-05) is the live design; the v4 coach path below is kept as the assisted
baseline.** v5 lives in `src/agent/{life,arbiter,atlas,pilot,replay,events,cortex}.py`; the gym,
eyes and LLM client are shared with v4. Run it with `run.py live`.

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
| pilot hop rate live | legs arrived / started and hops in the status line; leg films in `clips/leg_*.png` | smoke 3 (coarse atlas): 0/259 arrived, 46 hops. smoke 4 (tuned atlas): 1/194, 124 hops, 146 legs lost to 'no plan' (fixed: reverse-walk planning). smoke 5 (+re-ranking on a feature-space forward model, which learned nothing: 0.90 vs 0.88 'nothing changes'): 6/426, 2.4 hops per leg. smoke 6 (forward model on the feature CHANGE, delta-cosine 0.2; policy overridden only above a 0.15 margin; larger budgets): **14/453 arrived, 4.6 hops per leg**, a filmed arrival inside the castle lobby; 343 of 432 failures are budget overruns, many spent swimming in the moat |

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

# (v4, kept as the assisted baseline) architecture v4: a coach, a body, and a gym

**Status: v4 replaces the AUTODIDACT v3 specification (2026-09-01).** The v3 text is in
this file's git history, and its retired implementations are summarized in
`docs/RETROSPECTIVE.md`. The live implementation is `src/agent/`.

## 0. Why the previous two stacks failed (from their own evidence)

1. **Wrong unit of learning.** Both asked one policy to learn the whole game under one
   objective (intrinsic bonuses plus shaped or verdict rewards) from wherever it happened
   to be. Credit assignment over minute-long horizons with ~10^6–10^7 samples does not
   happen. The legacy run: 5.2M decisions, 211k gradient steps, castle and painting
   entered, zero stars, the mountain never climbed.
2. **Exploration by mechanism, not by intelligence.** Rings, RND, scene bonuses, HER,
   place graphs: each was Goodharted (door oscillation, moat swimming, water novelty).
   Every cure was a human reading film and patching reward code in a Claude session.
   The intelligence of the system lived outside the agent.
3. **Infrastructure ate the project.** v3: 32k lines of orchestrator, 37k lines of tests,
   ~10k lines of learning code. Nine soaks died on ledger, lock, and admission bugs. The
   learner made 93 gradient steps in five hours. v3 never learned anything, live, ever.
4. **The purity rules blinded the coach.** "Pixels only, everywhere" plus cryptographic
   reward capabilities and sandboxed checkers made measurement so expensive that the
   system could not even tell the coach Mario's altitude. A human coach with a map would.
5. **The wrong body.** A 4096-d RSSM with DINO stamping, an act service on the 2080 Ti,
   and 12 emulators contending for one GPU: 350 ms p99 latency, 38 observations/s.
6. **Scripted "menu pilots" and "seed players"** tried to make a 2-second-latency VLM do
   motor control. It cannot, and it never needed to.

## 1. What the agent is

Like a person: a fast **body** that acts at 10–20 Hz from pixels and gets better by
practice, and a slow **mind** (the coach, a local LLM/VLM) that watches, decides what to
practice, writes down what it learns, and composes skills into play. The mind's latency
does not matter because the body is autonomous within a skill.

The loop that previously ran in Claude sessions — look at clips, notice the objective is
wrong, rewrite the reward, restart practice from a better start, verify — now runs
inside the agent, continuously, on the owner's own GPU. That is the sense in which this
is a true agent: it improves itself without a paid session in the loop.

## 2. Principles

- **No external gameplay data.** No human demonstrations, videos, or walkthroughs. The
  coach's general knowledge from pretraining is allowed (a first-time human player also
  arrives knowing what a door is).
- **Pixel-only body.** The policy sees frames and its own previous action. Nothing
  privileged ever enters `agent/body.py`. This is what makes the body deployable on games
  that expose nothing.
- **Privileged coach.** The coach and the reward programs it writes may use whatever the
  environment exposes (SM64 port: scene, position, stars, death; Isaac Lab: full sim
  state; a live shooter: nothing, so the coach writes pixel detectors instead). The
  measurement interface is one dict per step (`agent/measure.py`); adapters fill what
  they can.
- **States are earned.** Every start state comes from the archive, and the archive holds
  only states the agent reached itself from the power-on root. The declarative boot
  record through the menus is the one scripted sequence.
- **No routes in code or prompts.** Nothing game-specific beyond names and the adapter.
  The coach defines *what* to learn (goal, reward, start ladder), never *how* to move.
- **Behaviour is the scoreboard.** Fresh-boot, body-alone evaluation. Numbers can lie;
  clips are attached to every practice report so the coach (and the owner) see the play.
- **Boring infrastructure.** Files, JSON, PNG, one PyTorch process. Add machinery only
  when a measured failure demands it.

## 3. Components (`src/agent/`)

### 3.1 Gym — `sm64_env.py`, `archive.py`, `mock_env.py`
- `Sm64Fleet(n)`: N hidden native instances. Boots from power-on via the declarative boot
  record in ~3 s. Two stepping modes because frame readback, not game logic, is the
  bottleneck on this box:
  - **blind** (`step_blind`): STEP with rendering muted, telemetry only — **~3000
    decisions/s** with 8 instances. Used for discovery.
  - **sighted** (`step`): ACTFRAME, frames + telemetry — **~360 decisions/s** at 160×90
    regardless of instance count (shared readback ceiling). Used for practice and play.
  Instance 0 captures at 320×180 for the coach's eyes; the rest at policy resolution.
  Savestates are in-memory blobs (6.6 MB, ~1 MB zlib); save/load is sub-millisecond.
- `Archive`: Go-Explore cells keyed by (scene, area, stars, x/200, y/120, z/200) with
  the savestate that first reached them, parent cell, depth, thumbnail. `chain(cell)` is
  the root→cell path and doubles as the reverse-curriculum ladder. Selection weight
  1/√(1+chosen) shaped by the coach's focus (scene weights, prefer high/far/new/frontier,
  near, height band). A cell is minted only after its key has held for 3 decisions (a
  place is somewhere you can stay, so mid-jump states are not cells), at most 4 per env
  per rollout (the rest are rediscovered from those). Savestates are stored as zlib'd
  xor-deltas against the parent with a full keyframe every 8 levels (a 2-step child is
  57 KB instead of 2.6 MB), compressed and written on a background thread parent-first
  with backpressure, so discovery never waits on zlib. The first live run wrote 6 GB
  and ran at 55 decisions/s because it did none of this.
- `MockFleet`: a CPU world with the same interface (two scenes, a moat with one bridge,
  a door, a star) so the whole loop is tested in minutes without the emulator.

### 3.2 Body — `body.py`, `ppo.py`
- IMPALA-style residual CNN over 2 stacked 160×90 RGB frames → 512 → concat skill
  embedding (32) and previous action one-hot (36) → GRU 512 → five categorical pad heads
  (stick 25, A, B, Z, C 5) and a value head. 10M parameters, ~2 ms per batched step.
- Recurrent PPO: rollouts of 128 steps, GAE, clipped objective, entropy bonus (0.004: the
  five heads' entropies add, so this matches the usual single-head 0.01–0.02), running
  return normalization, two minibatches of whole env sequences, lr 1.5e-4. Nothing exotic.
  The step size was tuned from live evidence: 512-sample rollouts in 128-sample
  minibatches at 2.5e-4 gave clip fractions of 0.44 and rung rates that slid while
  "training" (policy churn); healthy is 0.1–0.2 with entropy trending down. Entropy is
  kept in a band [2.5, 4.5] by a controller on the coefficient (a fixed 0.01 sat at ~6.0
  forever; a fixed 0.004 collapsed to 0.12 and the body could no longer explore), and
  every head mixes in 1% uniform probability as a hard floor against collapse. Acting and
  learning overlap: the fleet is stepped with an actor copy while the previous rollout
  trains on a background thread; the actor is refreshed after each update (one rollout
  stale at most), so PPO updates no longer block the emulators.
- One body **per skill**, warm-started from the latest trained body. Sharing one body across
  skills forgot them: live, castle entry went from 12/16 to 0/16 while the same body spent
  two hours on the Bob-omb skills, even with distinct skill embeddings. Warm starts keep the
  transfer (the inside leg of the castle learned in 150 s from the castle-entry body);
  separate checkpoints keep finished skills finished. `play` and `evaluate` switch bodies
  per skill. Distilling the library back into one body is the road to a single 20 Hz agent
  and stays on the backlog until the library is worth distilling.

**Two encoders, one body.** `encoder="cnn"` learns vision from scratch (IMPALA CNN on a
two-frame stack, ~10 M parameters). `encoder="dino"` reads the current frame through
the same frozen DINOv2-small used for place codes (grid-pooled patch features, 4,608-d)
and trains only the head, GRU and policy (~4 M). The frozen model is shared per device,
never checkpointed, and its features are cached as the rollout's percept, so PPO never
re-runs it. Checkpoints record their encoder and the coach keeps each skill's kind; a
run's `--encoder` sets the kind for new skills. Measured on SM64 (2026-09-02, same
13-rung castle-entry ladder, fresh bodies, 20 minutes each): both reached rung 10 of 12;
the pretrained body climbed a rung slightly sooner per decision but ran at 183 vs 235
decisions/s (the frozen model runs every step), so in wall-clock it was a wash and the
CNN stays the default. The option matters for photoreal games where vision from scratch
is the bottleneck, not for SM64's flat-shaded frames; it will be re-measured there.

### 3.3 Practice — `practice.py`, `programs.py`
A practice is (ladder of archive cells hard→easy, program, horizon, budget). The
program is small Python the coach writes:
```python
def reward(prev, cur, ctx) -> float      # dense, small
def success(prev, cur, ctx) -> bool      # ends the episode with +bonus
def failure(prev, cur, ctx) -> bool      # default: death
```
`ctx` carries the start and goal measures, the chain root→goal, a scratch dict, and
`progress_along(points, pos, last)`: dense progress along the agent's *own* discovered
path, which is route-agnostic and works for any goal cell. Promotion happens when the
current rung clears 0.7 over its last 16 episodes, or when the next harder rung's probe
episodes already do (ladders are not monotone in difficulty: a rung can sit on a hilltop
detour the babble took, and live the harder rung ran 0.75–0.94 while the detour rung sat at
0.4). Rungs are spaced by distance
travelled along the chain (≤1200 units) and by babble time (≤80 decisions), with a rung at
every scene change: discovery chains wander and neighbouring cells can be a whole rollout
apart, so spacing by cell count once put a rung on a hilltop 4,700 units from the next
one, and that rung sat at 0.0 success for a thousand episodes. When discovery mints a cell in
a new scene it records the last measure in the old scene (`entry_from`), and the chain
carries that point, so progress keeps its gradient through the door instead of peaking at
the cell before it. Scene transitions are also **world knowledge**: every forward scene
change a practice triggers is recorded in the archive as "from scene A you enter B at about
(x,y,z)", and any later practice whose chain crosses A→B without its own point inserts the
shared one (live: the Bob-omb skill's outside rungs had no castle-door shaping until this,
because the door had been learned on the castle-entry skill's chain). The episode horizon
grows with a rung's distance from the goal (60 decisions per rung to go, capped at 3× the
base). Skills compose: `define_practice(start_skill=A)` makes the new skill's hardest rung
the **handover states** of A, the actual end states of A's successful episodes (minted as
retired archive cells during A's evaluations and plays), so the next skill is practised
from exactly the distribution it will be handed in `play`. Live lesson: an inside-the-castle
leg practised from a deeper lobby savestate went 0/8 when handed the interior spawn by the
castle-entry skill, and walked back out the door. `start_cell` is the manual form. The
advice line points the coach at this decomposition when a chain crosses a scene another
skill already reaches, and at retiring whole-journey skills a composed pair supersedes. Cells discovered before entry recording existed get their transition
point *learned*: a practice records the last spatially continuous old-scene measure of
every successful scene change (the emulator zeroes Mario's position for a few frames
while a scene loads, so discontinuous measures are ignored), shapes toward the running
mean, and persists it into the goal cell. Three lessons paid for live: a template whose progress stopped at the
last same-scene cell taught the body to loiter there; a template that paid the whole
starting progress on an episode's first step swamped the return normalizer; and a
ratchet that charged every step spent below the best progress produced timeout returns
of −100 to −320 against a +10 success. Shaping is now a plain potential difference
(progress now minus progress last step), so an episode's shaping is bounded by the ladder
length. A mock A/B (same archive and ladder, 2 seeds × 60k decisions) found the ratchet
and the potential difference within noise of each other (rung-1 rates 0.92/0.75 vs
0.83/0.50, easier rungs at 1.0 for both), so the bounded one stays. Verify a reward
program on synthetic transitions before trusting its curve. Reverse curriculum starts at
the rung nearest the goal and promotes when the last 16 episodes at the current rung
clear 0.7 success; 25% of episodes replay easier rungs, 15% probe the next harder one.
Every practice writes `practice.jsonl` (curve), `episodes.jsonl`, 8-frame clip strips
of recent successes and failures, and `body.pt`.

**Rungs come from the archive, not only from the chain.** A chain is one babble path; a
single hop in it can span thousands of units (a fall, a throw). When two consecutive rungs
are farther apart than the gap limit, the ladder takes archived cells that lie in a corridor
around that stretch, spaced along it (`_fill_gaps_from_archive`). A skill stalled on such
a rung gets told to explore near it and redefine, which rebuilds the ladder with the new
cells and keeps the body checkpoint. Filled rungs are second-class: they come from other
branches and can sit in another phase of the game (the boss ladder's filled rungs were all
pre-dialog states; the clip showed the text box opening), so thinning drops them before
chain rungs and the rung nearest the goal is a chain cell whenever the chain has one.

**Dying is not a free exit.** Every step costs a little, so with no failure cost a
hopeless episode is best ended by a fall; the boss practice's clips showed exactly that
(start next to King Bob-omb, run off the summit, die). Failure now costs
`failure_penalty` (1.0), and inside the last 800 units to a goal the reference program adds
a fine distance potential, since chain points there are hundreds of units apart.
`define_practice(fresh=true)` starts a body from scratch when warm-start habits are the
problem.

**Exploration boost.** Go-Explore finds objectives by uniform babble; a trained body's own
action distribution can be unable to reproduce one from a rung (the boss grab: 2,000
episodes from 300-800 units without a single grab, the runner's habits leading it off the
summit). When a rung has 200 episodes and no success, the behaviour policy's uniform
mixture rises from 1% to 10%, then 25%, then 60% while the rung yields nothing, until it has
three successes; the mixture is recorded per rollout so PPO's importance ratio stays exact.
Per-step uniform noise jitters in place, so at the top level half the episodes are driven by
discovery's coherent babble from the start instead (off-policy, masked out of PPO); their
successes, like every practice success, are kept as routes and imitated.

**Start diversity at the objective.** The easiest rung is a *set* of the goal's own chain
cells within 700 units of the goal, sampled per episode. A single start near an objective
can be systematically wrong for it (from the post-dialog cell beside King Bob-omb the body
was thrown off the summit every episode; the babble that grabbed him happened to be behind
him). Whatever moment made the babble succeed is then among the starts, and the first
successes give the rung its learning signal.

**Self-demonstrations.** Every cell remembers the babble segment that minted it, so the
archive holds a replayable route from any ancestor to any state it has reached - the agent's
own lucky successes, however they happened. When a rung has few successes, a share of
episodes replays the recorded route from that rung to a state satisfying the goal; those
steps are masked out of the on-policy loss and imitated with a self-imitation term. One
success by babble becomes a demonstration instead of a one-in-a-thousand event; PPO then
generalises from the nearby sampled starts. The boss grab was reached once by babble and
once in 4,000 practice episodes before this.

**A goal is a state, not a spot.** The reference program's success requires the goal
cell's scene, place, *and* progress counters (a held boss, a collected star). Before this,
an objective cell's practice was solved by standing next to King Bob-omb; the easiest
rung passed at once and the skill would have learned nothing about the grab.

### 3.4 Coach — `coach.py`, `llm.py`
Any OpenAI-compatible endpoint with images. Today: Gemma-4-26B-A4B (Q4) on the second
4090 via llama-server, ~5 s per decision. Tools: `look`, `archive_summary`,
`show_cells`, `chain`, `explore`, `define_practice`, `run_practice`, `evaluate`, `play`,
`notebook_read/write`, `done`. Each turn: system prompt + notebook + last few tool
results (+ images from the latest) → reasoning → exactly one tool call. Transcript,
notebook, and skill library are plain files under `<run>/coach/`.

The coach is the only component that "knows" anything about games. A stronger model
drops in by changing `--llm-url`; an API model can be pointed at for a rare deep
review; a `MockLLM` scripts the loop for tests.

**Stalls are read from the curve, not from patience.** A training skill whose current
rung has been flat for 30 minutes in its persisted curve (`stalled_minutes`, across
runs) is parked as `stalled` at coach start and after every `run_practice`; the advice
stops asking for it and moves to objectives (a progress counter that first rose) or to
exploration of the newest scene. Running it again after changing the ladder, program,
or horizon un-parks it.

**Saturation is read from yield.** Every `explore` records, per targeted scene, the
minutes spent and the cells gained (`coach/explore_log.json`). A scene whose last 15+
targeted minutes gained under 3 cells a minute is saturated and `explore` refuses it
with the numbers, until a new skill reaches a new part of it. Coaches 23 and 24 would
otherwise have kept mining a 100-cell courtyard at 2 cells a minute.

## 4. The learning loop

1. **Explore** (blind, fast): branch from archived cells, babble, mint firsts. Entering a
   new scene mints a `first_of_level` cell and an event the coach sees.
2. **Define**: the coach picks a goal cell (a new scene's first cell, a high place, a
   star), a ladder from its chain, and a program.
3. **Practice** (sighted): PPO from ladder starts; promote rung by rung to the root.
4. **Evaluate**: success rate from a rung, no learning, clips attached.
5. **Play**: chain skills from the root on all instances; where the chain breaks, the
   junction becomes the next practice (end states of skill A are starts for skill B).
6. **Distill** (next): merge practiced skills into one skill-conditioned body and run
   long body-alone episodes; the coach only intervenes on stalls.

The coach decides cadence, but the default is: explore until a new scene appears,
practice it to the root, play the chain, explore again from the new frontier.

## 5. Measured on this box (2× RTX 4090, 24 cores; 2026-09-01)

| what | number |
|---|---|
| boot 8 instances from power-on to playable | 3.3 s |
| blind stepping, 8 instances | 2970 decisions/s |
| blind discovery incl. archive writes, 8 instances (round 3) | ~1200 decisions/s |
| sighted stepping, 8 or 12 instances, 160×90 | 360 decisions/s |
| sighted stepping, 8 instances, 320×180 | 157 decisions/s |
| sighted practice incl. PPO updates and resets, 8 instances | 148 decisions/s with a blocking learner; 193 with the asynchronous learner (30-min live block); sampling fixes since |
| savestate | 6.6 MB, save/load < 1 ms |
| coach decision (Gemma-4-26B-A4B, one image) | ~2–5 s |
| mock gym: discovery → full skill from root | 47 s, 16k decisions, 0.75 success (was 134 s / 45k before the async learner and template fixes) |
| live SM64: power-on → castle interior discovered, no teacher, no route knowledge | ~30 min of blind discovery (three rounds; the fast archive did it in 5 min) |
| live SM64: body-alone castle entry from power-on, sealed evaluation by the coach | **12/16 = 0.75** after 65 min of practice from a fresh body (previous stacks: 0/12, 1/16) |

## 6. From SM64 to "any 3D game"

Nothing outside the adapter names a game. The whole loop reads one object,
the **GameSpec** (`gamespec.py`), which a new game supplies and nothing else has
to know about:

| Part of the spec | What it declares | SM64 | Mock gym (tests) | A PC game (GTA/Fortnite-class) |
|---|---|---|---|---|
| `ActionSpace` | factored discrete heads (name, size) | stick 25, A/B/Z 2, C 5 | move 9, jump 2 | mouse-delta bins + key chords |
| `MeasureSchema.scene_field` | which measure names the scene | `level` | `level` | a HUD/loading detector, or place code cluster |
| `place_fields` / `place_res` | coordinates for the cell key, or **empty** | x,y,z / 300 units | x,z or none | none: `m["place"]` from pixels |
| `progress_fields` | counters that split cells | stars, holds_boss | stars | coach-defined detectors (kills, cash, objective) |
| `death_field`, `pause_field` | episode ends the adapter can see | `dead`, `paused` | same | detectors |
| `tier` | restore ability: A savestate / B checkpoints, VM snapshot / C none | A | A | B (VM snapshot) or C (live match) |

The body is built from `spec.actions`; babble, the archive's cell key and density
grid, ladders (`ladder_from_cells` spaces by distance when there are coordinates and
by babble time when there are none), the reference reward program (`pos`, `dist`,
`SCENE`, `code_progress`), the coach's MEASURE documentation and its advice all read
the schema. The mock validation ran the entire loop with **its own two-head pad and no
coordinates at all**: cells keyed by a visual place code, the second scene discovered,
its entry learned by practice. That validation remains available in git history.

**Place without coordinates** (`place.py`): DINOv2-small (frozen, on disk) patch
tokens average-pooled onto a 3×4 grid and concatenated (the global CLS token is
useless for place: 0.94–0.98 cosine across a whole field; the grid feature falls from
0.98 at 30 units to 0.89 at 1,200 and 0.69 across scenes), then an online
nearest-centroid codebook. The threshold is the place size, and real frames need a looser one
than synthetic ones: on 2,500 archived SM64 frames (one per 300-unit cell, camera free), the
visual nearest neighbour is a median 787 units away in the world and in the same scene 99% of
the time; at threshold 0.85 a code covers 1.7 telemetry bins (~500 units), at 0.95 every frame
is its own code (TV-mode discovery minted 934 cells in five minutes that way). TV mode defaults
to 0.85; the mock's near-identical frames use 0.95. A code is a label, so progress along a
chain of codes is the chain index (`code_progress`).

**Measurement the game does not expose** (`detectors.py`): the coach writes
`detect(frame) -> number` (a HUD crop, a colour count, a bar length), it is validated
on live frames, and the value rides every sighted step as a measure field, usable in
reward programs, cell keys, and `look()`, and a detector's first rise in some cell is an
objective exactly like a star counter's. On a platform that exposes no counter at all the
advice asks for a detector first. The slow model compiles its judgement once; the cheap
function runs at frame rate. Sandboxed: an allowlisted importer only.

**TV mode** (`tv.py`, `--tv`): the setting to design for is a person on a couch: a
screen and a controller, nothing else. `TVFleet` wraps any fleet and discards every
measurement the platform happens to expose; what remains is the frame, a place code
from the frame, and the detectors the coach writes. The mock validation discovered and
learned its second room this way with its coordinates and scene id hidden. SM64
telemetry, where the run keeps it, is an
accelerator for the coach, never something the loop requires.

**Restore tiers.** Go-Explore needs "go back there", and platforms differ:
- **A** savestates (SM64, Isaac Lab, any emulator): instant.
- **B** a VM/hypervisor snapshot around the game process: a universal savestate for
  single-player PC games (seconds per restore), plus in-game checkpoints as anchors.
- **C1** no snapshot, deterministic restart (`restore.py`, `ReplayFleet`): the blob
  *is* the input history since the restart; restore = restart and press the same
  buttons again, on just the instances being restored (`step_subset`). A restore
  costs as many decisions as the route is long, so ladders stay short and starts
  are reused: in the mock's couch test the replays cost 1.5× the decisions the
  practice itself made. Stochastic games land nearby rather than exactly; practice
  trains the body to cope. The couch setup (TV mode over replay restore) runs the
  whole loop in the historical mock validation.
- **C2** no restore at all (`approach.py`): each practice episode starts from the
  game's own restart (`fleet.restart`) and an *approach* plays the already-learned
  skill chain (each with its own body) until the leg being practised begins; those
  steps are recorded with `valid=0`, so PPO's advantages, losses and bootstrapping
  skip them. The coach switches to this automatically when the platform has no
  `load`. Tested on the mock: with a scripted approach the body learns the room entry
  while every episode is paid for from the restart; with a *learned* leg as the approach
  (its own body, its own program), it arrived 301 of 334 restarts and the next leg
  reached a 0.92 success rate with no restore anywhere - the skills are the way back. Discovery works the same way: every batch restarts, the approach plays the skill
  chain to the edge of the known world, and babble starts there; cells minted this way
  are places (empty blobs), not starts, and the frontier moves only as new skills reach
  farther. What C2 does not cover: opponents in live games, which need league play
  against the agent's own checkpoints in private matches.

**Honest compute.** SM64 gives 255 decisions/s across 8 native instances here; the
sealed castle entry took about 1.4 M decisions (~1.5 h). A PC game running at 1× on
one GPU gives 10–20 decisions/s per instance, so 8 instances give 100–160/s: the
same skill would take 2–4 h, a hundred-skill city weeks, and the second 4090 is
needed to run instances, not to train. The library of one-leg skills, the notebook, and
warm starts are what keep that linear rather than exponential in map size. What does
not transfer without new work: multi-agent play (league infrastructure), and input at
20 Hz through a real windowing stack (the injection latency budget).

## 7. Running it

```bash
python src/agent/run.py bench --envs 8                               # throughput
python src/agent/run.py explore --out runs/agent/<run> --minutes 10  # discovery
python src/agent/run.py practice --out runs/agent/<run> --goal-cell <id> --minutes 60
python src/agent/run.py coach --out runs/agent/<run> --hours 8       # the agent
```
Coach model server (second 4090): see `src/agent/run.py coach --help` for the
llama-server line; health at `http://127.0.0.1:8090/health`.

**Verification bar:** body-alone, fresh-boot
evaluation. Report zeros. Watch clips before believing curves.

## 7.1 Evidence that the coach loop works (2026-09-02, Gemma-4-26B-A4B, unprompted)

- Live SM64, third session: `archive_summary` → `chain(9508)` → `define_practice(reach_castle_inside,
  rungs=10)` → `run_practice(30 min)` as its first four turns.
- Live SM64, first session: `survey` of frontier thumbnails → `explore(near_cell=…)`.
- Mock gym: after two 10-minute practices it saw stage 2 stuck at 0.0 while rungs 3–5 were
  0.62–1.0, ran `evaluate(stage=2)` (0.0/16), wrote "the curriculum is too coarse", and
  defined a second practice with a 15-rung ladder. That is the Eureka-style reflection loop
  running on a local model, on data the agent generated itself.
- Live SM64, castle entry: with rungs spaced by cell count the curriculum sat at 0.0 on a
  hilltop rung for 2,000 episodes; with rungs spaced by path distance it promoted twice in
  the first 12 minutes (rung 12 → 10 of 13, 251 decisions/s), the first live climb.
- Live SM64, castle entry, fresh body with the entropy floor/controller and the tuned step
  size (2026-09-02 04:27–04:57): **seven promotions in one 30-minute block**, rung 12 → 5
  of 13; rungs 12–8 at 1.0, rung 6 at 0.81, rung 5 at 0.44 and rising; entropy 4.2–4.6,
  clip fraction 0.17, 255 decisions/s, 1,971 episodes. The body enters the castle from
  pixels starting ~6,000 units away, and the coach kept the practice running unprompted.
- 05:31 the curriculum reached rung 0 (the boot root) and completed at 0.75; coach 14's first
  unprompted turn was `evaluate(stage=0)`: **12/16 body-alone castle entries from power-on**,
  then `play` from the root. Roughly 1.0M decisions and 65 minutes from a fresh body.
- 07:36, skill composition by the coach's own judgement: after the whole-journey Bob-omb
  skill stalled on an outside rung, it wrote "castle entry is already a completed skill, I
  will split the task" and defined `reach_bobomb_battlefield_from_castle_inside` with
  `start_cell` at the chain's first interior cell (a 10-rung ladder inside the castle), then
  ran it; two promotions in its first 15 seconds.
- Observed weakness, now guarded: while the body worked on the stuck rung, an easier rung's
  rate fell from 0.75 to 0.06 (interference; live: 0.81 to 0.12). The curriculum now
  replays easier rungs in proportion to how far they have regressed from their best, with
  the replay share itself growing from 30% to 60% with the worst regression, and the
  practice report lists regressions so the coach sees them. With the guard, a later 30-minute mock
  practice (399k decisions, 17k episodes) held rungs 2–5 at 1.0 while rung 1 (a timed jump
  over the moat) stayed hard, best 0.12 — the report makes such junctions legible.

**7.2 First objective (2026-09-02 12:16, coach 26, unprompted).** After the hunt recipe
was made concrete, the coach's first call was `explore(focus={"levels": {"9": 5},
"exclude_levels": [16], "y_min": 1453, "prefer": "high"})`. In 15 minutes the highest
known point of Bob-omb Battlefield went from y 2,030 to 4,978 and the archive minted
six cells with `holds_boss` set at the summit: the agent had grabbed King Bob-omb during
babble. Two hours of uniform "prefer high" across all scenes had not moved the maximum.
The first such cell is now the objective the advice points practice at.

## 8. Backlog, with the gain each is worth

- **Async frame readback in the native port** (ring of staging textures, map N frames
  late): sighted stepping from 360 to ~1000+ decisions/s. Requires a native rebuild.
- **Rich per-step measurement** (`OBS`: health, coins, floor height, Mario action id) as
  an opt-in for programs that need it.
- **Skill distillation and long-horizon play** with the coach as a supervisor at 0.1 Hz.
- **Visual cell keys** (DINOv2) for scenes without position telemetry.
- **A world model** as a sample-efficiency upgrade for practice, not as a foundation.
- **Daily deep review by an API-class model** on a token budget: reads the notebook,
  curves, and clips; writes lessons and a plan. The local coach executes.

## 9. What happened to the v3 code

Kept and reused: `src/sm64rl/` (native transport, telemetry, artifacts) and the boot
action record `configs/boot/sm64_menu_v1.yaml`. The v3 and earlier implementations were
removed after their measured results were preserved in `docs/RETROSPECTIVE.md`. The gate
is fresh-start, body-alone behaviour in mock environments and live games.
