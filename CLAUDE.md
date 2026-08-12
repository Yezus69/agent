# SM64 agent — session bootstrap (GOAL-CONDITIONED; nothing running)

## Read first
1. `docs/architecture-v3-2026-08-11.md` — the single source of truth:
   mission, rings, the learner-in-the-loop design, milestones M0-M5,
   and the complete 10-rule process. When this file and the
   architecture disagree, the architecture wins.
2. `docs/findings.md` — validated empirical facts and operational
   traps. Binding. Do not re-run experiments it already answers.

## Mission (one line)
A general agent that LEARNS to play games from pixels and beats them:
learned policy trained by RL on ring-2 telemetry reward in savestate
practice, claims earned on fresh boots acting from pixels only.
Priors allowed: DINO, Gemma. No hand-written routes or per-star
rewards. Game-specific code lives only in the per-game adapter.

## NOTHING IS RUNNING. The agent is now GOAL-CONDITIONED.

`runs/v3/STOP` is deleted; no fleet is up.

### What changed on 2026-08-12, and why

Three dense progress mechanisms were built here, each aimed at the
obstacle in front of the agent at the time: visual prominence for the
lawn (REFUTED at range — an orientation signal is satisfied by aiming),
a displacement ratchet for locomotion (satisfied by FALLING; five hours
of it taught the agent to live in the moat), and scene-transition
portals for doorways (WORKS — 8079 -> 235 units in 22 minutes — and
CEILINGED, because a scene-graph climber carries zero information about
anything inside a scene, and the first star is at the top of a mountain
with the scene channel constant the whole way).

The shared defect was never the quantity chosen. **THE POLICY HAD NO
GOAL INPUT**, so nothing in its observations distinguished one objective
from another and every new objective needed new reward code. That is the
failure signature to never repeat.

**THE ACCEPTANCE TEST FOR EVERYTHING NOW IN THE TREE, and hold every
decision against it: a NEW OBJECTIVE MUST COST DATA, NOT CODE. Porting
to a second game must still cost nothing beyond the adapter.**

### The general mechanism (built, offline-probed, live-smoked)

- **A GOAL IS A PICTURE** (`rl/goals.py`): an image, the ring-2 state it
  was captured at, and its provenance. Only the image reaches the
  policy. `PolicyObservation` now carries a FIELD WHITELIST and every
  field is constructively proven to be a uint8 image and to refuse
  telemetry-shaped values. A new objective is a new picture.
- **HINDSIGHT MANUFACTURES GOAL-DEPENDENT DATA.** Every sampled window is
  relabelled with a state the agent actually reached in it, which finally
  answers the five-times-measured finding that goal-conditioned behaviour
  never emerges without goal-dependent data. A relabelled goal is a frame
  from the window itself, so it is a POINTER and costs no memory.
- **A LEARNED REACHABILITY METRIC** (`rl/reach.py`): d(s,g) in expected
  DECISIONS, a quasimetric by construction (IQE head), trained by QRL —
  the only thing asked of the data is that consecutive decisions are one
  decision apart, and maximising the spread of everything else under that
  constraint recovers SHORTEST-PATH distance. Scene crossings are
  ordinary edges, so ONE metric spans a scene graph and SUBSUMES the
  portal potential rather than sitting beside it.
- **THE WORLD MODEL STAYS GOAL-AGNOSTIC.** Dynamics do not change because
  the agent wants something, so one world model serves every goal; the
  goal conditions the reward head, continue head, critic and actor and is
  held constant through imagination.
- **GEMMA IS THE GOAL-SETTER** (`rl/goalsetter.py`): elicit objectives
  generically, GROUND each against the agent's own frames, box the thing,
  emit the frame as a goal. It never ranks. `config.goal_selector`
  switches between `novelty` (the control) and `reasoner`, and nothing
  else in a run differs — that is the A/B.

### THE KILL-PROBE RESULT (offline, 3.20M logged decisions)

Criteria written before the numbers. Full table in findings.md.

- **C4 THE MOAT, Euclidean-matched to 0.3%**: water states read 439
  decisions from the castle door, states level with it 148. Ratio 2.96 at
  30k steps, **3.29 at 60k**, permutation p = 0.0005. Euclidean's own
  ratio after matching is 1.00 by construction.
- **C6 GROUND TRUTH** (written AFTER C3 failed, disclosed as such): of
  3000 matched water states, **ZERO** were ever on a trajectory that
  reached the door, against 3.57% of the level ones.
- **C3 FAILED AS WRITTEN** (learned 0.687 vs Euclidean 0.689) and the
  criterion had no discriminating power: every state with transit ground
  truth is on the open lawn, where Euclidean already IS the truth. The
  metric MATCHES Euclidean where Euclidean is right and departs from it,
  correctly, where it is wrong.
- **Cold start on 5% of the runs makes the moat result STRONGER (6.57).**
  The corpus is an accelerant, never a dependency.

### THE OPEN PROBLEM, restated after this session

The mechanism has a dense signal toward any goal a picture can name and
hindsight to train on, and it now has ONE HOUR of live evidence: two
30-minute arms, 1333 and 1260 train steps, 46 goal arrivals between them,
**0 scene advances and no approach to the castle door** (closest 5853
against portal-2's 235 with a hand-aimed portal target).

**So the honest state is: the loop runs, it learns to reach goals it is
given, and the goals it is being given are not worth reaching.** Every
goal in both arms was a place the agent had already stood -- that is what
a goal minted from experience or bound to a frame IS -- so the whole
system is a very good mechanism for going back to where it has been.
Nothing here supplies a goal at a place the agent has NEVER been, and
that, not the reward, is what the next session has to solve.

Three things that would supply one, in order of cost:
1. **Replay-to-savestate** (untested): the phase2 logs carry `control`
   [T,3] per decision from power-on. Replaying to tick T and SAVEB gives
   start states -- and their FRAMES -- anywhere a logged trajectory went,
   including inside the castle and at the painting. Those frames are
   goals at places this agent has never been.
2. **The corpus as a goal bank.** 258,240 framed decisions on disk, with
   telemetry. Any of them is a legal `Goal`. This is an accelerant with
   the same disclosure discipline as a seeded portal: DATA, not
   competence, and no claim may credit one.
3. **Hindsight over a LONG run**, which is the only cold-start-legal
   source: goals get further out only as the agent itself gets further
   out. This is what the 15-hour budget is for.

Unspent ingredients, still true:
- 258,240 in-world decisions WITH pixel frames on disk (inventory below).
- The phase2 logs carry `control` [T,3] per decision from power-on —
  replay-to-savestate is untested and would place start states anywhere
  a logged trajectory went.
- The distilled prominence potential is valid where referent scale ~
  distance, i.e. CLOSE. Refuted only at range.

## State (2026-08-12 — GOAL-CONDITIONED, PROBED OFFLINE, SMOKED LIVE)

### The commands
```
.venv/Scripts/python.exe scripts/core/rl/practice.py --run <name> --minutes 30
.venv/Scripts/python.exe scripts/core/rl/practice.py --run <name> --minutes 30 \
    --set goal_selector=reasoner --set reach_path=runs/v3/reach/probe-final.pt
.venv/Scripts/python.exe scripts/core/rl/reach_probe.py --corpus runs/phase2/campaign \
    --corpus runs/core/c1 --goal-portals runs/v3/portals/portals.json \
    --goal-scene 16,1 --out runs/v3/reach/<name>
.venv/Scripts/python.exe scripts/core/rl/reach_probe_visual.py --corpus runs/phase2/campaign \
    --goal-portals runs/v3/portals/portals.json --out runs/v3/reach/<name>
.venv/Scripts/python.exe scripts/core/rl/seed_portals.py --corpus <dir> --out <json>
.venv/Scripts/python.exe scripts/core/rl/compare.py --a runs/v3/<a> --b runs/v3/<b>
.venv/Scripts/python.exe scripts/core/rl/claim.py --checkpoint runs/v3/<name>/checkpoints/latest.pt --boots 20
```
Baselines: `claim.py --arm random|babble --boots 20`. A claim run picks
up the goal bank beside its checkpoint automatically.
Gemma: `llama-server.exe -m <gemma-4-26B-A4B Q4_0.gguf> --mmproj <mmproj>
--port 8090 --jinja --device CUDA0 -ngl 999 -c 16384 --parallel 4`
(sampling params in findings.md). It is needed DURING a
`goal_selector=reasoner` run — put it on the 4090 the learner is not
using, and keep it up for the control arm too so the two arms differ in
one thing only.
Green: `.venv/Scripts/python.exe scripts/core/tests/run_all.py`
→ "ALL GOLDEN TESTS PASS (35 suites)".

### THE GOAL A/B: RUN, AND IT IS A NULL AGAINST THE REASONER
`runs/v3/ab-novelty` vs `runs/v3/ab-reasoner`, 30 min each, 8 instances,
identical config except `goal_selector`. Scored by `compare.py` on a
reference NEITHER ARM PRODUCED (the mined castle-door portal).

- **closest to the reference: A 5853, B 6122.** The control got closer.
- **scene advances 0 vs 0**, binomial p = 1.0.
- **the reasoner arm explored 29% less** (novelty cells 917 -> 651,
  median radius 327 -> 201) — which REPLICATES the 2026-08-11 prominence
  A/B's signature exactly. Twice now, a run given the reasoner's
  construct has narrowed its own coverage.
- The mechanism worked: 140 objectives elicited, 51 grounded, 21 emitted,
  7370 VLM calls, 0 failures. It was a treated arm, not a silent control.
- n = 1 per arm. This does not refute the reasoner; it says there is no
  evidence it helps at this budget and the direction is against.

The arms CANNOT run concurrently as separate processes —
`src/sm64rl/backend2.py` takes a named singleton mutex per PYTHON
PROCESS — so a repeat costs two slots, not one.

### THE INTER-SCENE MECHANISM (built, measured, ceilinged — see the top)
The previous session killed the visual-prominence potential and wrote
the law: a visual signal at distance is an ORIENTATION signal, and an
agent satisfies it by AIMING. The next mechanism needs a term that pays
for LOCOMOTION, or a referent that grows as the agent moves.

**PORTALS invert the question.** Instead of asking a reasoner WHERE TO
GO, ask the GAME WHERE IT HAS EVER CHANGED. Whenever the adapter's
discrete scene channel changes between two decisions — in this run, or
in any logged experience — the state one decision earlier is a PORTAL.
Then `Phi(s) = -||pos(s) - pos(portal)|| / scale` has a gradient of
constant magnitude at every distance, points along the ground, and the
camera cannot move it by one unit. It pays for locomotion and nothing
else. `rl/portals.py` is game-agnostic; it needs only the scene channel
and the position channels, so it moves to game 2 with the adapter.

Rule 3 holds: nobody types a coordinate. A portal is mined by generic
code from the game's own telemetry record of its own state changes,
exactly as a savestate ring is mined from the agent's own play.

**The numbers that made it buildable** (all in findings.md):
- spawn (-1328, 260, 4664), deterministic; castle door portal
  (-0.5, 803, -3286.9); **8079 units apart**. Two independent corpora
  agree to 1.1 units (n=162 merged).
- The interior->Bob-omb Battlefield portal is in the logs too:
  (-5197, 307, -292), n=4+2. The route the mission names already exists
  as data.
- The straight line spawn->door is walkable: over 39 waypoints the
  nearest ever-occupied position is 167 units away on average.

**Three mechanical defects found and fixed** (each would alone have
been enough to produce the zeros):
1. `episode_max_ticks` was 600. The scripted baseline needed **min 786,
   median 926** decisions from first in-world tick to reach the door.
   No policy could have done the task inside the episode it was given.
2. Potential shaping with `gamma < 1` and `Phi = -d/scale` pays
   `(1-g)*d/scale` FOR STANDING STILL, proportional to distance from
   the target: +0.048/decision at the old settings, the size of the
   whole novelty bonus, pointing away. New `reward_shaping_gamma = 1.0`
   makes the sum telescope exactly.
3. The reward ratio was backwards: directed travel was worth ~2-3x
   wandering. It is now ~100x (scale 100, novelty .01).

**New generic primitives** (all off by default, all in findings.md):
`reward_displacement_weight` (locomotion ratchet — the cold-start half,
how an agent finds its FIRST portal), `approach` ring minting (the
reverse curriculum's ladder, bounded to ~40 mints by its own margin
rule), `terminate_on_new_scene_only` (walk THROUGH a known door, so one
episode can chain grounds -> castle -> course), `spawn_start_fraction`
(a share of episodes start where ring 1 starts), and fleet stagger.

**Honest disclosure.** `runs/v3/portals/portals.json` was seeded from
pre-existing logs, some produced by the frozen scripted BASELINE. That
is training data (ring 2/3), not competence: `summary.json` reports
`portals_seeded` separately from `portals_from_this_run`, and no
capability claim may credit a seeded portal. The seed is an accelerant,
not a requirement — the displacement ratchet plus novelty is the
cold-start path, and it is untested.

### Accelerants for the INTER-SCENE term (parked; the ceiling is above)
1. **Longer.** 15 h is ~46k train steps. DreamerV3 results are 100k-1M.
2. **Savestate seeding by replay.** The phase2 logs carry `control`
   [T,3] — the exact controller state per decision from power-on. If
   replay is deterministic (UNTESTED), replaying to tick T and SAVEB
   gives a ring of start states at chosen distances from the door,
   including inside the castle and at the BOB painting.
3. **World-model prefill.** `agent.replay.add(...)` is public and m0.py
   already does it. 258,240 in-world decisions with an actual pixel
   frame on disk (see inventory), plus actions and telemetry. Caveat:
   the live loop overwrites the prefill after `capacity` transitions
   per env, and sequences must be written contiguously into one env row.
4. **An interior prominence potential.** The law says prominence works
   where referent scale ~ distance, i.e. INSIDE a room. The castle
   interior corpus has the frames. Distil there, use the portal
   potential for the long range and prominence for the short.
5. **Gemma as the tie-break over portal destinations.** Naming + binding
   are its measured strengths; ranking is at chance. Give it decks of
   frames from each destination, have it name them, bind an elicited
   objective ("the first course a player should attempt"), and let it
   choose which portal the Director funds. UNBUILT.

### What is still refuted (do not revive without a new argument)
- A POINT target from binding a reasoner's words to frames.
- A POSITIONAL FIELD from per-frame VLM scores (R^2 .014, p .03-1.00).
- Cell-averaging to marginalise the pose out (never beats the null).
- The distilled prominence potential AS A NAVIGATION SIGNAL at range
  (|corr(phi, position)| <= .095; the with/without A/B moved the
  objective not at all and halved exploration).
- Open-ended "which of these shows the way onward" (chance, 5 draws).
What SURVIVED and is reusable: recognition (6/6), naming, GROUNDING AS
FILTER, the landmark/target split, spread-based referent selection, and
distillation at Pearson .94 for 4.2 ms/vec-step.

### M0 numbers (runs/v3/m0/, measured on the real emulator)
- Throughput, headless, IN-WORLD: 378 dec/s at 1 instance, 561 total
  at 4, 631 total at 8. Throughput is NOT the constraint.
- Savestate: SAVEB p50 3.7 ms, LOADB p50 3.4 ms, 6.6 MB payload.
- Reset script: 20/20 power-on → standing in the world, median 492
  decisions.
- Learner side: the DreamerV3 train step is KERNEL-LAUNCH bound. At
  96x96: 32x64 → 899 ms / 2277 replayed steps/s; 48x64 → 799 ms / 3844
  (11.2 GB peak). **batch_size 48 is now the default in flight** —
  measured 787 ms live. The GPU sets the practice rate: ~62 env
  transitions/s and ~0.86 train steps/s at 8 envs.

### Algorithm: DreamerV3 (committed)
Architecture §5's default. PPO + recurrent policy remains the named M1
pivot if Dreamer stalls.

### Ring discipline, enforced structurally
`PolicyObservation` (rl/ring2.py) has exactly one field: pixels.
Telemetry travels a separate named channel opened by declared consumer
(`batch.telemetry.open("reward_adapter")`), and a golden test
statically proves `rl/learner/` never imports telemetry, an adapter, or
a game. Rules 4 and 7 are test failures, not promises.

### Known tuning items (still open)
- **The goal loop's longest run is 30 minutes.** 1333 train steps, 147
  episodes, 27 goal arrivals, 0 scene advances. Nothing longer has been
  tried, and DreamerV3 results are 100k-1M steps.
- **EVERY GOAL IS SOMEWHERE THE AGENT HAS ALREADY BEEN.** See the open
  problem above. This is the binding limitation of the whole design as it
  stands, not a tuning knob.
- ~34% of goal offers are refused as ALREADY SATISFIED (60 of 237 in arm
  A). Visible in every summary, not yet tuned.
- A SEEDED metric keeps the tolerance it was trained with. `probe-state.pt`
  carries 0.01, which is unachievable, so `reach_lambda` pins at its
  ceiling (100) for the whole run and the metric slowly compresses
  (`reach_local` 0.75 -> 0.40 over 30 min of online training). Loading a
  metric should override its tolerance to the current default.
- The reachability metric is MONOTONE BUT COMPRESSED — it predicts ~141
  decisions where the truth is 380 (slope 0.28 at 30k, 0.21 at 60k). Fine
  for a potential, wrong as a literal count. `goal_reach_scale` absorbs it.
- `RewardSpec.goal_clip` has no Config field: it always equals
  `reward_clip`. Reachable only by editing code.
- Goal arrival terminates under `terminate_on_target`, not a flag of its
  own; a future `terminate_on_goal` would be a silent behaviour change.
- `--resume` does not restore the replay buffer. Prefer one long run.
- `config.dead_instance_ticks` is declared but consumed nowhere.
- `nominate_every_ticks` fires once immediately however large it is;
  with `nominator=none` that is a no-op.
- Every practice session needs a fresh pool root; the boot-lineage
  ledger refuses to re-mint generation 0 for an instance.
  `practice.py` timestamps the root per session — keep that.
- `SavestateRing.save()` deletes every `entry-*.state` before
  rewriting, and practice re-saves at every checkpoint: an externally
  injected ring entry must be dropped in BEFORE the session starts.
- Ring capacity 64 with FIFO eviction; an index with more rows than
  capacity silently evicts the earliest.
- The scripted BASELINE's DOORPUSH was NOT the mechanism behind its
  .800 entries (0 of 16 gate-window entries had a DOORPUSH in the
  preceding 120 decisions) — findings.md's near-field claim overstates
  it. Does not affect the baseline number itself, which reproduces
  exactly at 16/20.
- No live fleet runs without Asav's explicit go. The v3 stack honours
  `runs/v3/STOP` (checked every 200 vec-steps); the legacy phase-1c
  standing STOP file is unrelated to it.

## What exists
- `scripts/core/rl/` — the v3 learner stack. Game-agnostic except
  `rl/games/`:
  - **`goals.py`** the goal type, the goal bank, the goal potential, and
    the HINDSIGHT RELABELLER — the (env, slot) ring-2 mirror of the
    learner's replay, injected into the learner as a plain callable so
    the learner never learns what its numbers mean.
  - **`reach.py`** the learned reachability metric (IQE quasimetric, QRL
    objective, grow-mode and ring-mode stores). Read its header before
    touching it — it carries the law and the three refuted mechanisms it
    replaces. **`reach_probe.py`** / **`reach_probe_visual.py`** are its
    offline kill-probes, telemetry-side and pixels-side.
  - **`goalsetter.py`** the goal proposers behind `config.goal_selector`:
    `NoveltyGoalSetter` (the A/B control), `GemmaGoalSetter` (elicit →
    ground → box → emit a frame), `NullGoalSetter`, and the async wrapper.
    Nothing in it ranks.
  - `config.py` the ONE config object; `ring2.py` the ring boundary;
    `actions.py` the factored action space; `adapter.py` the per-game
    contract; `reward.py` generic primitives (potential shaping with
    its own `shaping_gamma`, event bonus/penalty, count-based novelty,
    scene discovery, the displacement ratchet).
  - **`portals.py` the mechanism under test**: places the scene channel
    has been seen to change, merged by proximity, with the continuity
    and dwell guards and the least-visited-destination choice rule.
    Read its header before touching it — it carries the law it obeys.
  - **`seed_portals.py`** mines a portal memory out of pre-v3 corpora
    (npz and per-tick jsonl), with the disclosure the seed requires.
  - `vecenv.py` the vectorized env — per-instance ANCHOR → LOAD → PLAY
    phase machine, pixel downscale, episode boundaries, fleet stagger,
    the retarget hook; takes a `pool_factory` so the machine is
    testable without the emulator.
  - `learner/` DreamerV3: `nets.py`, `replay.py`, `dreamer.py`.
  - `rings.py` savestate rings minted from the agent's own play, now
    including `approach` records; `director.py` Director v0 (Beta
    posteriors, 4p(1-p) frontier allocation, boot-anchor starts,
    per-scene task routing, durable journal).
  - `bridge.py` the reasoner boundary: `Ladder`, `FrontierNominator`,
    `GemmaNominator` (point-target output REFUTED; the grounding stages
    are the reusable part), `NullNominator`, `AsyncNominator`.
  - `field.py` the distilled prominence potential. Its header carries
    the full negative record; read it before reviving anything
    positional.
  - `experience.py`, `practice.py` (ring 3), `claim.py` (ring 1),
    `m0.py`, `distil.py`, `nominate.py`, `compare.py`, `gemma_probe.py`.
  - `games/sm64.py` the ONLY file that knows what SM64 is: state
    channels, star counter, scene identity, the reset script, and the
    historical-corpus field mapping.
- `src/sm64rl/` — env substrate: `sm64rl.env` with EnvironmentPool,
  savestates (`capture_slot`/`restore_slot`, `for_size`), telemetry-v1
  wire, process factory.
- `extern/sm64-port` (pinned submodule) + `scripts/patches/` +
  `scripts/build_sm64_port.ps1` — native game build.
- `scripts/core/` — 41 retained modules: evaluator instruments (eye,
  hudread, screenread, livesdigit, milestone_detect, judge, vlm),
  ledger substrate (options, taskstate, operators, planner, registries,
  buckets, goals, chains, sketches, elicit, scheduler), the frozen
  scripted BASELINE + reset donors (attempt2, entrychain, director,
  servo2, point_live, vmhop, p1config), features/episodes/
  chunk_actions/harness, and retained trainers (atlas2, place,
  place_head, evs, odometer, overnight1, pilot2).
- `scripts/core/tests/` — 30 golden suites + run_all.py, including
  static checks that no game name can appear in `rl/bridge.py` or
  `rl/field.py`.
- `.venv` = main env (REQUIRED for all python). `.venv-vlm26` = VLM
  runtime env.

## Data on disk (runs/ — LOCAL ONLY, never committed)
- runs/v3/ — the v3 stack's output: m0/, portals/ (the mined seed +
  its provenance report), <run>/ (config, metrics.jsonl, ledger.jsonl,
  checkpoints/ + checkpoints/goals/, rings/, claims/, experience/,
  ladder.json, portals.json, reach.pt, summary.json).
  bridge-{corpus,a,b}/ is the refuted prominence comparison;
  portal-1/ and portal-2/ are the closed portal runs.
  **reach/** holds the offline kill-probes: `probe-state.{json,pt}` (30k
  steps, the best-calibrated telemetry metric), `probe-final.{json,pt}`
  (60k, stronger moat and worse calibration — the dual runaway),
  `visual-probe.{json,pt}` + `.projection.npz` (the pixels-side one).
  **goal-smoke/ and goal-smoke2/ are the live smokes: the first found
  the arrival farm, the second is the same five minutes with it fixed.**
- runs/core/ (3.2G): 42 boots, 126,400 JPEGs (stride 20), 108 npz, and
  42 per-tick telemetry jsonl — **the only corpus with the AREA id**.
- runs/phase1/ (8.8G): 120 npz, 50,728 JPEGs, checkpoints.
- runs/phase1b/ (65M): atlas2, place-head checkpoints, landmark labels.
- runs/phase1c/ (29G): 36,000 CONTROL-RATE JPEGs (stride 1) in
  capture/, 23.9G of redundant DINO feature caches in distill/, 52,652
  distill labels, detector v1-v4; standing STOP file.
- runs/phase2/ (6.6G): campaign/ = 114 boot logs `b-<id>.npz` (control,
  level, mario, stars, death, paused, DINO feat/featg, det_vis/det_col,
  chunk, stepi, state, claim) + 114 sibling JPEG dirs (39,202 frames,
  stride 20, 320x240); eye-v1.pt; 70-node keyframe store.
- **Totals: 4,584,294 in-world decisions of telemetry; 258,240 of them
  with an actual pixel frame on disk; 2,797,658 with a DINO feature.**
  The npz contain NO pixels — feat/featg are DINOv2-S embeddings.

## Doc discipline
CLAUDE.md carries only: dated state, what exists, data inventory.
Architecture and rules live in the v3 doc; lessons live in
findings.md; history lives in the bundle. Update by REPLACEMENT —
delete superseded lines. Before ending any session that changed
state: rewrite State here, run the green command, commit.
