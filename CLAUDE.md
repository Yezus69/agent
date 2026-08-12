# SM64 agent — session bootstrap (portal mechanism built, long run LIVE)
# ONE RUN ALREADY DIED OF A SCHEDULING BUG — read the in-flight block.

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

## THERE IS A RUN IN FLIGHT — read this before anything else

`runs/v3/portal-2`, launched 2026-08-12 05:00 local, budget 810 min
(13.5 h), PID in `runs/v3/portal-2/practice.pid`. 8 native instances +
one 4090. Fresh weights, fresh ring.

**It replaces `portal-1`, which was stopped at 5.2 h on a diagnosis.**
portal-1 did 17,289 train steps (10x any previous arm) and reached
**1783 units** from the castle door against an all-time record of 5876
— but 93% of its episodes had NO TARGET (the Director shelved the run's
own objective at 40 minutes, under "no success in 60 attempts"), its
`best_approach` instrument went blind with it and reported a flat 5941,
and what the agent actually learned was to fall in the MOAT: all twelve
of its closest states sit 964 units BELOW the door, in the water. Three
fixes are in, each with a golden test; full numbers in findings.md.
Do not re-derive them — read that section before changing the reward.

### Monitor
```
tail -f runs/v3/portal-2/practice.log          # one row per 200 vec-steps
```
The row to watch is `approach={'portal:16-1>6-1': <d>}` — the closest
the agent has EVER come to the castle door, in world units, now
measured on every played decision against every known target whatever
the Director is scheduling. It starts at 8079 (the fresh-file spawn).
The record to beat is **1783** (portal-1, reached in the moat 964 units
BELOW the door — so a number near 1783 at y≈-161 is the moat again, not
progress; check `director.tasks[].best_distance` and the frame
positions before believing it). `adv=` is the north star: scene
advances by a learned policy, all-time record 0.

Also watch that the objective is actually being practised — this is the
failure that cost portal-1 five hours:
```
.venv/Scripts/python.exe -c "import json,collections;e=[json.loads(l) for l in open('runs/v3/portal-2/metrics.jsonl') if l.strip()];e=[r for r in e if r.get('kind')=='episode'];print(collections.Counter(r['task_id'] for r in e).most_common());print('with a target:',sum(1 for r in e if r.get('closest_distance') is not None),'of',len(e))"
```
If `explore` dominates, or `with a target` is a small fraction, the
mechanism under test is switched off and the run is worthless.
```
.venv/Scripts/python.exe -c "import json;[print(json.dumps({k:r.get(k) for k in ('tick','wall_s','train_steps','episodes','successes','scene_advances','best_approach','mean_return','ring','novelty_cells')})) for r in map(json.loads, open('runs/v3/portal-2/metrics.jsonl')) if r.get('kind')=='progress']" | tail -20
grep -E "SCENE ADVANCE|PORTAL observed|HALTED" runs/v3/portal-2/practice.log
```

### Stop it
```
echo stop > runs/v3/STOP
```
Checked every 200 vec-steps (~20 s). It shuts down cleanly, writes the
final checkpoint, ring, portals and `summary.json`. **DELETE
`runs/v3/STOP` afterwards** — every v3 harness honours it.
Hard kill if it will not die: `taskkill /F /PID <runs/v3/portal-2/practice.pid>`
then kill survivors by name (`sm64.us.pix*`) — TaskStop does not kill
process trees (findings.md).

### Resume
```
.venv/Scripts/python.exe scripts/core/rl/practice.py --run portal-2 --minutes <n> \
  --resume runs/v3/portal-2/checkpoints/latest.pt <the --set block in config.json>
```
The exact `--set` block is recoverable from `runs/v3/portal-2/config.json`.
NOTE: `--resume` restores the learner, the ring, the ladder, the portal
memory and the Director's counters — but NOT the replay buffer. Prefer
one long run to several resumed ones.

### The matched control arm — RUN THIS NEXT, sequentially
Every improvement claim is with-vs-without at matched budget. The
control varies ONE thing: where the target comes from. It is the direct
successor of the arm that set the all-time record of zero.
```
.venv/Scripts/python.exe scripts/core/rl/practice.py --run portal-control --minutes 900 \
  --set portal_targets=false --set nominator=frontier \
  --set reward_progress_scale=100.0 --set reward_progress_weight=1.0 \
  --set reward_displacement_weight=0.3 --set reward_novelty_weight=0.01 \
  --set reward_scene_bonus=30.0 --set reward_death_penalty=5.0 \
  --set reward_clip=100.0 --set episode_max_ticks=1200 \
  --set spawn_start_fraction=0.25 --set ring_mint_approach_every_ticks=50 \
  --set batch_size=48 --set checkpoint_every_ticks=4000
```
Both arms get all three mechanical fixes and every new primitive; only
the referent differs, so a difference can only come from the portal.
Then `compare.py --a runs/v3/portal-control --b runs/v3/portal-2`.
PRIMARY metric: scene advances. SECONDARY: best approach to the door.

**It cannot run concurrently.** `src/sm64rl/backend2.py` holds a named
singleton mutex (`sm64rl-single-native-process`) per PYTHON PROCESS —
the fleet rule from findings.md. Two 4090s are free and the CPU is at
24%, so the only thing in the way is that lease. Lifting it is a
substrate change and its own deliberate decision ("revisit
deliberately, never accidentally"); it was NOT taken while an
unattended run depended on that substrate. Until it is, a matched A/B
costs a second night by construction. Say so in any report.

### What to do when it finishes
1. Read `summary.json`: `scene_advances`, `best_approach`,
   `portals_from_this_run`, `director.tasks`.
2. If `scene_advances > 0`: that is the north star, first time in this
   program's history. Report it with the START DISTANCE of the episodes
   that produced it (ring savestates are a curriculum) and then run
   `claim.py --boots 20` — ring 1 is the only ring that earns a claim.
3. If `scene_advances == 0` but `best_approach` fell well below 1783
   AND the closest frames are near y=+803 rather than y=-161: the
   mechanism moves the agent along the right surface but not far
   enough; extend the run (resume) before changing anything.
4. If the closest frames are at y≈-161 again, it is the moat: the
   locomotion term is still out-competing the target somewhere, or the
   potential has a reachability local minimum at the moat wall below
   the door. Check the reward components before touching anything else.
5. If `best_approach` is flat near 8079: the mechanism is refuted at
   this budget. Write the number in findings.md and go to the named
   accelerants below.

## State (2026-08-12 — PORTAL MECHANISM BUILT, ONCE MIS-SCHEDULED, RELAUNCHED)

### The commands
```
.venv/Scripts/python.exe scripts/core/rl/practice.py --run <name> --minutes 30
.venv/Scripts/python.exe scripts/core/rl/seed_portals.py --corpus <dir> --out <json>
.venv/Scripts/python.exe scripts/core/rl/distil.py --run <name>          # async reasoner
.venv/Scripts/python.exe scripts/core/rl/compare.py --a runs/v3/<a> --b runs/v3/<b> \
    --potential runs/v3/<corpus>/potential.pt
.venv/Scripts/python.exe scripts/core/rl/claim.py --checkpoint runs/v3/<name>/checkpoints/latest.pt --boots 20
```
Baselines: `claim.py --arm random|babble --boots 20`.
Gemma: `llama-server.exe -m <gemma-4-26B-A4B Q4_0.gguf> --mmproj <mmproj>
--port 8090 --jinja --device CUDA0 -ngl 999 -c 16384 --parallel 4`
(sampling params in findings.md; kill it before any fleet run).
Green: `.venv/Scripts/python.exe scripts/core/tests/run_all.py`
→ "ALL GOLDEN TESTS PASS (30 suites)".

### THE MECHANISM (this session's answer to the open question)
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

### Named accelerants, in order, if portal-2 under-delivers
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
  checkpoints/, rings/, claims/, experience/, ladder.json,
  portals.json, potential.pt, summary.json).
  bridge-{corpus,a,b}/ is the refuted prominence comparison.
  **portal-2/ is the run in flight; portal-1/ is its stopped, diagnosed predecessor.**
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
