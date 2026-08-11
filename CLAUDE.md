# SM64 agent — session bootstrap (M0 measured, core pipeline built)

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

## State (2026-08-11 — M0 MEASURED, PIPELINE PROVEN, M1 NEXT)

### The two commands
```
.venv/Scripts/python.exe scripts/core/rl/practice.py --run <name> --minutes 30
.venv/Scripts/python.exe scripts/core/rl/claim.py --checkpoint runs/v3/<name>/checkpoints/latest.pt --boots 20
```
Resume: add `--resume runs/v3/<name>/checkpoints/step-<n>.pt`.
Baselines: `claim.py --arm random|babble --boots 20`.
Green: `.venv/Scripts/python.exe scripts/core/tests/run_all.py`
→ "ALL GOLDEN TESTS PASS (27 suites)".

### M0 numbers (runs/v3/m0/, measured on the real emulator)
- Throughput, headless, IN-WORLD: 378 dec/s at 1 instance, 561 total
  at 4, 631 total at 8. Scaling is sublinear past 4 (24 logical CPUs;
  the emulator threads compete). 631 dec/s = 54.5M practice steps/day,
  54x the M0 kill bar. Throughput is NOT the constraint.
- Savestate: SAVEB p50 3.7 ms, LOADB p50 3.4 ms, 6.6 MB payload.
- Reset script: 20/20 power-on → standing in the world, median 492
  decisions (~3.4 s wall for a fleet of 4).
- frame→action→frame p50 2.33 ms (1 instance), 12.4 ms at 8.
- Learner side (`m0.py --learner`): the DreamerV3 train step is
  KERNEL-LAUNCH bound, not compute bound — batch 32x64 costs ~1.1x
  batch 16x64 for 2x the data, and 64x64 pixels is no faster than
  96x96. So the GPU sets the practice rate (~65 transitions/s at 8
  envs, ~12% of wall time in the emulator), and batch_size=32 is the
  default for that reason.

### Algorithm: DreamerV3 (committed)
Architecture §5's default. Throughput clears the bar for either
candidate, so it does not select between them; the §5 PPO fallback
requires high throughput AND Dreamer proving fragile, which M0 cannot
measure. Dreamer's implicit spatial structure is what retires the
atlas/place-codec program (§2 root cause 4). PPO + recurrent policy
remains the named M1 pivot if Dreamer stalls.

### Ring discipline, enforced structurally
`PolicyObservation` (rl/ring2.py) has exactly one field: pixels. There
is no telemetry field on the type a policy is handed. Telemetry travels
a separate named channel opened by declared consumer
(`batch.telemetry.open("reward_adapter")`), and a golden test
statically proves `rl/learner/` never imports telemetry, an adapter, or
a game. Rules 4 and 7 are test failures now, not promises.

### First learned policy in this repo's history
A DreamerV3 policy trained on real emulator experience and acted on
fresh boots. No competence yet — that is M1's job. What is proven is
the loop: env → reward → learner updates → checkpoints → metrics,
unattended, resumable, scored.

### Known first tuning items for M1
- All 8 envs reset in lockstep (episodes start together and time out
  together), so replay data is temporally correlated and the fleet
  stalls on 8 simultaneous LOADBs. Stagger the first episode length.
- Practice reward is currently dominated by the novelty bonus until a
  reach target exists; the shaping term only engages once the Director
  has proposed one (~3000 vec-steps in).
- No live fleet runs without Asav's explicit go. The v3 stack honours
  `runs/v3/STOP` (checked every 200 vec-steps); the legacy phase-1c
  standing STOP file is unrelated to it.

## What exists
- `scripts/core/rl/` — the v3 learner stack. Game-agnostic except
  `rl/games/`:
  - `config.py` the ONE config object; `ring2.py` the ring boundary;
    `actions.py` the factored action space; `adapter.py` the per-game
    contract; `reward.py` generic primitives (potential-based shaping,
    event bonus/penalty, count-based novelty).
  - `vecenv.py` the vectorized env — per-instance ANCHOR → LOAD →
    PLAY phase machine, pixel downscale, episode boundaries; takes a
    `pool_factory` so the machine is testable without the emulator.
  - `learner/` DreamerV3: `nets.py` (RSSM, two-hot heads, conv codec),
    `replay.py` (per-env sequence rings), `dreamer.py` (world model +
    imagination actor-critic, checkpoints).
  - `rings.py` savestate rings minted from the agent's own play;
    `director.py` Director v0 (Beta posteriors, 4p(1-p) frontier
    allocation, shelving with a recorded reason, durable journal).
  - `practice.py` (ring 3), `claim.py` (ring 1), `m0.py` (substrate).
  - `games/sm64.py` the ONLY file that knows what SM64 is: state
    channels, star counter, scene identity, and the reset script
    (MenuPolicy v4 donor + prologue babble + reprologue guard, with a
    telemetry stop condition instead of v2's unfixable pixel one).
- `src/sm64rl/` — env substrate: `sm64rl.env` with EnvironmentPool,
  savestates (now per-slot `capture_slot`/`restore_slot` and
  `for_size`), telemetry-v1 wire, process factory.
- `extern/sm64-port` (pinned submodule) + `scripts/patches/` +
  `scripts/build_sm64_port.ps1` — native game build.
- `scripts/core/` — 41 retained modules: evaluator instruments
  (eye, hudread, screenread, livesdigit, milestone_detect, judge,
  vlm), ledger substrate (options, taskstate, operators, planner,
  registries, buckets, goals, chains, sketches, elicit, scheduler),
  the frozen scripted BASELINE + reset donors (attempt2, entrychain,
  director, servo2, point_live, vmhop, p1config), features/episodes/
  chunk_actions/harness, and retained trainers (atlas2, place,
  place_head, evs, odometer, overnight1, pilot2).
- `scripts/core/tests/` — 27 golden suites + run_all.py.
- `.venv` = main env (REQUIRED for all python). `.venv-vlm26` = VLM
  runtime env.

## Data on disk (runs/ — LOCAL ONLY, never committed)
- runs/v3/ — the v3 stack's output: m0/ (substrate + learner
  measurements), <run>/ (config, metrics.jsonl, ledger.jsonl,
  checkpoints/, rings/, claims/, summary.json).
- runs/core/ (3.3G) + runs/phase1/ (8.3G): feature episodes,
  keyframes, telemetry truth logs (npz schema in episodes.py).
- runs/phase1b/ (65M): atlas2, place-head checkpoints, landmark
  labels.
- runs/phase1c/ (29G): 36k control-rate JPEGs + pose-pair corpus;
  57k distill labels + detector v1-v4 checkpoints; standing STOP file.
- runs/phase2/ (6.6G): eye-v1.pt + gates, 70-node keyframe store,
  112 replayable boot logs incl. the 161k-tick castle-interior corpus.

## Doc discipline
CLAUDE.md carries only: dated state, what exists, data inventory.
Architecture and rules live in the v3 doc; lessons live in
findings.md; history lives in the bundle. Update by REPLACEMENT —
delete superseded lines. Before ending any session that changed
state: rewrite State here, run the green command, commit.
