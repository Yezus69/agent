# SM64 agent — session bootstrap (M0 measured, bridge built + measured)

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

## State (2026-08-11 — BRIDGE BUILT AND MEASURED; NORTH STAR NOT MET)

### The commands
```
.venv/Scripts/python.exe scripts/core/rl/practice.py --run <name> --minutes 30
.venv/Scripts/python.exe scripts/core/rl/distil.py --run <name>          # async reasoner
.venv/Scripts/python.exe scripts/core/rl/compare.py --a runs/v3/<a> --b runs/v3/<b> \
    --potential runs/v3/<corpus>/potential.pt
.venv/Scripts/python.exe scripts/core/rl/claim.py --checkpoint runs/v3/<name>/checkpoints/latest.pt --boots 20
```
Resume: add `--resume runs/v3/<name>/checkpoints/step-<n>.pt`.
Baselines: `claim.py --arm random|babble --boots 20`.
Gemma: `llama-server.exe -m <gemma-4-26B-A4B Q4_0.gguf> --mmproj <mmproj>
--port 8090 --jinja --device CUDA0 -ngl 999 -c 16384 --parallel 4`
(sampling params in findings.md; kill it before any fleet run).
Green: `.venv/Scripts/python.exe scripts/core/tests/run_all.py`
→ "ALL GOLDEN TESTS PASS (29 suites)".

### THE OPEN QUESTION, restated with this session's evidence
Gemma knows this game; the policy gets none of it. This session built
the bridge end to end and measured every stage. Everything up to the
last stage works. The last stage does not, for a located reason.

WORKS (measured, reusable):
- Recognition: names the game 6/6 from the agent's own frames under a
  template that says only "one video game". Cost 0.5-1.8 s/call,
  ~170 ms/frame batched — a cheap labeller, not a scarce oracle.
- Naming + BINDING: grounding is the FILTER. Elicit objectives, bind
  each against the agent's frames; a hallucination binds to nothing,
  so nothing ever has to judge whether the reasoner was right.
- LANDMARK/TARGET split + spread-based selection: keep the candidate
  whose labels actually vary. It rejected the reasoner's most PRECISE
  answer ("the large door in the front of the castle", sd .053) for
  the right reason and kept "Peach's Castle" (sd .256), unaided.
- Distillation: 250k-param CNN, pixels -> the reasoner's score,
  held-out skill .874, Pearson .937, 4.2 ms/vec-step for 8 envs on CPU.

DOES NOT WORK (each killed with data, not opinion):
- A POINT target from binding. A frame's position is where the agent
  STOOD while LOOKING; it nominates a place already reached.
- A POSITIONAL FIELD from per-frame scores. Pose-dominated: R^2 .014,
  permutation p .03-1.00.
- Cell-averaging to marginalise the pose out. Never beats the
  permutation null at any cell size (p .087-.87).
- The distilled potential AS A NAVIGATION SIGNAL. |corr(phi, position)|
  <= .095 over 1741 frames. Prominence goes as 1/distance, so far from
  the landmark the gradient is all camera yaw. The policy correctly
  satisfied it by AIMING instead of walking.
- The differential repair (regress d-phi on d-position along the
  agent's own trajectories): pooled R^2 .0094, p .0025, n=2542 — real
  but negligible, and dominated by ALTITUDE, not approach.

### The with/without comparison (runs/v3/bridge-{corpus,a,b}/)
Shared 20-min corpus; both arms resume the SAME checkpoint, load the
SAME 23-savestate ring, same config, 25 min each. One term differs
(`reward_field_weight` 0 vs 10). Metrics fixed in compare.py first.

|                          |  A: no reasoner |  B: bridge |
|--------------------------|-----------------|------------|
| env steps / train steps  |  109272 / 1608  | 119256 / 1764 |
| episodes                 |       96        |    112     |
| **scene advances**       |      **0**      |   **0**    |
| novelty cells            |      693        |    318     |
| median radius            |      828        |    433     |
| mean potential (own frames) |   0.044      |   0.076    |
| frames with potential >= .35 |  2.9%       |   6.4%     |

The bridge doubled its OWN construct and moved the objective not at
all (binomial p = 1.0), while halving exploration. Ring 1, n=4 each:
both 4/4 into the world, 0 stars, 0 scene changes; arm B moved LESS on
fresh boots too (displacement 1308 vs 1906). NORTH STAR NOT REACHED.

### The law to design against next time
A visual-prominence potential has a usable gradient only within a
neighbourhood of the referent whose scale is comparable to the current
distance to it. Outside that it is an ORIENTATION signal, and an agent
will satisfy it by aiming. Distilled prominence steers toward a
referent already close; it does not navigate to one across the map.
The next mechanism needs a term that pays for LOCOMOTION, or a
referent that grows as the agent moves. Re-distilling from a corpus
that contains close-up frames is the cheapest untested repair, and it
is chicken-and-egg until something else gets the agent close once.

### M0 numbers (runs/v3/m0/, measured on the real emulator)
- Throughput, headless, IN-WORLD: 378 dec/s at 1 instance, 561 total
  at 4, 631 total at 8. Scaling is sublinear past 4 (24 logical CPUs;
  the emulator threads compete). 631 dec/s = 54.5M practice steps/day,
  54x the M0 kill bar. Throughput is NOT the constraint.
- Savestate: SAVEB p50 3.7 ms, LOADB p50 3.4 ms, 6.6 MB payload.
- Reset script: 20/20 power-on → standing in the world, median 492
  decisions (~3.4 s wall for a fleet of 4).
- frame→action→frame p50 2.33 ms (1 instance), 12.4 ms at 8.
- Learner side (`m0.py --learner`, runs/v3/m0/m0-learner-2026-08-11.json):
  the DreamerV3 train step is KERNEL-LAUNCH bound, not compute bound.
  At 96x96: 16x64 → 660 ms / 1550 replayed steps/s; 32x64 → 899 ms /
  2277; 48x64 → 799 ms / 3844 (11.2 GB peak); 32x32 → 482 ms / 2126.
  64x64 pixels is no faster than 96x96 (674 ms at 32x64). Wider batches
  are nearly free, and the run-to-run spread between the 32 and 48 rows
  is measurement noise — do not over-read their ordering.
- So the GPU sets the practice rate, not the emulator: ~64 transitions/s
  at 8 envs, with only ~12% of wall time spent stepping the game.
  batch_size=32 is the default because that is what the 30-minute
  demonstration ran; 48 measured better and is the first thing to try.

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

### Generic fixes this session (both arms got all of them)
The starting wall was mechanical, not just hard: 0 scene changes in
30 min of practice AND 24k claim decisions, because
1. a scene change paid nothing and truncated the episode silently —
   now a decaying count-based bonus on the adapter's DISCRETE scene
   channel (`reward_scene_bonus`, 1/sqrt(entries) so a doorway cannot
   be farmed), terminating as a SUCCESS;
2. the terminal state was unmintable (minting was guarded on `phase`,
   which already reads LOAD on the decision the episode ended) —
   `StepBatch.played` fixes it;
3. a never-visited scene could not jump the mint rate limit — it now
   does, unconditionally, and nothing else does;
4. reach episodes started anywhere in the shared ring — the Director
   now draws them from the entries NEAREST the target
   (`curriculum_k`/`curriculum_fraction`);
5. arriving at a target TERMINATED the episode, which would stop the
   agent a stride short of the transition it was sent to; the bonus is
   now one-shot and non-terminal and `reached_target` carries the
   success bit to the summary.
None of these produced a scene advance on their own either.

### Earlier this session (runs/v3/m0loop/)
First learned policy in this repo's history to control the game. No
competence claimed — that is M1's job. The LOOP is what is proven.
- PRACTICE, 30.03 min unattended: 14800 vec-steps, 114464 env steps,
  1739 train steps, 197 episodes, 16 target-reaches, 43 savestates
  minted, 205 restored, ring 35, 1734 novelty cells, 0 crashes,
  0 process restarts, 0 censored episodes. Director scheduled 4 tasks
  (explore + reach-01/02/03), each target drawn from a ring entry the
  agent itself minted. World-model loss 2480 → ~130.
  → summary-30min.json
- RESUME from mid-run checkpoint step-0000889 (env 60064 / train 889):
  continued to env 76344 / train 1093, 27 episodes, 3 successes,
  ring 35 → 41, 0 restarts. → summary-resume.json
- CLAIM, fresh power-on, pixels only, 3000 decisions each, n=4 per arm:
  both arms reached the world 4/4; 0 stars either way. Median path
  length 80092 (checkpoint) vs 35583 (random); median max displacement
  2491 vs 2073. This is NOT a capability claim — n=4, one seed, a
  policy with 1739 train steps, no pre-registered comparison. It is
  the plumbing producing a comparable number. The scripted BASELINE
  (.800 fresh-boot castle entry, 2026-08-08) is cited in every claim
  report, not re-run.
- Pixel instruments cross-check telemetry and now agree with it. The
  first claim runs logged 9 phantom StarRead events because the reader
  was fed every tick; eye.StarRead's contract is in-world keyframes
  only, clear of recent death/transition. Gated, re-run, 0 events.

### Known tuning items (still open)
- All 8 envs reset in lockstep (episodes start together and time out
  together), so replay data is temporally correlated and the fleet
  stalls on 8 simultaneous LOADBs. Stagger the first episode length.
- batch_size 32 → 48 (measured in M0); free throughput.
- The learner, not the emulator, sets the pace: ~730 ms per train step
  means ~0.6-1.0 train steps/s, so a 25-min arm buys only ~1600 train
  steps. Any single-session A/B on LEARNED behaviour is low-powered;
  say so when reporting one.
- `nominate_every_ticks` fires once immediately however large it is
  (`last_nominate_tick` starts at -1e9). Harmless — it just means one
  rung exists from the start — but it is not the "off" it looks like.
- Every practice session needs a fresh pool root; the boot-lineage
  ledger refuses to re-mint generation 0 for an instance (it would
  forge a boot identity), and a reused instance directory would carry
  the last session's sm64 save file into a "fresh" boot. `practice.py`
  timestamps the root per session — keep that if the layout changes.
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
  - `bridge.py` the reasoner boundary: `Ladder` (per-scene nominated
    targets + scene visit counts), `FrontierNominator` (the control),
    `GemmaNominator` (PLAN -> GROUND -> ADMIT; its point-target output
    is REFUTED, see the header — the grounding stages are the reusable
    part), `AsyncNominator` (the reasoner never blocks the loop).
  - `field.py` the dense half: elicited referent -> per-frame score ->
    a distilled `ProminencePotential` used as potential-based shaping.
    Its header carries the full negative record; read it before
    reviving anything positional.
  - `experience.py` frames beside the abstract state they were in,
    with farthest-point deck sampling.
  - `practice.py` (ring 3), `claim.py` (ring 1), `m0.py` (substrate),
    `distil.py` (offline: elicit -> select -> label -> distil),
    `nominate.py` (offline point nomination, inspection only),
    `compare.py` (the with/without scoreboard, metrics fixed in code),
    `gemma_probe.py` (reasoner throughput + capability probe).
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
- `scripts/core/tests/` — 29 golden suites + run_all.py, including
  static checks that no game name can appear in `rl/bridge.py`
  or `rl/field.py`.
- `.venv` = main env (REQUIRED for all python). `.venv-vlm26` = VLM
  runtime env.

## Data on disk (runs/ — LOCAL ONLY, never committed)
- runs/v3/ — the v3 stack's output: m0/ (substrate + learner
  measurements), <run>/ (config, metrics.jsonl, ledger.jsonl,
  checkpoints/, rings/, claims/, experience/{frames,frames.jsonl},
  ladder.json, potential.pt, distil.json, summary.json).
  bridge-{corpus,a,b}/ is this session's comparison; bridge/ holds its
  logs, gemma-probe.json and comparison.json.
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
