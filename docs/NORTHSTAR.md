# NORTHSTAR — the mission, the laws, and the state (rev 2026-08-21)

This is the single document a new session reads. It condenses two
programs' worth of paid-for learning (2026-08-06 → 2026-08-21) and the
owner's intent, stated across the 2026-08-14/15 marathon. Full history
lives in git; nothing else needs re-reading.

## 1. THE MISSION (the owner's intent, distilled)

Build a GENERAL AGENT that learns to operate and play in extremely
sparse-reward environments — video games, SM64 first — FROM PIXELS,
without reading game state, without expert or teacher gameplay data,
without modifying the game, without game-specific exploration code.
The same code/pipeline must move to other games (eventually FPS-class)
with minimal change; per-game content lives in PROMPTS and thin
adapters only.

"Without reading game state" is a PORTABILITY requirement, not an
etiquette one, and L-79 states it precisely: Minecraft and Fortnite
will not hand you the character's coordinates, so anything that leans
on SM64's will not survive the move. As of 2026-08-22 the stack
honors this in code: every training signal, act-time input and
curriculum decision measures in the PIXEL state space (views, decks,
places, temporal distance), coordinates survive only as record/harness
scaffolding, and a golden suite (test_l79_portability) proves the
signals identical under lying coordinates. The rebuild record and the
remaining debts are in L-79.

**The agent is: an active decision-making entity that learns by
interacting with a dynamic environment to maximize a cumulative reward
signal.** Search that remembers is scaffolding, not the agent. The
agent must show INTELLIGENT, LIFELIKE behavior — visible intent
(stop, look, decide, run, arrive) that delights a human watching — and
must keep getting better with more experience and compute. The
verification standard is a human watching gameplay. The near goal in
SM64: enter the castle, enter the painting, reach the first star; the
far goal: beat games.

Open-weight priors (Gemma-class VLMs, DINO) are ALLOWED and exist to
SPEED UP learning — they carry their own intelligence in their own
embedding space; harness it. Game-specific PROMPTS are fine (cheap to
change); game-specific CODE is not.

## 2. THE OWNER'S WORKING RULES (violating these wasted whole sessions)

- Working solutions over design docs. Never answer with architecture.
- NEVER rerun a recorded null "with fixes". New mechanism + visible
  behavior, or nothing.
- Build the WHOLE LOOP. No isolated modules, no offline prompt labs,
  no distillation detours: pieces that look good alone fall apart on
  integration. System 2 and System 1 run LIVE, together, continuously.
- No long runs on half-baked code. Smoke in minutes, measure, fix,
  repeat; a long run is earned by a smoke whose instruments read
  healthy. When a live run shows a measured disease, stop it and cure
  it — riding a corpse is the waste.
- Simplest thing that works. No features, refactors, or abstractions
  beyond the task. No designing for hypothetical futures.
- Iterate the mechanism aggressively; keep restarts cheap (the archive
  resumes exactly; params override on resume).
- Behavior is the scoreboard. Report the number you got, including
  zeros. Claims name their evidence and its ring (practice footage is
  labelled practice; fresh-boot is fresh-boot).
- Physical limits (VLM latency, one native fleet) are design inputs,
  not excuses — solve with thinking, not compute.

## 3. WHAT EXISTS (all of it kept, all of it runs)

- `scripts/core/mind/` — THE LEARNING AGENT (2026-08-18 rebuild on the
  owner's audit; objective repaired 2026-08-21 on the 1.4-second-
  horizon diagnosis — L-59..L-71). One honest deployment contract: the
  policy sees pixels + a goal IMAGE + a declared vector (prev executed
  action, prev reward, event flags, goal meta, place-memory retrieval)
  built by ONE code path at practice and at eval (`agent_loop.py`).
  Organs: RSSM world model, LayerNorm throughout, with
  ACTION-CONDITIONED outcome heads (reward/continuation read
  (latent_t, action_t) and speak about t+1 — L-62), a vec
  reconstruction head so the latent must carry the agent's
  self-knowledge (L-56), and RND novelty for directed exploration
  (L-66) (`worldmodel.py`); imagination actor-critic, lambda returns,
  percentile normalization, per-head entropy (`policy.py`);
  transition-centric sequence replay + a rare-event reservoir that
  protects EVENTS and draws per stratum (L-63) (`replay.py`);
  position-keyed place graph consulted AT ACT TIME — nodes, edges,
  hazards, frontier direction (`placegraph.py`); Go-Explore director
  (savestate legs incl. 35% spawn per L-54, goal choice from the
  frontier, outcome ledger) (`director.py`); bounded VLM that NAMES
  AND BINDS only (`vlm_role.py`, L-7); complete continual-state
  checkpoints — models, optimizers, RNG, counters, replay, graph,
  banks; resume is loss-identical (`checkpoint.py`); sealed fresh-boot
  eval (`evaluate.py` + `run_eval.py`); a synthetic proof world
  (`mockworld.py`) on which the e2e golden test asserts LEARNING.
  Reuses the paid-for rl/ layer (RewardEngine, GoalBank/Hindsight,
  SavestateRing/minters). Game data: `mind/prompts/sm64.json`.

  ```
  # train (the emulator; --mock for the synthetic world):
  python scripts/core/mind/trainer.py \
    --out runs/mind/<name> --minutes N --envs 6 [--resume] [--set k=v]
  # M1 Max observed run: instance 0 is visible while every instance keeps
  # strict pixels, savestates, telemetry, and fast mode:
  python scripts/core/mind/trainer.py --out runs/mind/<name> \
    --minutes 10 --envs 6 --show-window --film \
    --set vlm_url=http://127.0.0.1:8090
  # CONTINUE ONE LINEAGE into a fresh out-dir (L-69: --resume needs the
  # same --out, L-42 needs a fresh one; --from is the door between):
  python scripts/core/mind/trainer.py \
    --out runs/mind/<next> --from runs/mind/<prev> --minutes N
  # sealed fresh-boot eval of a checkpoint (L-68: REPLICATES, and the
  # headline is scene_entries + stars, not displacement):
  python scripts/core/mind/run_eval.py \
    --out runs/mind/eval-<tag> --checkpoint runs/mind/<name> \
    --repeats 3 [--teacher] [--video]
  ```

- `src/sm64rl/` — the emulator harness: N native SM64 processes, one
  pool per machine (a named singleton mutex per PYTHON PROCESS — two
  fleets never coexist), SAVEB/LOADB savestates (~3.7 ms, 6.6 MB),
  240x320 pixels + 24-byte telemetry per decision, 3 native frames per
  decision (10 Hz; the constant is rebindable, min 30 Hz native).
  `extern/sm64-port` + `scripts/patches` + `binaries/` build it.
- `scripts/core/ge/` — the stack, game-agnostic throughout:
  - `cells.py` pixel-only tolerant cell identity (pooled-gray vectors,
    leader clustering).
  - `archive.py` cells + savestate anchors + lineage + selection
    (elite/bias/recency draws); resumes exactly, params persist.
  - `babble.py` sticky exploration over any factored action space
    (launch bursts, novelty momentum, per-head neutrals).
  - `explore.py` the archive explorer fleet loop (reset plumbing,
    restore-settle-rollout, streak/corridor anchor fallbacks).
  - `biaser.py` async VLM yes/no binding over anchor frames.
  - `bc.py` clone discovery segments into a pixels-only policy.
  - `agent.py` THE LIVE-HARMONY AGENT, now in CONVERSATION-DRIVE form:
    Gemma holds one persistent multi-turn conversation per env (slot-
    pinned KV cache, ~90 prompt tokens/turn hot, 300+ turn episodes),
    briefs ITSELF at run start (`plan_request` -> its own route plan
    from its own weights, logged to `<out>/plan.txt`), and steers the
    controller directly each ~1.5 s: GO direction + JUMP + GRAB +
    TARGET + REACHED, short-form replies when nothing changed. STATUS
    lines feed it deaths/scene-changes/leg restarts; a lessons digest
    survives session resets. The 10 Hz policy net acts between
    directives (the reflex layer), learns arrival-imitation (positive)
    and guarded unlikelihood on pre-death trails (negative,
    entropy-watched). Scene entries BANK: savestate + replayable
    segment into the shared archive (scarce scenes only). Legacy
    box-pursuit mode remains when no `drive` prompt is given.
    A 10 Hz pacer (`--hz`) rate-matches the world to System 2.
  - `referent.py` name-what-to-approach + box-where-it-is, with probe.
  - `gcsl.py` goal-image learner (measured null — see law L-24).
  - `eval_policy.py` fresh-boot evals with film; `lineage_video.py`
    any anchor's ancestry as MP4; `report.py` curves;
    `to_curriculum.py` archive → protected ring + goal bank;
    `boxes.py` the box-call utilities (template, parser, vote client).
  - `prompts/sm64.json` (biaser binds) and `prompts/sm64-agent.json`
    (drive contract + plan request) — the ONLY game-specific data. The
    drive route is NOT written by hand: the model plans for itself.
- `scripts/core/rl/` (thin kept layer): `adapter.py` (GameState + the
  per-game contract), `games/sm64.py` (the one file that knows SM64:
  telemetry mapping, scene ids, reset script incl. MenuPolicy),
  `config.py`, `ring2.py` (pixels-only observation discipline),
  `goals.py`, `rings.py`, `reward.py` (used by to_curriculum).
- `scripts/core/vlm.py` (LlamaVLM client) and `harness.py` (ArmBBabble
  donor for the reset script).

### Commands

Use Python 3.10 or newer. Create and install the environment once:

```
# macOS / Linux
python3.10 -m venv .venv
.venv/bin/python -m pip install -e .
source .venv/bin/activate

# Windows PowerShell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\Activate.ps1
```

Commands below use the activated environment's `python`. Accelerator choice is
automatic: CUDA first (the existing 4090 routing is preserved), then Apple MPS,
then CPU. `SM64RL_DEVICE=cpu` covers the learner and GE tools, and
`--set device=cpu` is the mind trainer/evaluator CLI form. On an M1 Max the
PyTorch-MPS learner and llama.cpp-Metal VLM share the GPU and unified memory;
use the CPU override, fewer VLM slots with the same per-slot context, or a
remote llama-server if the workloads do not fit.

**Native source prerequisite (both Windows and macOS):** the gitlink names
custom sm64-port commit `0eea99a990c3dbb29ea9911dd0f17e8f0a126661`, which the
configured upstream does not serve. The verified delta bundle restores it on
top of public upstream `2b17d08`; `--mock` and the Python accelerator tests are
independent of it.

Recover on the original PC, then copy `sm64-port-rl.bundle` and the legal
`baserom.us.z64`:

```
git -C extern/sm64-port branch mac-port-source 0eea99a990c3dbb29ea9911dd0f17e8f0a126661
git -C extern/sm64-port bundle create ../../sm64-port-rl.bundle mac-port-source

# macOS: from a clean builder/native tree, build and attest all variants.
./scripts/build_sm64_port.sh --mode all \
  --baserom 'extern/Super Mario 64 (USA).z64'
```

The multiline examples use POSIX shell continuation (`\`), suitable for
macOS/Linux or Git Bash on Windows. In PowerShell, join each continued command
onto one line. For the NVIDIA server prefix, set
`$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'` and
`$env:CUDA_VISIBLE_DEVICES='2'` first, then invoke `llama-server.exe`.

```
# VLM server on the NVIDIA PC (verify placement by pid->uuid join, ALWAYS).
# SIZE THE SLOTS TO THE CLIENT: --parallel = envs + 2 (verifier +
# reflect), and -c = 8192 x parallel -- ChatSession's budget (6500,
# hard 7800) must fit UNDER the per-slot context or every session
# grows to the ceiling and 400s (152 wasted calls + silent mid-leg
# amnesia, measured smoke-audit1 on 4096/slot):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  C:/Users/Asav/tools/llamacpp/llama-server.exe \
  -m <gemma-4-26B-A4B Q4_0.gguf> --mmproj <mmproj> --port 8090 \
  --jinja --device CUDA0 -ngl 999 -c 49152 --parallel 6 --cont-batching

# macOS VLM: the same llama-server protocol, built with Metal. The client
# depends on llama.cpp's id_slot + cache_prompt fields; MLX-VLM is incompatible.
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git extern/llama.cpp
git -C extern/llama.cpp checkout --detach b21e4de74567f5eef213765c9476a843c2e43f0d
sdk_path="$(xcrun --sdk macosx --show-sdk-path)"
cmake -S extern/llama.cpp -B extern/llama.cpp/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
  -DCMAKE_CXX_FLAGS="-isystem $sdk_path/usr/include/c++/v1"
cmake --build extern/llama.cpp/build --target llama-server -j10
.venv/bin/hf download ggml-org/gemma-4-26B-A4B-it-GGUF \
  gemma-4-26B-A4B-it-Q4_0.gguf mmproj-gemma-4-26B-A4B-it-Q8_0.gguf \
  --revision bb4531cda34d1ea09d9814959ed4d5833cf2a4c8 \
  --local-dir extern/llama.cpp/models/gemma-4-26B-A4B-it-GGUF
extern/llama.cpp/build/bin/llama-server \
  --model extern/llama.cpp/models/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q4_0.gguf \
  --mmproj extern/llama.cpp/models/gemma-4-26B-A4B-it-GGUF/mmproj-gemma-4-26B-A4B-it-Q8_0.gguf \
  --alias gemma-4-26b-a4b-gguf --host 127.0.0.1 --port 8090 --jinja \
  --device MTL0 --mmproj-device MTL0 --n-gpu-layers all \
  --ctx-size 49152 --parallel 6 --cont-batching --cache-prompt \
  --slots --metrics --no-webui --threads 8 --threads-batch 8

# the archive explorer (search / curriculum machine). On Mac, omit the two
# CUDA assignments and start with `python`:
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  python scripts/core/ge/explore.py --out runs/ge/<name> \
  [--resume] --envs 10 --minutes N --rollout 320 --hold-max 26 \
  --bias-weight 5.0 --recency-pool 400 \
  --bias-prompts scripts/core/ge/prompts/sm64.json

# THE ROUTE RUN (the mission's own config -- L-54: practice what
# the bar measures; 35% of legs start at spawn). On Mac, omit the two
# CUDA assignments and start with `python`:
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  python scripts/core/ge/agent.py --run runs/ge/main \
  --out runs/ge/<name> --envs 4 --minutes N --film \
  --init runs/ge/night4/policy-latest.pt \
  --prompts scripts/core/ge/prompts/sm64-agent.json --hz 10

# the drill (a TOOL for one known wall, not the default -- L-49/50
# were priced in it): add --drill <scene> --leg 900
# drill ledger: scripts/core/ge/drill_report.py --out runs/ge/<name>

# cloning / evals / films:
python scripts/core/ge/bc.py --run runs/ge/main --steps N --out <pt>
python scripts/core/ge/eval_policy.py --run runs/ge/main \
  --checkpoint <pt>|--arm babble --out runs/ge/<tag> --envs 6 --ticks 2000 [--video]
# a 5-channel Net checkpoint (policy-latest.pt) is auto-detected and
# runs SELF-DRIVE: its driver heads command its own command wire every
# ~1.5 s, no VLM, no savestates -- the entitlement test of the bar
python scripts/core/ge/lineage_video.py --run runs/ge/main --deepest

# green: python scripts/core/tests/run_all.py
# stop any run: <out>/STOP. Fresh pool root per session (automatic).
```

## 4. WHAT IS PROVEN (evidence in runs/, local, never committed)

- **The archive explorer ENTERED THE CASTLE** from power-on by its own
  exploration (2026-08-15 08:03) — the first non-scripted scene
  advance in this repo's history. 3.46M decisions, 288k cells, 7,763
  anchors, every lineage replayable as footage
  (`runs/ge/main/videos/lineage-a6719-d1252.mp4`).
- **Cloning improves with archive size**: fresh-boot median max
  displacement — babble 3,226 → BC-t3 (5 h of archive) 8,731 = 2.7x
  control; the clone out-travels its own babble teacher because only
  frontier-extending segments are imitated (`runs/ge/main/eval/`).
- **The harmony loop runs**: Gemma live at ~4.5 calls/s naming, boxing
  and coaching across 4 envs; intent chains (path → tree → castle →
  door); real coach directives ("WALK TOWARD THE CASTLE"); arrivals
  1.5–2.5/min (`runs/ge/agent-smoke*/`, `runs/ge/agent-run*/`).
- **Boxes scored for the first time**: surgical at contact range (the
  door, the carpet), unreliable at distance in clutter
  (`runs/ge/referent-probe/`).

## 5. THE LAWS (each paid for with compute; violating one re-buys it)

### Perception and cells
- L-1 EXACT PIXEL HASHES DIE UNDER A FREE CAMERA: identical states
  collapse perfectly (noise floor 0.000 over 114 deterministic boots)
  but ~80% of consecutive moving frames split even at 12-block
  quantization. Tolerant leader-clustering works; tau calibrated
  between the 0.000 floor and ~1.9 (median 0.66 s of movement); 1.35
  is the working value.
- L-2 POSE DOMINATION: two frames of one place with different cameras
  are far apart in every raw visual metric. A single-frame view-match
  is NOT a place-match; place needs a DECK of views (a cell cluster).
  This killed goal-image arrival (L-24) and per-frame VLM scores alike.

### Search (the archive)
- L-3 The frontier currency is NEW ANCHORS, not new view-cells — view
  novelty mints everywhere and carries no direction.
- L-4 RADIAL APPROACH HIDES IN VIEW SPACE: walking at a landmark only
  zooms the view; corridors sit inside old anchors' clearance. Repairs:
  streak-triggered anchors, revisited-corridor anchors (old cells far
  from every anchor), launch-heading bursts, novelty momentum (while
  new cells flow, do not turn).
- L-5 THE FRONTIER'S FEW DROWN AMONG THE MANY: at thousands of anchors,
  global draws attempt the critical tip every quarter hour. Elite
  draws (top-64 by weight; top-32 by VLM bias, unmilked-first
  tie-break) and a widened recency stratum concentrate attempts.
- L-6 SCARCE SCENES GET THE STARTS: of 7,763 anchors, THREE were
  interior — uniform draws made the paintings structurally unreachable
  (0.04% of legs). Weight leg starts by inverse scene frequency.

### Using the VLM (Gemma-class, temp 1.0 MANDATORY — greedy degenerates)
- L-7 IT NAMES AND BINDS (~0.9); IT NEVER RANKS — at chance on five
  separate measurements across two programs. Never build on ranking.
- L-8 BOXES ARE SURGICAL AT CONTACT RANGE, unreliable at distance
  (same regime split as the old prominence law: a visual signal is
  valid where referent scale ~ distance). Consume boxes close-range.
- L-9 ONE BOX DRAW SUFFICES ON A VISIBLE REFERENT (8/8 repeatable);
  a NONE is TRUTHFUL (the thing left view) — retries double the cost
  of the truth.
- L-10 The coach works: shown a frame strip + objective + history,
  Gemma issues real corrective directives. Multi-image calls cost ~10x
  a box call — budget them (every ~25 s per env, small strips).
- L-11 Server sizing is PER SLOT (-c N --parallel K gives N/K each);
  goal-setter/box calls need little; thinking-judge calls need
  12–16k. Wrong sizing yields EMPTY replies, and the model rehearses
  answers inside its reasoning — a naive parser reads confidence off a
  call that never answered.
- L-12 `CUDA_VISIBLE_DEVICES` does not use nvidia-smi numbering —
  always `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and VERIFY placement by
  joining the server's OS pid to a GPU uuid. (Cost: 8.5 h of a 14.6 GB
  model on the 11.2 GB monitor card.)

### Conversation-drive (2026-08-15/16 marathon; each paid in smokes)
- L-31 HARMONY IS A RATE MATCH: headless the fleet runs ~3x real time
  and the world outruns every VLM judgment (binds died in 3 s, fresh
  4%). Pace the loop (10 Hz) to the speed the thinker can steer.
- L-32 DIRECTION OUTLIVES GEOMETRY: boxes are unreliable at range
  (L-8), but a referent's azimuth stays a correct walking direction
  for many seconds. Steer on the last direction while re-checks back
  off; pay reward only on fresh geometry. Fresh 4% -> 33% overnight.
- L-33 SCREEN-RELATIVE COMMANDS BEAT BOXES AS THE STEERING CHANNEL:
  one GO/JUMP/GRAB reply is cheaper than a box, degrades gracefully
  with distance, and doubles as the button channel. The VLM drives;
  the box call is a visualization.
- L-34 THE TRANSCRIPT IS THE MEMORY: slot-pinned conversations make
  every prior turn free (prompt_n ~90 hot vs 500 cold), and the model
  visibly recalls its own commands. Statless calls relive every second
  with amnesia — ten identical pushes at one door, measured.
- L-35 MEMORY LOCKS IN WRONG BELIEFS TOO: a misidentified door
  survived minutes of contradiction inside one conversation. The
  counter is in-prompt: "if the same approach keeps failing, change
  something", plus lessons digests across resets.
- L-36 LOCATION-FIRST PROMPTING: with route knowledge the model
  recites the route's first step wherever it stands; make it FIRST
  identify where the player is from the frame, THEN pick the target.
- L-37 ARRIVAL IS SHAPE-AWARE: doors at contact are tall and narrow
  (4-8% frame area) and slide under any area gate; full-height narrow
  contact is an arrival. And an arrival is NOT contact: FOLLOW-THROUGH
  (keep walking the last azimuth ~2.5 s) turns near-arrivals into
  entries. A name pays ONCE per leg or REACHED becomes an arrival farm
  (six credits in 25 s on one door, measured).
- L-38 THE AGENT BANKS ITS BREAKTHROUGHS: a scene entry becomes a
  savestate anchor with a replayable segment (scarce scenes only) or
  the breakthrough evaporates at leg end. Banked live: the courtyard,
  from the agent's own walk.
- L-39 THE AGENT BRIEFS ITSELF: the drive route is generated at run
  start from the driver model's own weights. Ground truth a human or
  an outer model learned BY PLAYING must not be baked into prompts —
  that is the outer intelligence playing, not the system learning
  (owner's ruling, 2026-08-15 23:2x, after a probe-derived route was
  briefly shipped and stripped).
- L-40 DEATHS TEACH BOTH SYSTEMS: language lessons to System 2
  (STATUS + lessons digest) and guarded unlikelihood to System 1
  (only actions still above 2x uniform get pushed down, entropy
  watched live). Reflexes are System 1's job — the VLM can never
  dodge at ~1 s/call.
- L-41 ENV-VALIDATION PROBES ARE ENGINEERING, NOT GAMEPLAY DATA: a
  manual probe (scratchpad/probe.py, command-file steering) proved the
  painting warp works headless (scene 9 reached; the warp needs a
  descending jump arc onto the canvas strip — walking and wall-hugging
  never fire it) and that the act-select screen crosses with A. Its
  findings may repair the MACHINE and the record, never the agent's
  prompts.
- L-42 A FROZEN INSTRUMENT IS NOT A FROZEN GAME: pixels/telemetry
  freeze during transitions while the game lives (jpg mtime and a
  jumping y-coordinate told the truth). And a reused out-dir poisons
  film arithmetic — out-dirs are fresh per run, like pool roots.

### The harmony loop (System 2 live)
- L-13 A STALE BOX IS A REWARD LIE: geometry older than the refresh
  horizon pays nothing, masks nothing, draws nothing.
- L-14 FRESHNESS IS THE BLOODSTREAM: re-boxing starving pursuits
  outranks coaching; the coach starved freshness to 4.5% when given
  priority.
- L-15 A MISS BUYS BACKOFF, NEVER PRIORITY: stalest-first re-boxing is
  a starvation machine pouring the whole budget into pursuits whose
  referents are gone.
- L-16 A FIXED SCAN ORDER STARVES THE TAIL ENVS — rotate the origin.
- L-17 DELIBERATION IS BEHAVIOR: a sprinting searcher outruns every
  bind (~450 units per call). Stand and look while System 2 decides;
  sprint when intent is fresh. It also LOOKS alive — which is part of
  the mission.
- L-18 THE PURSUIT POLICY DOES NOT STEER THE CAMERA: 48 of 59 pursuits
  died to view spin until C was pinned like Start. (Start itself:
  the pause menu is the cheapest scene change in the game — always
  masked for policies, kept for reset scripts.)
- L-19 ARRIVAL IS JUDGED WHERE THE BOX IS FRESH — in System 2 at box
  time; the main loop's sparse fresh moments miss it.

### Learning (the seven-run autopsy chain, all fixes in agent.py)
- L-20 SELF-IMITATION WITHOUT AN ENTROPY FLOOR EATS ITS OWN TAIL
  (stick 1.12 → 0.58 nats in an hour; the jump button died first).
- L-21 A2C ON THIS SUBSTRATE NEEDS, IN ORDER: clipped returns AND
  bootstraps (value ran to −22 on returns bounded by 2.6); RAW
  CENTERED advantages (std-normalizing amplifies zero-signal batches
  into pure sharpening — a silent batch must produce a silent
  gradient; centering kills the pessimism bias that self-reinforces
  habits); ON-POLICY PURITY (scaffolding overrides stored as policy
  choices teach the net to BE the overrides — gradient only on own
  choices); a KL ANCHOR to the frozen init (an entropy bonus's
  gradient vanishes exactly at saturation; KL never does), clamped
  per-sample (KL(ref||pi) is infinite the moment pi zeroes ref's
  support). AFTER ALL SIX the learner was stable and had still shown
  no gain over its scaffolding: A2C is RETIRED here.
- L-22 ARRIVAL-IMITATION IS THE PROVEN IMPROVER: imitate only the
  trails that succeeded (BC-t3's 2.7x came from exactly this rule).
  Success is the label; scaffolding steps inside a successful trail
  are worth imitating.
- L-23 HINDSIGHT DENSITY MATTERS: harvest a lesson from EVERY step
  (4 → ~90 tuples/episode was 22x the signal at zero extra compute).
- L-24 THE GCSL NULL: goal-IMAGE reaching at view-match tolerance is
  pose-poisoned (L-2) — 0/40 at every checkpoint. The recorded fix is
  goal DECKS (multiple views of one place; the archive's cells cluster
  views for free). Not yet attempted.
- L-25 A signal is satisfied by the cheapest available means — five
  separate instances across two programs (camera-aiming, falling,
  pause-menu, arrival-farming, tracker-drift). Telescope every
  potential; refuse pre-satisfied goals; audit any new dense term by
  asking what the laziest behavior it pays for is.

### The drill (2026-08-16 evening; the frontier moved for the first
### time since castle entry — each law paid in smokes the same hour)
- L-43 CONCENTRATION BEATS COVERAGE AT A KNOWN WALL: star4 spent 26.4%
  of its time in the star's scene (49.9% castle) because aimed starts
  chase arrival-dense rooms, and door-rich rooms farm arrivals. The
  drill pins every leg to ONE scene's frontier pool: 99.6% time on the
  wall, and the frontier moved within minutes after 3.46M explorer
  decisions had not moved it.
- L-44 A BANKED VALUE IS AN APEX UNTIL THE WORLD SETTLES: sliding and
  flying mint views faster than walking, so position-at-bank ranks
  flight apexes above every standing state (y=1190 mid-air, 90 s into
  the first smoke; the ratchet adopted it). An anchor's worth is where
  the world SETTLES ~2.5 s after restore, and the same anchor can
  settle differently per attempt (a10306: 737 vs 852 — the policy's
  first steps decide whether a narrow crest holds). Revalidate at
  restore; keep a lying anchor that still lands at the standing
  record; blacklist the ones that dump below the frontier.
- L-45 TRANSITS FADE WHITE TOO: doors fade dark, painting warps fade
  WHITE; the dark gate existed and the white one did not, and eight
  pure-white y=1000 anchors sat ranked at the top of the frontier.
  Both fades are arrival evidence and neither is a bankable place.
- L-46 THE GIVE-UP CLOCK MUST BE LEG-LOCAL ON COVERED GROUND: the
  archive-global novelty test brands a genuine climb over explorer-
  blanketed ground as "going nowhere" and kills its target at 20 s
  (star4: 465 give-ups, 70 arrivals). Drill legs accrue give-up time
  only when THIS LEG stops finding views it has not seen (8 s grace):
  0 give-ups across 416 proof-run attempts, targets survive whole
  climbs, circling still dies.
- L-47 A BOX-MISS ON A MOVING CLIMB IS NOT A HALLUCINATION: boxes
  cannot lock onto open terrain (L-8's regime split, terrain edition),
  so the verifier vetoed every landform mid-climb (72 vetoes in 3
  min). The truce: veto-kill only when view_age >= 4 s. The verifier
  kills stagnant ghosts; the give-up clock kills moving circles; a
  working climb survives both.
- L-48 THE TACTICAL LAYER DOES NOT APPLY ITS OWN STRATEGY UNPROMPTED:
  the driver wrote "use long jumps/triple jumps" in its own plan yet
  commanded JUMP: YES 0 times in 103 drives at the wall. Elicit the
  technique in the drive contract (terrain mode) and hold up the
  mirror in the retry digest ("you did not command JUMP even once"):
  0% -> 48% jump rate within one restart, 50% sustained over 3,780
  replies, and the frontier curve turned upward the same minute.

### The mind's rebuild (2026-08-18; paid in e2e iterations on the
### synthetic world, each diagnosed with probes before the cure)
- L-55 RARE MAGNITUDES STARVE UNWEIGHTED HEADS: the reward head fit
  the zero-reward marginal and priced a death at 0.00 separation
  after 1k updates (deaths are 0.3% of rows; recon is a 1e2-scale
  sum). Cure: magnitude-weighted CE (1 + 2|symlog r|; terminals x10
  on the continuation head) plus head scales. A star is 1-in-1e5 —
  this law is the mission's own reward channel.
- L-56 THE POSTERIOR DROPS WHAT RECON DOES NOT PRICE (L-25 in ELBO
  form): with a 5px agent sprite, a linear probe separated death at
  1.00 on the EMBED and 0.04 on the LATENT — the model satisfied its
  loss by predicting the static scene and encoding nothing per-step,
  KL pinned at the free-bits floor. Diagnose representation loss by
  probing embed vs feats; fix the OBSERVABILITY (the real game's
  Mario/death-anim dominate the frame; a synthetic world must too).
- L-57 PER-STEP RESAMPLING IS A RANDOM WALK (L-4, actor edition):
  independent 10 Hz head-sampling reaches ~sqrt(T); the agent could
  not cross 2800 units inside a leg. Commitment bursts (eps 0.03,
  hold 4-16, full-magnitude heading) on the EXECUTED stream cured it
  — scene entries 0-1 -> 8-17, stars 0 -> 7-13 per e2e budget. The
  actor trains in imagination, so bursts never touch the policy
  gradient; the world model learns executed actions either way.
- L-58 A GOAL ASSIGNED WHERE YOU STAND IS AN ARRIVAL FARM (L-25 +
  L-37, director edition; priced by run1, the mind's first authorized
  hour, 2026-08-18): legs RESTORE to ring anchors, ring goals are
  minted AT those anchors, and the un-refused director paid 2,169
  instant arrivals against 4 misses (99.8%) — practice returns rose
  0.88 -> 1.15 while fresh-boot displacement HALVED (5,447 -> 2,088,
  non-overlapping CI90s): the policy learned to hover where it wakes.
  The OUTCOME LEDGER caught it in one hour; the previous line needed
  a six-hour autopsy for its equivalent. Cure: choose_goal refuses
  any goal within max(goal_min_separation, 2x reach radius) of the
  current state, in candidates AND fallback; all-pre-satisfied ->
  no goal (no goal beats a free one). Validated the same day at
  smoke scale: ring reach 99.8% -> 12.5%, assignment churn
  3,507/h -> ~1,236/h equivalent. The first checkpoint of a run is
  now rotation-proof ("first-" tag) so the next curve has its zero
  point.

### THE 1.4-SECOND HORIZON and its cure (2026-08-21; every number
### below was measured on run4's own checkpoint and 2.4 GB of its
### replay before a line was changed, and every cure has a golden test)
- L-59 A REFERENCE MUST NAME ONE THING FOR AS LONG AS IT LIVES: the
  GoalBank handed out POSITIONAL indices and evicted by shifting the
  list, so one eviction re-pointed every reference above the drop —
  in replay's stored goal_ref, in the hindsight mirror, and in the
  mission's bindings alike. run4 saturated its bank 43% of the way
  through an hour; every goal image served after that was a coin
  flip. Cure: monotone REFS, eviction reuses a slot in place and
  RETIRES its ref, a stale ref serves BLACK (the contract's "no goal"
  image) instead of somebody else's place.
- L-60 A CLONE OF A HEAD THE TEACHER NEVER CHOSE TEACHES A CONSTANT:
  a row is tagged "taught" because its STICK was overridden, but the
  trainer cloned all five heads — including Z, which the act path
  FORCES to 0 under any steering, and C, which is mask-pinned. Across
  77,147 teacher-steered rows: A pressed 4.47%, B 0.01%, Z 0.00%; the
  resulting policy pressed B on 0.07% of states at a single argmax on
  100% of them, within 18% of the hard unimix floor, and entropy
  collapsed inside the first 350 train steps — BEFORE annealing began.
  Cure: clone only the heads the teacher drives (stick, A, B), and
  carry the clone as a TERM OF THE ACTOR LOSS, not a second Adam step
  (run separately its gradient norm was 33x the RL gradient's and
  near-orthogonal to it: the clone was the policy and RL was noise).
- L-61 HINDSIGHT RELABELS WHAT THE AGENT WAS TRYING TO DO; IT MAY NOT
  INVENT WHAT HAPPENED TO IT. The relabeler drew a goal from a
  window's own back half and marked the arrival TERMINAL — reached in
  100% of relabelled windows by construction (912 of 912, simulated on
  run4's real position trace, landing on average at step 23.7 of 64).
  The continuation head fitted it faithfully: P(continue) 0.9334 on
  2,048 real alive states against a true episode-end rate of 0.048%,
  138x miscalibrated, upweighted a further 10x by cont_weight. THE
  DISCOUNT IS gamma * cont, so an advertised 33.3 s horizon (gamma
  0.997) was delivered as 1.4 s, and a star three minutes away was
  discounted by 6.0e-57. Nothing in the logs could show it: gamma is a
  config constant, cont is a learned output, and no metric multiplied
  them. Cure: HER pays the arrival BONUS and never the terminal; the
  effective horizon is now a logged column (ac_horizon_decisions) and
  the e2e gates it above 40 decisions.
- L-62 AN OUTCOME HEAD MUST NOT BE ABLE TO READ ITS OWN LABEL: the
  observation vector carries the reward that just arrived, and the
  reward head read the same row's latent and predicted that same
  scalar — vec[36] == symlog(reward[t]) on 100% of 155,508 stored
  rows (max error 1.19e-07), vec[37] == terminated on 155,507. The
  trainer even rewrote vec[36] to the relabelled reward to keep the
  identity alive through HER. Ablation: continuation-at-death went
  0.169 -> 0.640 when the two scalars were zeroed, so ~90% of the
  model's death signal rode on features that DO NOT EXIST in
  imagination (imagine() never calls embed()). Open-loop prior
  rollouts scored corr(predicted reward, actual) +0.37 at h=1 and
  +0.09 at h=15 — the horizon the actor trains on. Cure: the outcome
  heads read (latent_t, action_t) and predict step t+1 — the only
  features that exist at plan time, and the exact pair imagination
  supplies.
- L-63 A STRATIFIED RESERVOIR MUST BE STRATIFIED AT THE DRAW, AND
  PROTECTION MUST NOT REQUIRE TERMINATION: protect() was gated on
  `record.terminated` and only a FIRST-EVER scene entry terminates, so
  35 of run4's 36 castle entries — the most valuable events in this
  program's history — were never protected; the whole long-term memory
  held 37 windows, 36 deaths and 1 scene entry, drawn FLAT so the one
  entry got 2.7% of the protected mass. Cure: protection follows the
  EVENT (counter / scene / death, whether or not it ended the leg) and
  draws are uniform over KINDS, then strata, then windows (measured in
  the golden suite: that one scene window now takes 48% of the draws).
- L-64 LANGUAGE MAY PROPOSE PROGRESS; IT CANNOT CERTIFY IT: all six of
  run4's mission_step_bonus payments (+60 total, more than a star is
  worth) fired on a single token-set match with no scene, position or
  repetition check — every one of them outdoors, 659 seconds before
  the agent first entered the castle, while the driver's own
  reported_step reached 9 ("Collect the Star") with 0 stars. Cure: a
  milestone needs the SAME name confirmed at the SAME place in the
  SAME scene `mission_confirm_arrivals` times, pays once ever, decays
  1/sqrt(k), and economy_report asserts a whole 12-step ladder stays
  under one star.
- L-65 THE EXPLORATION RATCHETS ARE AGENT STATE: RingMinter's seen
  cells and per-target closest approaches and GoalMinter's visit
  counts were in no checkpoint, so even a correct resume would restore
  the map and the bank and then re-mint places it already knew. They
  ride with the checkpoint now.
- L-66 AN ENSEMBLE TRAINED ON ONE TARGET IS ONE HEAD (Plan2Explore,
  refuted here): four MLPs differing only in initialization, trained
  on identical inputs, identical sampled-one-hot targets and identical
  loss, with no bootstrap, bagging or masking — cross-entropy drives
  every head to the same conditional mean. Measured disagreement
  4.4e-05 against a 0.002 step cost (1:455), pairwise head KL 0.018
  nats, and a HARD CEILING of 0.0234 at four heads: even a perfect
  signal was worth one step cost, so no coefficient could have saved
  it. Its variance is also ALEATORIC — a noisy-TV magnet. Cure: RND,
  whose target network is frozen and random, so its error falls only
  where the agent has actually been (golden suite: 28.9x separation
  between visited and unvisited), normalized by its own running
  statistics and spent ONLY inside imagination (L-25/L-49).
- L-67 AN ENTROPY BONUS SUMMED RAW BELONGS TO THE WIDEST HEAD: the
  stick's ~3.2 nats own the term and a collapsed 2-way button head
  contributes nothing — its restoring force measured 1.68e-06 against
  a behavior clone's 5.97e-04. Normalize each head's entropy by
  log(head_size) and every head is worth the same to the bonus (golden
  suite: a head pinned at p=0.005 recovers to 0.50).
- L-68 AN EXAM WITH NO POWER CANNOT SELECT FOR ANYTHING, AND A METRIC
  THAT PUNISHES THE MISSION SELECTS AGAINST IT: every sealed eval was
  n=4 with no replicates; at run4's own teacher-driven entry rate,
  P(observe 0 castle entries | the student matches the teacher) =
  0.44, so a zero was the modal outcome under BOTH hypotheses. And the
  headline metric re-anchored displacement at every scene change while
  the castle interior's whole extent is 2,624 units against a grounds
  ceiling of 14,171 — the one sealed env that ever entered the castle
  scored 7,964 against an outdoor sibling's 12,353. ENTERING THE
  CASTLE LOWERED THE SCORE. In 32 sealed episodes across every
  checkpoint ever trained, every within-lineage delta was flat or
  negative (-3,359 at p=0.029; -877; -1,252; +51). Cure: the headline
  is `scene_entries` and `stars` with bootstrap CIs, displacement is
  demoted to a locomotion instrument beside a cross-comparable
  first-scene number, and `--repeats` pools R sealed protocols at R
  seeds with a fresh fleet each.
- L-69 A LINEAGE MUST OUTLIVE ONE OUT-DIR: `--resume` keyed on the
  same `--out` directory and L-42 requires a FRESH out-dir per run, so
  the two laws collided and the lineage lost — nine lineages, none
  resumed, longest 60 minutes, every metrics.jsonl opening with
  nodes=0 goals=0 ring=0 replay=0. "Learns over time" is a claim about
  LIFETIME and the protocol guaranteed it never happened. Cure:
  `--from <run>` adopts another run's checkpoint and replay into a
  fresh out-dir.
- L-70 TRAIN ON THE DISTRIBUTION YOU DEPLOY ON (L-58, hindsight
  edition): hindsight goals sat a median 715 world units away with
  26-32% already INSIDE the arrival radius at t=0, while acted goals
  sat a median 5,871 away — 8x apart. The goal-image mechanism had
  never been trained on a goal further off than the agent's own next
  few seconds, and it reached 5 of 1,127 acted goals (0.44%) and 0 of
  30 RING goals minted at anchors it had physically stood on. Cure:
  the relabeler draws from the window's back half IN THE WINDOW'S OWN
  SCENE at least `goal_min_separation` from where the window started,
  and a window that never left the arrival radius gets NO goal (no
  goal beats a free one) and trains the no-goal distribution instead.
- L-71 NO CHANNEL MAY TELL THE MODEL WHICH DISTRIBUTION IT IS IN: the
  goal-source one-hots were a perfect domain marker — vec[42]
  (hindsight) read 1 on ~80% of training rows and 0.0000 across all
  153,140 acted rows; vec[44] (novelty) read 0.96 acting and ~0
  training; goal age was pinned to 0 in training and rose in the wild.
  The place-memory block also carried a WORLD-FRAME heading vector
  (vec[57], vec[58]) — a compass in a frame the screen-relative
  controls do not share, inside a vector whose own docstring promised
  no raw position. Cure: the source one-hots are retired (zeros
  reserved, shape unchanged), the relabelled age rises from the
  window's first step exactly as an acted goal's does, and slots 8/9
  of the memory block now carry COMMITMENT (|heading EMA|) and SPEED —
  frame-invariant, and the very quantities L-57 says the actor cannot
  produce by itself.

- L-72 A WEIGHTED HEAD IS A MISCALIBRATED HEAD, AND cont IS THE
  DISCOUNT: L-55 upweights terminal rows 10x so a 1-in-1e3..1e5 event
  is worth fitting at all — correct for LEARNING and exactly wrong for
  USE, because weighted logistic regression minimizes at
  odds_trained = odds_true / w. Curing L-61 exposed this second, quieter
  miscalibration in the same channel: with the forged terminals gone the
  head is honest about WHICH states end, and the remaining 10x still
  divides the continuation odds, shortening every plan by that factor.
  The weighting stays (it is the learning signal) and log(w) comes back
  off the LOGIT wherever a probability is consumed (`cont_prob`, and so
  `imagine`); raw logits remain what a probe measures separation on.
  Golden: a head trained at a true continuation rate of 0.942 reads
  0.617 raw and 0.942 calibrated — 3 decisions of horizon against 16.
  GENERAL FORM: any head whose OUTPUT is consumed as a probability, a
  discount or a value must be calibrated for every reweighting applied
  to its loss, or the cure for underfitting becomes a bias in use.

### RUN5, STOPPED AT MINUTE 16 (2026-08-21) — the cures had cures.
### The first live hour of the repaired objective found three more
### diseases, two of them introduced by the repair itself. Every number
### below is from runs/mind/run5, read while it was running.
- L-73 A DOORWAY PAYS ONCE PER LEG (L-37's rule, scene edition; L-25's
  SIXTH conviction): with re-entries deliberately non-terminal, two
  envs shuttled across the castle threshold every 2-4 seconds and took
  scene_entries from 1 to 13 in ninety seconds. The 1/sqrt(entries)
  decay bounds the SCORE — economy_report certified the config as ok —
  and says nothing about the RATE: at the 13th entry a crossing still
  paid 4.2 against a step cost of 0.002, every two seconds, while the
  agent stood in the doorway going nowhere. An audit that bounds
  yield-per-episode does not bound yield-per-second. Cure: the reward
  engine pays a (from_scene, to_scene) pair once per LEG; the crossing
  is still reported (`scene_repeat`) so the instruments see the shuttle
  even though it earns nothing.
- L-74 A RARE-EVENT RESERVOIR MUST EARN ITS SHARE OF THE BATCH: 30% of
  every batch drawn from a reservoir holding THREE distinct windows is
  not rare-event replay, it is memorising three moments at 10x weight,
  thirty times a batch. Measured: the effective horizon fell 332 -> 34
  decisions the moment `prot` went 0 -> 1, and climbed back to 109 as
  the reservoir filled to 16. Cure: the protected draw ramps with the
  number of DISTINCT windows held (`protected_warmup`), so the
  configured share is earned rather than assumed.
- L-72 EXTENDED — THE RESERVOIR IS THE OTHER REWEIGHTING. The law as
  first written ("calibrate for every reweighting applied to the loss")
  was correct and its implementation corrected exactly one of the two:
  the terminal upweighting. The protected reservoir EXISTS to
  over-sample rare events, so the batch's terminal prior is not the
  world's, and a head fitted on the batch and consumed as a discount
  carries that shift into every plan. Cure: track the terminal rate over
  UNBIASED rows (those the reservoir did not over-sample) and over the
  batch, and correct the continuation logit by
  log(w) + log(odds_env / odds_batch), clamped — a calibration may
  correct a known reweighting, never invent confidence.
  COROLLARY, paid for the same hour: `with torch.no_grad():` followed by
  `if torch.is_grad_enabled():` is FALSE BY CONSTRUCTION. That guard was
  written to keep read-only probes from moving the running statistics,
  and instead froze them permanently — the "normalized" novelty bonus
  was raw error for an entire live run and nothing said so. Read the
  flag before entering the context, and A GUARD WITH NO TEST IS A COIN
  FLIP.

- L-78 DRIVEN IS NOT THE SAME AS INFORMATIVE, AND THE DIFFERENCE IS
  MEASURABLE. L-60 masked the behaviour clone to the heads the teacher
  DRIVES -- by assumption. run8 measured what the assumption costs: B
  is nominally driven and the teacher presses it on ~0.01% of steered
  rows, so cloning it does not teach a policy, it teaches "never press
  this" at a weight (bc 0.3) that buries the L-77 anchor (3e-4). Over
  an hour B sat at 0.060 nats against a floor of 0.0315 WITH the
  anchor, while Z -- identical in every way except that it is not
  cloned -- recovered to 0.294. B is the GRAB the first star's boss
  requires. Cure: a head is cloned only while the teacher's own choices
  on it carry at least BC_MIN_TEACHER_ENTROPY nats IN THIS BATCH, so
  degenerate heads drop out and rejoin the moment the teacher starts
  using them. Nothing is hard-coded about which button matters, which
  is L-60 done by measurement instead of by assumption.

### THE PORTABILITY CONSTRAINT (the owner's ruling, 2026-08-22).
### Read this before designing any new channel.
- L-79 THE ARCHITECTURE MAY ONLY DEPEND ON WHAT THE NEXT GAME WILL ALSO
  GIVE IT. The goal is ONE agent that works across many 3-D games --
  Minecraft, Fortnite, whatever is next. None of them hand you the
  character's coordinates. So a mechanism that reads position out of
  game memory is not a shortcut that happens to be unsporting; it is a
  DEPENDENCY THAT WILL NOT EXIST IN THE NEXT GAME, and an architecture
  resting on it is a one-game architecture wearing a general one's
  clothes. The owner's words: "the same architecture will need to work
  on other games, and if we cannot access the character's coordinates
  in a new game then our architecture will not work -- and that is not
  the goal."

  THE TEST, applied to every new mechanism before it is built: drop
  this stack into a 3-D game that gives you the screen and a controller
  and NOTHING ELSE. Does the mechanism still function? If it needs a
  number the game does not display, it is scaffolding with a deadline,
  not architecture.

  THE MEASUREMENT IS PART OF THE ARCHITECTURE. An eval metric built on
  coordinates cannot score a new game either, so a coordinate-based
  scoreboard does not merely flatter the agent -- it removes the
  ability to find out whether any of this transferred at all.

  THE REBUILD (2026-08-22, this session; every channel below has a
  golden test, and test_l79_portability asserts end to end that the
  learner's and the policy's numbers are IDENTICAL under lying
  coordinates while changing the screen changes them). The currency
  that replaced world position everywhere is the ge/ line's proven one:
  the 192-dim pooled-gray VIEW vector (rl/view.py, fixed function of
  the obs frame forever, so stored state can never go stale), tolerant
  leader clustering over it for PLACE identity (rl.view.PlaceIndex,
  scene-partitioned, L-1/L-52), and DECKS of views for arrival
  (L-24's recorded fix, built):

    THE SUCCESS BIT   GoalPotential.reached = same scene AND the
                      current view within goal_reached_tau of the
                      goal's DECK; decks grow on confirmed arrival
                      (director) and, for hindsight goals, from
                      temporal adjacency around the pick. Fixed
                      function, never the learned metric.
    THE REWARD        shaping = a learned TEMPORAL-DISTANCE metric
                      over views (rl/reach.py — the metric
                      GoalPotential always accepted): expected
                      decisions between views, trained online from the
                      same sampled windows the world model eats, NaN
                      across scenes, FLAT until `ready` (no Euclidean
                      fallback exists any more; the cold start runs on
                      events + step cost + imagination RND), saturating
                      at its window horizon. The count-novelty term now
                      counts visual place keys the act path assigns.
    PLACE MEMORY      placegraph SCHEMA 3: (scene..., place_id) keys;
                      edges/hazards/portals unchanged in meaning;
                      geometric features replaced by topological ones
                      (frontier-ness = graph degree; hop proximities to
                      hazard/portal/frontier); commitment/speed now
                      view-flow (L-57/L-71 in pixel currency);
                      view-jump teleport gate (L-42).
    HINDSIGHT         the relabeler mirrors VIEWS (rebuilt from stored
                      pixels on resume — the replay's position column
                      is record-only now); the L-70 draw refuses picks
                      still matching the window's start deck.
    THE CURRICULUM    minters key on place ids; goal separation is
                      view-deck distance; ring/goal entries carry
                      views+decks; the coordinate APPROACH and
                      DISPLACEMENT ratchets are RETIRED, not ported
                      (their view translation would rank by pose, L-2;
                      rebuild them on the reach metric only after its
                      live behavior is measured). Director: annotations
                      keyed by bank REF (the old key was a rounded
                      coordinate), L-58 refusal and frontier pairing
                      and L-43 concentration all in view space; L-64
                      mission corroboration is a view match (errs SAFE:
                      under-counts across poses; over-paying was the
                      disease).
    THE EXAM          the locomotion instrument is PLACES (distinct
                      tolerant view clusters per sealed episode);
                      displacement/path-length demoted to a
                      telemetry_record block — rows only, no
                      aggregates, no comparisons.

  TAUS ARE GRANULARITIES, calibrated per frame pipeline (rl/config.py
  records the mock-64px measurement: floor 0.000, sprint step 0.37,
  ~200 units 0.99, ~400 units 1.64, saturation ~2.35; defaults chosen
  to reproduce the old radii: place_tau 1.0 ~ the 200-unit cell,
  goal_reached_tau 0.9 ~ the 150-unit radius, goal_separation_tau 1.8
  ~ the 400-unit rule). SM64-native frames move more per pixel (free
  camera; the ge/ line's working tau there was 1.35 on the same
  vector): THE FIRST REAL-GAME SMOKE MUST RE-READ THE TAUS on native
  frames before any number from it is believed.

  WHAT THE RULE DOES NOT FORBID, unchanged: engineering probes and the
  record may read anything (L-41); telemetry stays in the harness as
  scaffolding. THE REMAINING DEBTS, named: scene ids and the
  death/star/scene event flags are still telemetry-derived (each is a
  screen-visible fact — fades, HUD counter, death animation — and a
  pixel event-detector is buildable when a game without telemetry
  demands it); the reset scripts read telemetry (harness plumbing by
  charter); the VLM-scored task reward (Motif/SIMA-2 shape) remains
  unbuilt. Known risks carried into the first smoke: a false deck
  arrival ADDS the aliased view to the deck (self-reinforcing at that
  alias; bounded by once-per-goal payment and rotation, but watch the
  reached-rate ledger), and the reach metric retrains live under a
  standing agent (the goal-term carry/clip machinery bounds it, as it
  always did for a live metric).

### Harness and operations
- L-26 One native fleet per machine (singleton mutex per python
  process). Fresh pool root per session. Restarted instances need the
  full reset; their old savestates are another lineage's.
- L-27 Throughput: ~380 dec/s single, ~630 at 8 headless; the python
  loop, not the emulator, is the cap in rich loops (~100–250/s).
  Savestates: ~3.7 ms, 6.6 MB (zlib ~2.5x). Reset script: power-on →
  in-world, median 492 decisions, 20/20.
- L-28 Replay is BIT-EXACT from power-on given the logged controls and
  seed lineage (504,002 decisions, zero divergences) — savestate
  restore + segment replay reproduces trajectories; lineage videos and
  curriculum minting rest on this.
- L-29 Kills don't kill bash trees on this box (WMI-terminate and
  check survivors); never edit a running script; long jobs write to
  files, not pipes; `python - <<PY` heredocs silently miss CRLF
  files — assert replacements; every driver honors a STOP file.
- L-30 Instruments must not go blind with the mechanism they watch
  (separate process or column), must cover every terminal state, and
  a progress number that freezes when its mechanism is descheduled is
  worse than no number. Log entropy (and the like) LIVE — the second
  collapse was visible in a 30-s column that the first needed an
  autopsy to find.

### Night4 and its autopsy (2026-08-18; the system was stable for
### hours and aimed at nothing -- each law priced in a full run)
- L-49 AN ECONOMY PAYS FOR WHAT IT PRICES: at 8/cell + 120/bank,
  novelty farming out-scored the run's best summit push 1237:858,
  and 184 advantage-guided ratchets rationally walked six hours of
  practice DOWNHILL, away from the objective. Semantic outcomes must
  dominate every farmable currency (now: cells 2/ea cap 60, banks
  30, scene entry 800, boss 800, counter 2000; downhill ratchets
  forbidden). Audit any scoring change by computing the maximum
  farmable score and keeping it below ONE semantic outcome.
- L-50 FOOTHOLDS MUST BE MINTABLE ON COVERED GROUND: archive-novelty
  bank gates freeze wherever exploration already blanketed the views
  -- no checkpoint minted above 1489 all night while the best
  attempts (1958, the boss' doorstep) ended by TIME LIMIT with zero
  summit deaths. The pixel-legal checkpoint currency is SUSTAINED
  LEG-LOCAL novelty: 12 s of leg-new places at tolerant match banks
  anywhere the agent genuinely traverses space.
- L-51 THE CLOCK MUST NOT KILL A WORKING CLIMB, leg edition (L-46
  one level up): a leg still minting leg-new places keeps its clock,
  to a hard 2x cap.
- L-52 EXACT KEYS ARE BLIND -- THIRD CONVICTION (after L-1 and the
  give-up audit): the leg map used exact cell keys, so six hours of
  filmed circling produced 4 revisit warnings and 0 give-ups -- the
  agent wandered because nothing could SEE it wandering. Every
  place-recall goes through the tolerant LegMap; there is NO valid
  use of an exact pixel key under a free camera.
- L-53 SYSTEM 2 RUNS PARALLEL ACROSS ENVS (L-31's other half): one
  round-robin thread delivered one command per env per ~7 s at 4
  envs while directives persist 5 s -- the fleet outran its brain
  and the VLM server idled at quarter capacity. One in-flight send
  per env restores the rate match.
- L-54 THE PRACTICE DISTRIBUTION IS THE PRODUCT: six stable hours of
  drill data moved the fresh-boot entitlement number not at all
  (7,988 -> 7,534) because the practiced distribution (the course
  wall) was not the measured one (the route from power-on). Practice
  what the bar measures; the bar is the mission.

## 6. STATE (2026-08-22: APPLE-SILICON PORTABILITY)

### Platform state (2026-08-22)

The architecture remains one PyTorch implementation: CUDA on NVIDIA, MPS on
Apple Silicon, CPU only as a fallback. The VLM remains the existing llama.cpp
HTTP service—CUDA on NVIDIA and Metal on Apple Silicon—because its pinned
`id_slot` + `cache_prompt` contract is load-bearing. On this M1 Max, the
unchanged FP32 learner on PyTorch 2.13 measured
4.39 updates/s versus 1.13 on CPU and 1.67 on the old PyTorch 2.4 MPS runtime.
During the full-budget synthetic proof, 20 half-second hardware samples averaged
72.3% GPU utilization (60-77%). These are compute measurements, NOT real-game
behavioral evidence. No silent MPS-to-CPU fallback is enabled. Checkpoints
persist MPS RNG state, and evaluation falls back to local auto-selection only
when its saved accelerator is unavailable.

Production-shape profiling measured 0.467 updates/s at the PC batch 32x64.
Smaller batches traded optimizer cadence against sampled replay volume; under
simultaneous llama.cpp-Metal load the result also depends on the native fleet's
actual uncapped vec-step rate.
No batch, cadence, or teacher-count override is therefore automatic: changing
them would change the training distribution, and changing `train_every_ticks`
also breaks scheduler parity on cross-machine resume. The first visible native
run therefore kept the PC defaults; its measured result is recorded below
before any runtime tuning is accepted.

New checkpoints bind raw boot/ring savestates to the exact native artifact and
platform. A foreign build keeps model/Adam/replay/graph/goals but discards only
the incompatible raw savestates and rebuilds that scaffold from a fresh boot.
Legacy untyped native states remain accepted only by the original Windows line.
Cross-backend continuation is checkpoint-compatible, not claimed bit/loss-
identical: CUDA and Metal kernels and device RNG streams are different.

MLX-VLM was rejected after real testing: it silently ignored llama.cpp's slot
pinning fields and re-encoded growing multimodal histories, so keeping it would
change runtime semantics and exceed the teacher's directive lifetime. The
production `vlm.py` transport is unchanged. A golden transport probe now asserts
that every conversation request carries a fixed `id_slot`, `cache_prompt=true`,
and a monotonically extended message prefix with no MLX-only model field. The
pinned llama.cpp Metal build then proved the real behavior on a native SM64
frame: turn 1 named the `Super Mario 64` title (`cache_n=0`, `prompt_n=108`,
1.969 s); a pure-prefix turn 2 on `id_slot=0` returned in 0.257 s with
`cache_n=103`, `prompt_n=41`. Server logs selected slot 0 both times. This is
VLM transport/cache evidence, not evidence of gameplay progress.

The native handoff bundle restored exact source revision
`0eea99a990c3dbb29ea9911dd0f17e8f0a126661`. The tracked macOS patch adds only
platform plumbing: Darwin build/link rules, SDL desktop OpenGL capture, a
fixed-address mmap arena, Mach-O snapshot ranges, process-owned renderer state
outside snapshots, and a tiny attested launcher that starts arm64 PIE binaries
with a stable image base. Windows behavior and the learner architecture are
unchanged. Pix, strict, and dummy variants all compile on arm64. A real hidden
SM64 proof returned 320x240 RGB and TELEMv1 with `star_count=0`; a 4,327,624-byte
SAVEB exported by process A restored in process B, whose next frame, tick, and
24 telemetry bytes exactly matched process A. That is integration/savestate
evidence, not evidence that the policy collected a star.

The requested visible full-system run then completed normally for 607.7
measured seconds with six OpenGL game processes, the production 32x64 learner
on MPS, four teacher envs, and six 8,192-token llama.cpp-Metal slots. It ended
with 115 learner updates, 7,134 real decisions/replay rows, 425/425 successful
Gemma commands, 10 grounded arrivals, 100 goals, 464 graph nodes, and a final
checkpoint. Exact game outcomes were `stars=0`, `scene_entries=0`, `deaths=0`,
`resets=0`. The film shows real play from Peach's letter through castle grounds
and into the moat; it does not show a star. Under the maximally shared visible
GPU load, macOS printed four transient MPS command-buffer warnings marked
`ImpactingInteractivity`; every time learning resumed, no `learner_error` was
recorded, and the run exited zero. This is a real integration/performance result
and also an honest warning that simultaneous full-size MPS + Metal leaves
little headroom on this 64 GiB M1 Max.

### What happened this session
The owner commissioned an independent diagnosis of the mind
("The 1.4-Second Horizon": 26-agent code/data/literature audit,
adversarially verified, plus direct probes on run4's final checkpoint
against 2.4 GB of its own replay). Its verdict: the agent was not
under-trained — it was optimizing a FABRICATED objective over a
planning horizon of a second and a half, scored by an exam that docked
points for entering the castle. Zero stars was not a tuning outcome; it
was the fixed point of the specification.

Every CRITICAL and MAJOR defect it named is now cured in code, with a
golden test that FAILS on the old behavior. The laws are L-59 .. L-74
in §5; the short version, defect -> cure:

THEN THE CURES HAD CURES. run5 (the first live hour of the repaired
objective, 2026-08-21) was STOPPED AT MINUTE 16 by its own instruments:
the effective horizon fell 332 -> 34 decisions the moment the protected
reservoir took its first window, and two envs were shuttling across the
castle threshold every 2-4 seconds. Two of the three diseases were
introduced by the repair itself (L-73, L-74, and L-72's second source);
all three are cured and tested. THE INSTRUMENT THAT CAUGHT THEM IS THE
ONE THIS SESSION ADDED — `hz` in its own column. Without it the run
would have completed, reported more scene entries than run4, and been
believed.

  00 THE DISCOUNT (found while curing 01). The continuation head is
     upweighted 10x on terminal rows (L-55) and its RAW sigmoid was
     used as the discount — a second miscalibration of the same
     channel, worth ~10x on the death probability. -> log(w) comes
     back off the logit wherever the probability is consumed. L-72.
  01 HORIZON (critical). HER forged a `done` at every relabelled
     arrival (100% of relabelled windows, by construction); cont fitted
     it (0.9334 vs a true 0.048%) and gamma*cont delivered 1.4 s of a
     33.3 s horizon. -> Arrival pays a BONUS, never a terminal; the
     effective horizon is a logged column and an e2e gate (>40
     decisions). L-61.
  02 BOTTLENECK (critical). The 65-dim self-knowledge vector did not
     survive the latent the policy acts on (death 0.81 -> 0.16, place
     memory 0.88 -> 0.02, goal 0.73 -> 0.08, previous action
     0.64 -> 0.04) because nothing priced it and recon owned 97.7% of
     the trunk gradient. -> The vec is a RECONSTRUCTION TARGET
     (wm_vec_scale), and LayerNorm is on every trunk, conv stack and
     the recurrent output. L-56 enforced.
  03 MODEL (critical). vec[36] was symlog(reward[t]) on 100% of stored
     rows — the reward head read its own label — and the two scalars
     carrying ~90% of the death signal do not exist in imagination.
     -> The outcome heads read (latent_t, action_t) and predict step
     t+1: the only features that exist at plan time. L-62.
  04 GOALS (critical). Hindsight goals sat a median 715 units away
     (26-32% pre-satisfied at t=0) against acted goals at 5,871 — the
     goal channel was trained on one distribution and deployed on
     another 8x apart, and reached 0 of 30 ring goals. -> Hindsight
     draws at act-time distance in the window's own scene, refuses
     pre-satisfied windows, and the source one-hots (a perfect
     train/act marker) are retired. L-70, L-71.
  05 SUBSTRATE (major, PARTLY closed — read the gap below). The
     language-minted milestone is now gated on corroboration and
     decayed under one star (L-64); directed exploration toward the
     unseen exists for the first time (L-66). The task reward is still
     98% a Euclidean function of telemetry coordinates.
  06 EXPLORATION (major). Plan2Explore disagreement measured 4.4e-05
     against a 0.002 step cost with a 4-head hard ceiling of 0.0234 —
     aleatoric by construction and unsalvageable at any beta. -> RND
     on (latent, action): frozen random target, epistemic by
     construction, normalized, imagination-only. 28.9x separation
     between visited and unvisited in the golden suite. L-66.
  07 TEACHER (major). BC cloned all five heads off rows the teacher
     steered only the stick on, collapsing Z (0.00% pressed) and B, and
     ran as a second Adam step at 33x the RL gradient. -> The clone is
     masked to (stick, A, B) and is a TERM OF THE ACTOR LOSS; the
     entropy bonus is per-head normalized so a 2-way head feels it.
     L-60, L-67.
  08 INSTRUMENT (major). n=4, no replicates, and a headline metric that
     PUNISHED castle entry (7,964 vs an outdoor sibling's 12,353).
     -> Headline is scene_entries + stars with bootstrap CIs;
     displacement demoted to a locomotion instrument beside a
     cross-comparable first-scene number; `--repeats` pools R sealed
     protocols at R seeds with a fresh fleet each. L-68.
  09 BUDGET (real, last). Nine lineages, none resumed, longest 60
     minutes. -> `--from <run>` adopts a checkpoint + replay into a
     fresh out-dir, and the two exploration ratchets now ride with the
     checkpoint. The act-path batching (~2x) is NOT done — see below.

Also fixed on the way, each with a test: goal-bank refs no longer
alias after eviction (L-59, live since run4 saturated at 43%), the
rare-event reservoir protects EVENTS rather than terminals and draws
per stratum (L-63: run4's one scene-entry window went from 2.7% of the
protected mass to 48%), and the minters' visit sets checkpoint (L-65).

### RUN7 — THE FIRST WITHIN-LINEAGE IMPROVEMENT THIS PROGRAM HAS
### MEASURED (2026-08-21, 60 min, 6 envs, Gemma on 4 of them)
Sealed exam, STUDENT ALONE, fresh boot, no teacher, no savestates, two
repeats of the protocol pooled (8 envs per checkpoint), first checkpoint
(2,000 vec-steps = 4 minutes of training) against final (24,848):

                 2nd scene   CI90            displacement  CI90               nodes  CI90        stars
  FIRST  (4min)  0/8         [0.00, 0.253]   7,616         [6,054,  9,677]    228    [181, 262]  0
  FINAL  (60min) 2/8         [0.087, 0.540]  12,787        [11,001, 14,186]   347    [321, 389]  0
  one-sided Fisher exact on the second-scene rate: p = 0.233

SIGNIFICANT: displacement and node coverage, both with DISJOINT 90%
CIs. Every previous within-lineage delta in this program was flat or
negative (-3,359 at p=0.029, -877, -1,252 at p=0.200, +51 at p=0.886).
NOT SIGNIFICANT: the mission headline. Two envs reached a second scene
alone at fresh boot — run4's student managed that 0 times in 24 sealed
env-runs — but 8 envs cannot make 0/8 -> 2/8 a result. Suggestive and
underpowered, exactly as L-68 said it would be.
STILL ZERO: stars, everywhere, every checkpoint.

In practice run7 reached a THIRD scene (26-1, the courtyard) at minute
50; run4's whole hour moved between two. 42 scene entries, 14 deaths,
4,237 teacher commands / 161 arrivals / 1 parse fail (2.7x run4's
arrival rate). Two corroborated milestones, both correctly placed —
'castle entrance' x3 outdoors and 'large circular stone door' x3
INSIDE the castle (run5's interior milestones were all named from
outside). Films: runs/mind/run7/practice-e00.mp4 (the hour) and
runs/mind/exam-run7-{first,final}/rep00/*.mp4 (the sealed exams).

### THE TWO OPEN DISEASES, both measured, neither cured
1. THE CONTINUATION HEAD'S COVARIATE SHIFT. `hz` degraded 332 -> 90
   across run7 as the reservoir filled 4 -> 38 windows. L-72's
   calibration tracked the PRIOR shift exactly and arithmetically
   (term_env flat at 0.00012 all run, term_batch climbing 42x to
   0.00297, bias rising 2.30 -> 5.64 = log(10) + log(24.8)) and the
   horizon still fell. The reason: the reservoir does not only shift
   the class prior, it shifts the STATE distribution — it
   over-represents the states AROUND events (thresholds, ledges, death
   spots) — and no global logit bias can undo a state-conditional
   error. That is covariate shift, not prior shift. THE PROPOSED CURE,
   deliberately not implemented this session: train the continuation
   head on UNBIASED rows only, and let the reservoir serve the reward
   head (which needs it for L-55's rare magnitudes) and the decoder.
   At batch 32x64 with ~70% live rows that is ~0.17 terminals per
   train step, thin but honest, and the existing 10x upweight plus
   L-72's calibration were built for exactly that rarity.
2. B AND Z SLIDE TOWARD THE UNIMIX FLOOR. Final entropies: stick 0.784,
   A 0.186, B 0.065, Z 0.138, against a hard floor of 0.0315. B is the
   GRAB button King Bob-omb requires and Z is the crouch/long-jump. The
   clone is no longer the cause (L-60 masked it, and Z sat at 0.691 =
   maximum entropy at minute 7 before RL pulled it down): plain RL
   learns those buttons do not pay on the castle grounds, which is
   locally correct and globally fatal. The per-head entropy bonus
   (L-67) fights it and loses. The audit's prescription is a KL anchor
   to a frozen prior (VPT's RL fine-tune keeps one); it is not
   implemented.

### RUN8 — L-76 REFUTED BY ITS OWN RUN, L-77 HALF-CONFIRMED
### (2026-08-21, 60 min, 6 envs). The run that was supposed to validate
### the last two cures falsified one of them and split the other.

CONFOUND, DECLARED FIRST: Gemma's self-brief this run was a WORSE plan
than run7's ("run toward the courtyard, dive into the fountain to enter
the Bob-omb Battlefield painting" -- the painting is inside the castle,
not in the fountain). The agent drowned instead of entering: 32 deaths
against run7's 15, and 1 scene entry against 42. Route quality varies
run to run because the plan comes from the driver's own weights (L-39),
so NO behavioural number here is comparable to run7's. The learner
numbers below are, because they are controlled for each run's own true
terminal rate.

L-76 IS REFUTED. Masking the continuation loss to unbiased rows made
calibration WORSE at every reservoir size above 8. Measured as the
fraction of a perfectly-calibrated horizon achieved, where
hz_ideal = 1/(1 - gamma*(1 - term_env)):

  prot band     1-8     9-16    17-24   25-33
  run7 (L-72)  ~100%     99%     94%     85%
  run8 (L-76)   ~99%     83%     73%     49%

Removing the reservoir's terminals removed the only REPEATED examples
of what an episode-ending state looks like, and the head lost
state-conditional structure faster than it gained calibration: a
measurable bias traded for an unmeasurable variance. The masking is
REVERTED; L-72's prior-shift calibration is restored as the better of
two imperfect options. THE OPEN CURE IS IMPORTANCE WEIGHTING -- keep
the reservoir rows in the loss and weight each by its true-to-sampled
frequency ratio, correcting the shift AND retaining the examples. It is
deliberately NOT implemented: this channel has now failed live twice
and the third attempt should be measured before it is believed.

L-77 IS HALF-CONFIRMED, and the half that failed produced L-78:

                     B: min -> final    Z: min -> final   last-quarter
  run7 (no anchor)   0.054 -> 0.065     0.124 -> 0.138    B .066 Z .155
  run8 (anchor)      0.052 -> 0.056     0.195 -> 0.318    B .060 Z .294

Z, which is NOT cloned, roughly doubled and was still rising at the
buzzer. B, which IS cloned, did not move at all -- because the teacher
presses B on ~0.01% of steered rows and a clone at weight 0.3 buries an
anchor at 3e-4. The anchor works wherever the clone is not fighting it.

### THE L-79 REBUILD SESSION (2026-08-22, this Mac, after the
### Apple-Silicon port): the coordinate objective is gone from the code
The owner's directive for the session: fix the architecture's
dependence on game state (the portability constraint) — game-specific
prompts are cheap, a coordinate-fed architecture is a one-game
architecture. What was done is the L-79 block in §5 (the rebuild
record); how it is enforced is `test_l79_portability` (every learner
and policy signal identical under lying coordinates; the screen the
live channel); what it measures to is the e2e re-run below. The
coordinate approach/displacement ratchets were retired rather than
ported (their view translation would rank by pose, L-2) — rebuild them
on the reach metric only after its live behavior is measured. The
director's annotations are REF-keyed now (the old identity was a
rounded coordinate and not even unique). One law refinement paid for
in review: a cross-scene view jump is a TRANSIT (the fade is the
portal's own evidence, L-45), only a same-scene jump is a teleport
(L-42) — the first draft suppressed cross-scene edges and would have
left every real-game portal unmarked (the mock's un-faded cuts hid
it; the golden now pins it).

THE PROOF RE-RUN (test_mind_learning_e2e, 11,000 vec steps / 1,523
train steps / 43,512 decisions on MPS, the SAME budget and gates as
the 2026-08-21 numbers in brackets):
     deaths per 1k decisions   2.66 -> 1.16   [1.98 -> 0.15]
     stars from its own play   21             [25]
     scene advances            19             [23]
     effective horizon         281 decisions (cont 0.99944)  [80.3]
     continuation gap          0.55           [0.71]
     protected reservoir       71 windows, 3 event kinds     [79]
     place graph               468 visual places, 2,869 edges
     checkpoint resume         LOSS-IDENTICAL on 33 metrics  [25]
The loop still learns with the coordinates gone: the star chain closes
from pixels alone, and the horizon is the healthiest this program has
recorded. Honest deltas, not hidden: the late-half death rate (1.16)
sits above the old line's 0.15 and stars/scenes run ~15% under the
coordinate objective's — the flat cold start (no shaping until the
reach metric readies) and the new arrival currency plausibly both
contribute; the live smoke will say. The reach metric itself, on its
own golden: it reads true temporal gaps 3/10/24 as 4.3/11.7/24.6
decisions, prices pose changes below real travel, and returns NaN
across scenes.

THE ADVERSARIAL REVIEW AND ITS BILL (same session; 36 findings, 10
refuted, 26 confirmed with reproductions — every confirmed one either
fixed the same hour or on the ledger below). Fixed, each with a
golden: (1) CRITICAL — the reach metric's training gather indexed the
relabeler mirror with the protected reservoir's -1 sentinels; numpy's
negative wrapping turned every protected batch row into T copies of
one arbitrary view, teaching the ruler that a view is tens of
decisions from itself — silently, and only on runs long enough for a
ring lap, exactly where the short proof cannot see (live rows only
now). (2) Hindsight neighborhood decks crossed leg seams and skipped
the start-separation guard, paying the +10 arrival at the SPAWN when
a window straddled two legs launched from one anchor — the L-58 farm
rebuilt inside hindsight (decks are now same-leg and separation-
checked; the review's reproduction is the golden). (3) Arrival and
shaping scans now skip crash-gap rows. (4) Deck growth is ANCHORED to
the goal's lead view (creep refused). (5) A frameless BEGIN tick no
longer starts a viewless leg (L-58 stays armed). (6) The checkpoint
pause race (serialize mid-optimizer-step) is closed and a hung
learner now SKIPS the checkpoint loudly. (7) The metric's saturation
bin was untrainable at horizon==batch_length (now batch_length-1).
(8) The place graph's full-sort+BFS cache refresh scales its cadence
with map size. Plus: retired-ref annotations pruned at persistence,
weak goldens hardened (separation band, seam pairs, ring persistence
offsets, old-bank upgrade, economy audit, resume of the metric's age
and ring views).

THE DEBT LEDGER FROM THE REVIEW (known, measured or reasoned, not yet
paid — read before the live smoke): (a) cross-scene goal shaping
re-anchors at 0 and suppresses boundary steps, so a doorway loop can
re-harvest in-scene approach without paying the exit — inherited from
the old Euclidean design, bounded by clip/carry, watch goal_progress
beside scene_repeat in the smoke; (b) leg-end double-credits a reach
that fires on the leg's last decision (ledger blemish, pre-existing);
(c) the milestone economy models 12 steps but the paid registry is
per-NAME (bounded by plan vocabulary; the 1/sqrt(paid) decay is the
real cap); (d) Mission.ground's own confirm default is 1 — the L-64
gate lives in the trainer's explicit confirm=cfg wiring, which no
golden exercises end to end; (e) the eval `places` gates are
order-of-magnitude only, and fade frames near scene changes mint
places; (f) the director's mission/value_fn fusion hooks have no
goldens (pre-existing gap).
1. THE LOOP IS PROVEN TO LEARN — on the synthetic world, inside the
   green suite (test_mind_learning_e2e, 43,550 decisions / 1,997 train
   steps, measured 2026-08-21 AFTER the cures; the 2026-08-18 numbers
   for the same budget are in brackets):
     deaths per 1k decisions   1.98 -> 0.15   [2.87 -> 2.33]
     stars from its own play   25             [13]
     scene advances            23
     effective horizon         80.3 decisions (cont 0.9905) — the
                               number that read 14.4 at run4-final
     continuation gap          0.71 (ordinary - death)
     protected reservoir       79 windows over THREE event kinds
                               (counter, scene, death) [run4 in the
                               wild: 37 windows, 36 deaths + 1 entry]
     place graph               697 nodes, 4,135 edges
     checkpoint resume         LOSS-IDENTICAL on 25 training metrics
   Two INSTRUMENTS moved the other way and are reported, not hidden:
   the reward head's death-magnitude gap is 1.28 [4.72] and the
   critic's spawn-vs-death gap is -0.27. Both are now HARDER
   quantities: the heads no longer read the death flag off the row
   they are scoring, they must predict it from (latent, action) one
   step early (L-62). The behaviour is the scoreboard, and the
   behaviour is deaths down 92% and stars up 1.9x.
2. THE STUDENT MOVED, ALONE, AND IT IS MEASURED (run7, above): the
   first within-lineage improvement in this program's history, on
   displacement and coverage, with disjoint 90% CIs — and 2 of 8 sealed
   envs reached a second scene at fresh boot with no teacher and no
   savestates, which run4's student did 0 times in 24 env-runs. Stars
   remain 0 everywhere. run4's own hour (36 scene entries, mission to
   step 7 of 9, the painting bound 12x, no star — the warp needs a
   descending jump arc onto the canvas, L-41) is now ARCHIVE: schema 1
   checkpoints do not load into schema 2 (the outcome heads, the vec
   head, LayerNorm and the bank refs all changed shape). Its ARCHIVE
   (goals, ring, graph) still loads; its models do not.

### RUN9 — THE L-79 OBJECTIVE'S FIRST LIVE RUN, AND THE FIRST LIVE
### SM64 ON THIS MAC (2026-08-22 evening, owner's go; 180 min, 6 envs,
### Gemma on 4, film at runs/mind/run9/practice-e00.mp4)
THE ROAD THERE, paid in three 10-minute smokes (each stopped by its
own instruments, per the owner's rule):
  * TAUS RECALIBRATED ON NATIVE FRAMES first (L-41 probe; the probe
    itself found that the reset script hands over INSIDE the intro
    cutscene — input dead, camera panning — and that a savestate can
    restore into a frozen textbox; both now handled by
    verify-by-motion in the probe). The native numbers, 96px obs
    pipeline: floor 0.000 exactly (L-28 holds on this Mac); idle
    wander 0.78 over 8 s; sprint step 0.24; sep ~290 units 2.04;
    saturation ~3.0; TURNING 1.55 PER DECISION (L-2 in numbers: pose
    churn dwarfs travel; a full circle re-matches no closer than
    1.01; walk-out-and-return reads 4.07 at 235 units — opposite
    facing is maximal distance). Chosen: place_tau 1.2,
    goal_reached_tau 1.1, goal_separation_tau 2.2, goal_pair_tau 2.0,
    view_teleport_delta 3.0, mission_confirm_tau 2.0,
    mission_near_tau 2.4 (passed via --set; config defaults remain
    the mock calibration).
  * L-80 A SHARED GPU FAULTS UNDER FULL LOAD, AND A FAULT MUST COST A
    BATCH, NEVER THE RUN: with 6 native games + Metal Gemma + the MPS
    learner on one M1 Max, Metal command-buffer faults surface as
    AcceleratorError from WHATEVER torch op syncs next — smoke1 died
    with NaN baked into enc_conv.0.weight (loss falling normally
    right up to the fault); smoke2 died INSIDE the isfinite() check
    meant to guard it (a value test cannot catch a device fault).
    Cures, all live in run9: learner NaN fuses (non-finite loss or
    grad SKIPS the step, own counter), the act path is an exception
    boundary (a faulted decision costs one uniform action and a stale
    belief, own counter), and the checkpoint pause race is closed
    (idle cleared before the ready check; a hung learner SKIPS the
    checkpoint loudly). run9: 3 hours, act_faults 0, nan_skips 0,
    zero crashes — the fuses were armed and never needed, which is
    what armed should look like.
  * THE MAC PROFILE, measured then adopted: batch 16x64 (all else
    PC-identical) doubled the data rate and near-tripled the training
    rate on this shared GPU. The keep-PC-defaults stricture above
    protected cross-machine RESUME parity, and schema 3 already
    started a fresh lineage (old models cannot load) — so this is a
    recorded profile for the schema-3 line, not a silent tune. CPU
    was measured first and lost (0.051 steps/s vs 0.10 contended
    MPS). Throughput settled at ~5-7 decisions/s under sustained
    load (the PC does ~300): this Mac buys ~1/12 of a PC hour per
    hour, which is the budget context for every number below.

WHAT PRACTICE DID (the full system, run9's own three hours):
54,500 decisions, 1,199 train steps, 12 deaths (all protected),
4,210 visual places, 512 goals (bank saturated at min ~170), 23
savestates, 6,660 teacher commands / 359 grounded arrivals / 7 parse
fails, and SIX SCENE ENTRIES — the first at minute 88: env 1 WALKED
INTO THE CASTLE ([6,1]), the entry was protected in replay (L-63) and
minted a new_scene savestate the same tick (L-38); the L-6
scarce-scene draw then funded interior legs, and by minute 155 envs 1
and 4 were traversing the door in BOTH directions minutes apart
(genuine traversal, not the L-73 shuttle — repeat pairs pay nothing).
The reach metric went READY at minute ~35 and priced goal shaping in
learned temporal distance for the remaining 80% of the run — the
first time this program's reward has been paid with no coordinate
anywhere in the loop. hz held 294-333 all run; nov spiked to ~1.0 on
the castle entry exactly as the channel should; B and Z entropies
finished at 0.66/0.60, far off the floor (L-77/L-78 behaving).

THE SEALED EXAMS (student-alone, fresh boot, --repeats 3, 12 envs per
checkpoint, first-step-00002000 vs step-00009594-final):
                 2nd scene  CI90        places med  disp med  CI90
  FIRST (4 min)  0/12       [0, 0.184]  468.5       4,515   [2,590, 6,243]
  FINAL (3 h)    0/12       [0, 0.184]  467.5       9,615   [9,486, 10,797]
THE HONEST READ: the mission headline is FLAT (no student-alone castle
entry at either checkpoint; run7 needed 25k train steps for 2/8 — this
line has 1.2k). Locomotion DOUBLED with disjoint CI90s — the same
instrument run7's first within-lineage improvement showed, at 1/20 of
its training budget, now earned by a coordinate-free objective. And an
instrument lesson the exam taught for free: PLACES stayed flat while
displacement doubled — the final policy commits to long straight runs
(fewer pose-cells per stretch) where the infant policy wanders in
place minting poses; places measures VIEW coverage, not travel (L-2/
L-3 surfacing in the exam), so the two locomotion numbers are
complements, not substitutes. Films: runs/mind/run9/practice-e00.mp4
and runs/mind/exam-run9-{first,final}/rep00/e*.mp4. Next: `--from
runs/mind/run9` continues this lineage (L-69); the entitlement bar is
a student-alone castle entry, and the lifetime claim now has a
protocol that can make it.

### The deployment contract (unchanged in shape, honest in content)
One act path (`agent_loop.MindAgent.act`) serves practice AND sealed
eval. The policy sees: pixels, a goal IMAGE, previous executed action,
previous reward, event flags, goal meta (has_goal + age; the SOURCE is
no longer encoded — L-71) and 16 place-memory features. Since the L-79
rebuild the place graph keys on TOLERANT VIEW CLUSTERS of the same
pixels the policy sees (its memory features are topological — hop
proximities, degree, view-flow commitment/speed — not geometric), and
no coordinate exists anywhere in the act path or the training loop.
Raw telemetry never enters the vec, and now never enters the reward,
the goals, the curriculum, or the exam's aggregates either.

### THE GAP, RE-STATED AFTER THE L-79 REBUILD (2026-08-22)
The 98%-Euclidean training reward is GONE from the code: goal shaping
is the reach metric (temporal distance over views), arrival is a deck
match, novelty counts visual places, and the golden suite proves the
training signal coordinate-blind. What this session did NOT do: run
the real game (no live fleet without the owner's go; the native taus
must be recalibrated first — L-79 block). So the rebuilt objective is
proven to LEARN on the synthetic world and proven PORTABLE by test,
but its live SM64 behavior is unmeasured — the smoke in §"Next
session" is the bill. Still open beyond that: the star channel's zero
measure (reward_counter_bonus fired 0 times in 602,086 decisions
before the rebuild; unchanged by it) and the VLM-scored task reward
(Motif / SIMA-2's loop) as the mechanism aimed at it. Not done
either: batching `MindAgent.act` across envs (~2x end to end).

### Next session, in order
-1. DONE 2026-08-22 (see RUN9 above): taus recalibrated on native
   frames, three smokes cured L-80's faults, and the 3-hour live run
   completed with every instrument healthy. THE STANDING ORDER NOW:
   continue ONE LINEAGE — `--from runs/mind/run9` with the recorded
   native taus (they ride in run9's checkpointed config) — and read
   the sealed headline each session. Locomotion already doubled with
   disjoint CIs at 1.2k train steps; the entitlement bar is a
   student-alone castle entry. Watch the standing list plus:
   `reach=`'s * stays lit on resume, places-vs-displacement TOGETHER
   (they measure different things — RUN9's lesson), the director
   ledger's reached rates (near-100% = deck aliasing), and the
   act_faults / nan_skips fuse counters (climbing = stop, L-80).
0. THE CONTINUATION HEAD, THIRD ATTEMPT — and only with a measurement
   in hand before it is believed. Two cures have now been tried live:
   L-72's prior-shift calibration (keeps ~85-100% of an ideal horizon,
   degrading with reservoir size) and L-76's masking (REFUTED: 49-99%,
   worse at every prot band above 8). L-72 is what ships. The untried
   cure is IMPORTANCE WEIGHTING: keep the reservoir's rows in the
   continuation loss and weight each by its true-to-sampled frequency
   ratio, which corrects the covariate half AND retains the examples
   that L-76 proved this head cannot do without. The ratio is
   computable -- `replay.protected_share()` and `protected_size` are
   both known at sample time. VALIDATE ON THE SAME CONTROLLED
   COMPARISON used for run7 vs run8: fraction of hz_ideal achieved per
   prot band, normalized by each run's own term_env. A raw hz curve
   cannot answer this and twice looked as though it could.
1. WATCH L-78 ON ITS FIRST RUN: `bc_heads` should read 2 while the
   teacher never grabs and 3 once it does, and B should then behave
   like Z did in run8 (0.195 -> 0.318 rather than pinned at 0.060).
   If B still does not move with the clone off it, the anchor is not
   the answer for B either and the next suspect is the reward: nothing
   on the castle grounds pays for grabbing.
1. THEN re-smoke on the real game, minutes not hours (the owner's
   rule: a long run is earned by a smoke whose instruments read
   healthy). Watch, in this order:
     * `hz=` on the console line — the effective horizon in decisions.
       It must be HUNDREDS, not 14. If it is not, L-61 is not cured.
     * `nov=` — the normalized RND bonus. It must be non-zero and it
       must FALL on ground the fleet has covered.
     * `prot=` and the `protected` strata — scene windows must appear.
     * ent per head — B and Z must not be at the unimix floor.
     * `hindsight` in metrics.jsonl — `skipped` says how many windows
       had no honest goal.
2. Then the long run, ONE LINEAGE, resumed: `--minutes 120` then
   `--from runs/mind/run5 --out runs/mind/run5b` and again. The claim
   "learns over time" is a claim about lifetime and this is the first
   session in which the protocol can make it.
3. Sealed evals with REPLICATES (`--repeats 3`), read the HEADLINE
   (scene_entries, stars, envs_with_second_scene), not displacement.
   The next entitlement milestone is a student-only castle entry at
   fresh boot.
4. Only then consider the reward substrate (the open gap above) and
   the act-path batching.

### Where everything is
Green: all 26 suites via `scripts/core/tests/run_all.py` on the stable tree
(three new since the L-79 rebuild: test_rl_view — the pixel state space and
its measured calibration; test_rl_reach — the temporal metric learns time,
absorbs pose, NaNs across scenes; test_l79_portability — the law itself:
signals identical under lying coordinates). The behavioral suites for goals,
reward, placegraph, director and mission were REWRITTEN to pin the view
currency; the 11,000-step MPS proof is synthetic MockWorld evidence only.
Platform tests cover real MPS training/RNG state, CUDA routing, llama.cpp
slot-cache payloads, native artifact/launcher identity, and default-off
visible-slot wiring. Old line unchanged:
runs/ge/* as recorded; weights runs/ge/night4/policy-latest.pt. Mind
runs: runs/mind/run1..run4 (schema 1 — archive only, models will not
load). VLM server: as in §3. Session history lives in git, not here.
This document is the context; the mission in §1 is the goal; the laws
in §5 are binding.
