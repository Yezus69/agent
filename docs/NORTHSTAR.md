# NORTHSTAR — the mission, the laws, and the state (2026-08-15)

This is the single document a new session reads. It condenses two
programs' worth of paid-for learning (2026-08-06 → 2026-08-15) and the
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
  owner's audit; the Sutton loop, whole). One honest deployment
  contract: the policy sees pixels + a goal IMAGE + a declared vector
  (prev executed action, prev reward, event flags, goal meta, place-
  memory retrieval) built by ONE code path at practice and at eval
  (`agent_loop.py`). Organs: RSSM world model with reward/continuation
  heads and an ensemble for disagreement (`worldmodel.py`);
  imagination actor-critic, lambda returns, percentile normalization
  (`policy.py`); transition-centric sequence replay + stratified
  rare-event reservoir, persisted continuously (`replay.py`);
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
  .venv/Scripts/python.exe scripts/core/mind/trainer.py \
    --out runs/mind/<name> --minutes N --envs 6 [--resume] [--set k=v]
  # sealed fresh-boot eval of a checkpoint:
  .venv/Scripts/python.exe scripts/core/mind/run_eval.py \
    --out runs/mind/eval-<tag> --checkpoint runs/mind/<name> [--video]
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

```
# VLM server (verify placement by pid->uuid join, ALWAYS).
# SIZE THE SLOTS TO THE CLIENT: --parallel = envs + 2 (verifier +
# reflect), and -c = 8192 x parallel -- ChatSession's budget (6500,
# hard 7800) must fit UNDER the per-slot context or every session
# grows to the ceiling and 400s (152 wasted calls + silent mid-leg
# amnesia, measured smoke-audit1 on 4096/slot):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  C:/Users/Asav/tools/llamacpp/llama-server.exe \
  -m <gemma-4-26B-A4B Q4_0.gguf> --mmproj <mmproj> --port 8090 \
  --jinja --device CUDA0 -ngl 999 -c 49152 --parallel 6 --cont-batching

# the archive explorer (search / curriculum machine):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  .venv/Scripts/python.exe scripts/core/ge/explore.py --out runs/ge/<name> \
  [--resume] --envs 10 --minutes N --rollout 320 --hold-max 26 \
  --bias-weight 5.0 --recency-pool 400 \
  --bias-prompts scripts/core/ge/prompts/sm64.json

# THE ROUTE RUN (the mission's own config -- L-54: practice what
# the bar measures; 35% of legs start at spawn):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  .venv/Scripts/python.exe scripts/core/ge/agent.py --run runs/ge/main \
  --out runs/ge/<name> --envs 4 --minutes N --film \
  --init runs/ge/night4/policy-latest.pt \
  --prompts scripts/core/ge/prompts/sm64-agent.json --hz 10

# the drill (a TOOL for one known wall, not the default -- L-49/50
# were priced in it): add --drill <scene> --leg 900
# drill ledger: scripts/core/ge/drill_report.py --out runs/ge/<name>

# cloning / evals / films:
.venv/Scripts/python.exe scripts/core/ge/bc.py --run runs/ge/main --steps N --out <pt>
.venv/Scripts/python.exe scripts/core/ge/eval_policy.py --run runs/ge/main \
  --checkpoint <pt>|--arm babble --out runs/ge/<tag> --envs 6 --ticks 2000 [--video]
# a 5-channel Net checkpoint (policy-latest.pt) is auto-detected and
# runs SELF-DRIVE: its driver heads command its own command wire every
# ~1.5 s, no VLM, no savestates -- the entitlement test of the bar
.venv/Scripts/python.exe scripts/core/ge/lineage_video.py --run runs/ge/main --deepest

# green: .venv/Scripts/python.exe scripts/core/tests/run_all.py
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

## 6. STATE (2026-08-18 evening: THE MIND EXISTS)

### What happened this session
The owner commissioned an independent architecture audit and directed
a rebuild: the outcome-weighted cloning line cannot learn
action -> consequence -> changed choice (night4: flat entitlement,
collapsed driver, proxies optimized). `scripts/core/mind/` (SS3) was
built WHOLE in one session on the owner's order: world model +
imagination actor-critic, transition replay with hindsight goals,
place-graph memory at act time, Go-Explore director, bounded VLM,
complete continual-state checkpoints, sealed eval, and a synthetic
proof world. The ge/ line is untouched and remains the comparison arm.

### The two facts every session must hold
1. THE LOOP IS PROVEN TO LEARN — on the synthetic world, inside the
   green suite (test_mind_learning_e2e, ~15 min of it): the death rate
   falls with experience (2.87 -> 2.33 per 1k decisions within one
   test budget), the reward model separates death by 4.72, stars are
   collected from the agent's own play (13 in 43k decisions: explore
   -> portal -> star, the whole objective chain), the place graph is
   a real map, and a checkpoint resume is LOSS-IDENTICAL (21 training
   metrics). The critic's death pricing is an INSTRUMENT, not yet a
   proof — it chains behind the prior's death dynamics and needs
   long-run scale; watch it live.
2. THE TAUGHT HOUR BENT THE CURVE (run2, 2026-08-18 evening; run1's
   history below it). THE TEACHER exists (mind/teacher.py): Gemma
   drives 4 of 6 envs through the proven conversation-drive contract
   on the EXECUTED stream; the world model/critic learn from those
   transitions; a 0.3 BC prior on teacher rows seeds the actor; eval
   stays student-only. run2: 157,360 decisions, 4,374 drive commands,
   89 arrivals, 5 parse fails, 6,420 nodes, 31 deaths, zero crashes;
   every head differentiated (A 0.31, B 0.32, Z 0.35, stick 0.99 —
   the teacher taught WHEN to jump). Sealed student-only protocol
   (seed 21, 4 envs, 3000 ticks), median max displacement:
     untrained 5,447 [4,026-7,100]  -> run2 final 7,909 [6,763-8,582]
     (run1's farm hour: 2,088 — the teacher + honest economy undid it)
   run2 first-checkpoint (4 min) already 8,786: displacement
   SATURATES at the castle grounds' radius (~8-9k) — the bar's live
   signals are now nodes 225 -> 440 and path length 81k -> 112k,
   both up. Old-line context (their protocol): babble 3,226, night4
   six-hour 7,534. STARS AND CASTLE ENTRIES REMAIN ZERO in practice
   and eval — the next frontier is THE DOOR, and displacement can no
   longer measure progress toward it.
   HISTORY — run1 (teacherless): practice returns rose via the
   ring-goal arrival farm while fresh-boot displacement halved; the
   outcome ledger caught it in one hour; cured (L-58).
   EVENING (owner-directed deepening; run3 was stopped at 95 s on the
   owner's order to build instead of re-run): (a) STEERING CURES —
   C re-pinned (L-18 re-paid: a free C head scrambled the screen-
   relative drive contract all of run2; arrivals ran 4-7x under the
   GE line's), the teacher drives EVERY head while a directive is
   fresh (a demonstration the student scribbles over is not a
   demonstration), follow-through ported (L-37); validated in a
   10-min smoke (buttons quiet: A 0.12, B/Z 0.07, C 0.0).
   (b) THE FUSION — mission.py: the self-briefed plan is PARSED into
   steps that accumulate place-bindings from the agent's own grounded
   arrivals (named REASONER goals + node annotations), current-step
   tracking from the driver's STEP reports (environment-vetoed),
   persistent across legs, resumes, and replans; the director AIMS at
   it (goals speaking the current step's words outscore scenery; ring
   draws concentrate 3:1 near its bound places — L-43); the CRITIC
   prices every candidate goal from the live belief
   (MindAgent.goal_values -> director.value_fn) so learned
   environment value arbitrates the reasoner's advice at act time;
   the wheel transfers by measured BC agreement (follow_p anneals
   1.0 -> 0.5); and the BC prior HALVES every 2k train steps —
   RL owns the endgame, structurally (owner's directive: the agent
   must never be a mere cloner). All 19 golden suites pass.

### The deployment contract (the audit's cure, now structural)
One act path (`agent_loop.MindAgent.act`) serves practice AND sealed
eval. The policy sees: pixels, a goal IMAGE, previous executed action,
previous reward (the agent's own RewardEngine runs at eval too), event
flags, goal meta, and 16 place-memory features. The place graph keys
on telemetry position INSIDE the memory system (the hippocampus, not
the eyes; the owner's 2026-08-18 directive resolved open item #1 in
favor of the map-at-act-time). Raw telemetry never enters the vec.
Known open flags: `mind_allow_c=True` lets the policy steer the camera
(position-keyed rewards remove the view-spin currency, but L-18 has
not been re-priced under the mind — watch pursuit-like failures);
trainer-side film is not wired (films come from run_eval --video).

### Next session, in order (the door is the frontier)
1. Owner's go -> THE FUSED RUN (all evening cures in):
   `trainer.py --out runs/mind/run4 --minutes N --envs 6
    --set vlm_url=http://127.0.0.1:8090`
   The one number that matters: a SCENE ENTRY from power-on
   (displacement is saturated at the grounds' radius). The mission
   should visibly climb: watch `mission` in metrics.jsonl (current
   step, bound steps), `grounded` events naming the door, ring draws
   concentrating near it, follow_p falling as the student earns the
   wheel, bc_weight_now halving away.
2. Watch beside it: teacher arrivals/parse fails, ledger reach rates
   (ring well under 50%), deaths/h, per-head entropies (quiet
   buttons, decisive stick, C pinned at 0).
3. Sealed evals: first- vs final (+ --video); nodes and path length
   are the live curve signals until a second scene exists.
4. Nulls have instruments waiting: L-55/56 probes, the critic gap,
   the ledger, the mission's own bound/step trace.

### Where everything is
Mind smoke: runs/mind/smoke1 (checkpoints + 263 MB replay shards +
metrics/events jsonl). Green: 17 suites via
scripts/core/tests/run_all.py (includes the e2e learning proof).
Old line unchanged: runs/ge/* as recorded in the previous state;
weights runs/ge/night4/policy-latest.pt; the eval-v2 curve points
stand. VLM server: UP on the serving 4090 (6 slots x 8192). Session
history lives in git, not here. This document is the context; the
mission in SS1 is the goal; the laws in SS5 are binding.
