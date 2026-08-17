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
# VLM server (verify placement by pid->uuid join, ALWAYS):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  C:/Users/Asav/tools/llamacpp/llama-server.exe \
  -m <gemma-4-26B-A4B Q4_0.gguf> --mmproj <mmproj> --port 8090 \
  --jinja --device CUDA0 -ngl 999 -c 16384 --parallel 4 --cont-batching

# the archive explorer (search / curriculum machine):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  .venv/Scripts/python.exe scripts/core/ge/explore.py --out runs/ge/<name> \
  [--resume] --envs 10 --minutes N --rollout 320 --hold-max 26 \
  --bias-weight 5.0 --recency-pool 400 \
  --bias-prompts scripts/core/ge/prompts/sm64.json

# the live-harmony agent:
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  .venv/Scripts/python.exe scripts/core/ge/agent.py --run runs/ge/main \
  --out runs/ge/<name> --envs 4 --minutes N --film \
  --init runs/ge/main/bc/bc-t4.pt

# THE DRILL (frontier practice; the mechanism that broke the wall):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  .venv/Scripts/python.exe scripts/core/ge/agent.py --run runs/ge/main \
  --out runs/ge/<name> --envs 4 --minutes N --film \
  --init runs/ge/main/bc/bc-t6.pt \
  --prompts scripts/core/ge/prompts/sm64-agent.json \
  --drill 9-1 --leg 900 --hz 10
# drill ledger: scripts/core/ge/drill_report.py --out runs/ge/<name>

# cloning / evals / films:
.venv/Scripts/python.exe scripts/core/ge/bc.py --run runs/ge/main --steps N --out <pt>
.venv/Scripts/python.exe scripts/core/ge/eval_policy.py --run runs/ge/main \
  --checkpoint <pt>|--arm babble --out runs/ge/<tag> --envs 6 --ticks 2000 [--video]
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

## 6. STATE AT HANDOFF (2026-08-16 ~19:30, after the drill session)

- **THE WALL FELL. NO STAR YET.** The mountain frontier that had
  never moved past y~824 (3.46M explorer decisions; star4's 175 min)
  moved in one 115-min drill run to REACHED y=1877, SETTLED-STANDING
  y=1815, BANKED y=1576 (`runs/ge/drill-main2`; films
  `e1-record-attempt.mp4` — the y=1877 attempt — and `e1-full.mp4`).
  peak_counter 0, honestly: the summit and the boss are still above.
  Frontier curve inside the run: 921 @1.5min, 1220 @4, 1486 @6.5,
  1570 @17, settled 1593 @38, 1815 @80, consolidation after.
- **THE DRILL is the mechanism** (`agent.py --drill <scene>`, §3 for
  the incantation). Every leg starts at the top of ONE scene's
  frontier pool ranked by SETTLED value; an env RETRIES the SAME
  anchor inside the same pinned conversation, and each retry's STATUS
  carries a machine digest — attempt number, how the last one ended,
  the driver's own command tally, "you did not command JUMP even
  once." Banked ground RATCHETS the start (+40 on the axis); dry
  starts rotate (--drill-tries); every adopted anchor is revalidated
  by a 2.5s settle check (L-44 — 115 liars rejected in the proof
  run); give-up time is leg-local (L-46); the verifier holds fire
  while ground is being gained (L-47). The three learners run at
  three timescales: the transcript adapts within minutes, the archive
  ratchet never gives ground back, the wire distills command-labeled
  climbs continuously. Ledger: `ge/drill_report.py`.
- Numbers of record (drill-main2, 115 min, 4 envs): 416 attempts,
  99.6% time in 9-1 (star4: 26.4%); 224 banks, 63 ratchets, 115
  rejects, 21 deaths, 12 arrivals, **0 give-ups** (star4: 465);
  3,780 drive replies at 50% JUMP (0% before L-48's cure); 770
  memory recalls, 149 plan revisions, 78 wire updates, ent 0.79 at
  end, no collapse. Within-anchor learning: 22 of 31 drilled anchors
  improved or held attempt-over-attempt (a10381 +467, a10386 +250,
  a10331 +175 — the a10331 line is the record lineage).
- **The slide-zone census** (free, from the reject ledger): the bands
  ~830-1300 and ~1300-1600 are transit-only — everything banked there
  settles onto shelves near ~750 / ~1050 / ~1300 / ~1600 / 1815. The
  mountain is climbed shelf to shelf, and the drill converts each
  conquered shelf into the next start line automatically.
- Known leak (minor, next session): LATERAL banks reset the dry
  counter, so an env can grind one anchor past --drill-tries
  (a10482: 19 attempts). Rotation should reset only on banks ABOVE
  the anchor's own value.
- Cures shipped to BOTH modes with the drill: white fades are transit
  evidence and banking poison exactly like dark fades (L-45); the
  drive prompt gained terrain mode and retry-aware restart wording
  (prompts are data — sm64-agent.json).
- VLM server: unchanged (5 slots x 16k, convs 0-3, reflect pin 4,
  L-11/L-12). The gguf lives in the HF cache
  (`models--ggml-org--gemma-4-26b-a4b-it-GGUF/snapshots/bb45...`),
  NOT under tools/llamacpp (only the exe is there).
- Next session's obvious moves: (a) KEEP DRILLING — the ratchet was
  still moving at cutoff; longer --minutes, ship the dry-counter fix
  first. (b) The summit endgame: telemetry already carries a
  MARIO_HOLDS_BOSS flag that is dropped at the Ring2Sample boundary —
  when the drill stands on the summit shelf, that flag is the
  antechamber instrument for the throw-the-boss skill. (c) The owed
  scene-reached evals (eval_policy.py). (d) Explorer block seeded
  from the validated high anchors if the drill stalls two sessions
  running. (e) Keep L-39: every route word in the prompts today is
  either the model's own plan or generic technique elicitation.
- **LATE ADDENDUM (same evening): THE BRIDGE.** The owner reviewed
  the record film and ruled the behavior unintelligent — and the
  instruments agreed: compliance 0.42 vs a 0.375 chance floor (the
  wire was statistically untrained), the box channel lit 4.5% of the
  time, a single-frame input that cannot represent motion, and a
  learning stack taking ~4 starved gradient steps/minute against a
  babble-anchored KL. Cures, all shipped: (1) L-49 THE EXECUTOR IS A
  SUPERVISED PROBLEM: every commanded decision is a reusable label;
  replay buffers + steps every loop iteration ≈ 38x pressure (19 ->
  1,232 updates in comparable time). (2) L-50 MAKE THE MAPPING
  REPRESENTABLE: cmd->stick is a lookup table; a zero-init skip path
  (cmd -> stick/A logits) learns in dozens of steps what fc1's zeroed
  columns took thousands to surface. (3) The KL anchor to the babble
  donor is REMOVED (it was A2C-era; anchoring the executor to
  randomness fought the bridge); entropy floors are the brake (global
  0.35, bridge 0.15). (4) A gray temporal-difference MOTION channel
  (zero-wired) so sliding/boulders/momentum are perceivable at all.
  (5) Scaffold stand-and-look rows no longer harvested (they taught
  standing). Result (bridge-smoke2, 12 min): compliance 0.42-chance
  -> 0.65 mean / 0.86 windowed / per-env EMAs 0.94, and ON FILM a
  135-degree GO reversal turns Mario within ~0.8s
  (`runs/ge/bridge-smoke2/e3-obedience.mp4`). Honest side-effect: an
  OBEDIENT walker stops minting accidental novelty (banks 2/12min) —
  System 2 must now explore on purpose; expected, and the seam where
  RL (advantage-weighted imitation first) enters next. bc-t6-format
  checkpoints no longer load into the new 5-channel Net outside
  init_from_bc transplant.
- **LATER STILL (same night): THE HARMONY PASS** (commit 6295c96),
  after the owner ruled obedience is not intelligence and named the
  target: compression. (1) ROUTE NOTES: the model rewrites a tiny
  memo per drill anchor from each attempt — its own compression of
  trials into route knowledge — persisted in `runs/ge/main/
  routes.json`, injected on every retry, inherited up the ratchet.
  Working the first night: memos identify backtracking as waste and
  plan next variations; command churn fell from ~every-reply to ~0%.
  (2) SAMPLE-EFFICIENT RL: advantage-weighted imitation on SAME-START
  attempts — the drill's repeated trials give critic-free advantages
  vs each anchor's own trailing baseline (exp(adv/150), clipped);
  fixation traps get advantage ~0 by construction. (3) JUMP WAS
  MECHANICALLY BROKEN: consecutive A decisions are one held jump;
  chains need press-release edges (odd counts press). The agent could
  never chain-jump a slope before this. (4) MOVED feedback: every
  drive turn reports pixel-motion since the last command. (5)
  Scheduled exploration: every 4th dry attempt runs hot (stick T
  1.4). (6) The L-20 guard now watches the FREE heads only (A/B/Z,
  floor 0.15): the bridge's intended stick sharpening had frozen
  every success update through the old 5-head floor. Measured
  (harmony-smoke2, 18 min): 4,114 bridge + 831 AWR updates, 20 memo
  writes, 0 deaths, jump chains on film (`e2-harmony.mp4`).
- **AND THE TERRAIN PASS** (commit bb352b7), after the owner ruled
  the memos were compressing the wrong thing. They were: command
  tallies ("F x7, B x5") -- a seismograph of churn, not a route. Now
  the memo-writer receives the attempt's START/FARTHEST/END frames
  and must answer in LANDMARKS AND MOVES (button counts forbidden);
  first memos read "a cliffside blocks the path ahead -- focus on
  reaching the elevated ridge." The driver's screenshot carries a
  filmstrip bar of its own last ~8 s (three past views composited
  into ONE image -- same token cost; single-image is this model's
  preferred shape per its card, which also confirms our temp 1.0 /
  top_p 0.95 / top_k 64 and 256K ctx headroom). BLOCKED escalation
  ships as a backstop and never fires -- MOVED feedback already
  makes the driver drop a dead command after ONE strike.
  terrain-smoke1 (22 min): banks 2 -> 12, stand 1624, best real
  climb +356 from a validated crest on film (`e3-climb-1660.mp4`),
  20 terrain memos, 0 deaths. bc-t7 trained (14k steps, loss 2.68,
  full course-heavy archive) -- next run inits from it. STILL OWED:
  the 1600-band wall, the summit, the star; the loop runs ~5 Hz
  wall under training load (game time intact -- pace or thread the
  training engine); route memos -> STEP-PROGRAMS (Gemma authors
  numbered waypoint plans, the machine tracks the current step; its
  Codeforces-1718 coding strength is the warrant); thinking-mode
  for strategist/route calls (L-11 budgets apply).
- **NIGHT (same session): PROOF, AUDIT, LAUNCH.** proof1 (90 min,
  directed frontier): compliance 0.55 -> 0.764 within-run, +409
  frontier with 10 gated ratchets, 47 verified arrivals, 1 death, 0
  give-ups — a learning system, still gated by the 1600 band. A
  26-agent adversarial audit then confirmed 20 defects (3 fatal)
  that would have broken a 12-24 h run; all fixed in commit 63a4e35
  (stick-entropy brake + gauge, AWR zero-teaches-zero with absolute
  normalization, per-leg star gate, PERMANENT star replay,
  mario_holds_boss leg bonus, verifier epoch guard, async relevance
  gate, slot split — server now `--parallel 6 -c 98304`, atomic
  locked save_meta, crash-resume loader + hourly snapshots, n_cells
  gauge + capacity raised 700k -> 1.2M, STEP in the reply grammar).
  night-smoke verified every fix live (resume carried compliance
  0.899; stick brake correctly holding). THE FIRST 12-HOUR RUN
  (`runs/ge/night1`, owner-authorized, launched ~23:59) inits from
  the day's learned net. Known open: STEP reports still 0 (plans
  injected, model does not echo step numbers — diagnose morning);
  the model's own boss plan says "jump on his head" (its belief;
  L-39 forbids correcting it — its own attempts must teach it).
- The owner instructs the next session directly. This document is the
  context; the mission in §1 is the goal; the laws in §5 are binding.
