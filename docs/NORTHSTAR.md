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

## 6. STATE AT HANDOFF (2026-08-18, after the pre-flight audit cure)

The owner's charge this session: ~20 h of training produced search
that stores progress but an agent that learns almost nothing -- find
the CORE causes independently and fix them. The audit found four
structural defects. All four are fixed, all green; no fleet was run
(owner's instruction), so every claim here is code-level, not
behavioral. The bar below stands unchanged and unmet.

### THE FOUR DEFECTS (each names its evidence; all fixed this session)
1. NO PATH FOR JUDGMENT INTO THE WEIGHTS. Every "what to do"
   decision was Gemma's; the net's dominant loss (compliance, ~8:1
   gradient pressure) taught it to reproduce the commanded sector
   GIVEN THE COMMAND AS INPUT -- the label sat inside the input, via
   a skip path built to make that mapping trivial. Nothing anywhere
   trained "given these pixels, what should be commanded". That is
   why compliance hit 0.965 while every other capability stayed
   flat: obedience was the only thing the architecture could learn.
   FIX: DRIVER HEADS on the Net (go 9-way / jump / grab) trained on
   every drive command as a supervised label -- (frame, PREVIOUS
   command) in, Gemma's command out, advantage-weighted at leg end
   (commands from attempts that beat their anchor's baseline teach
   up to 2.5x). System 2 is now a teacher being distilled, not just
   a puppeteer. Heartbeat: `drv_updates`, `drive_rows`, `drv_ent`
   (0.30-nat floor, L-20 one level up).
2. THE ENTITLEMENT TEST WAS UNRUNNABLE. eval_policy.py could only
   load the 3-channel BC PolicyNet; policy-latest.pt (the artifact
   of all training) could not be fresh-boot evaluated at all. FIX:
   eval_policy auto-detects a 5-channel Net and runs SELF-DRIVE --
   the driver heads command the net's own (0.965-proven) command
   wire every ~1.5 s, jump chains via the same press-release
   executor, camera pinned, no VLM, no savestates. Bar #1 is now a
   minutes-long command instead of a structural impossibility.
3. EXPERIENCE DIED WITH THE PROCESS. succ/star/comp replay were
   Python lists; star_replay's "forever" ended at exit; every run
   re-learned from empty buffers. FIX: `ge/replay_store.py` --
   succ (top-6k by advantage), star (all), drive (newest 8k) load
   at start and save hourly + at shutdown (atomic, corrupt-safe:
   a bad file is an empty buffer, never a crash). Experience is
   the data of learning; it now accumulates across runs.
4. COMPLIANCE NEVER ANNEALED, AND DEATHS ONLY PUNISHED. The solved
   skill kept full training cadence (also the biggest load behind
   the 5-7 Hz wall, old bottleneck 5); survival that WORKED paid
   nothing (old bottleneck 1: 4,806 neg updates, deaths/hour flat
   at ~45 for 8 h). FIX: compliance drops to 1/4 cadence at >=0.90
   measured compliance and snaps back if obedience decays
   (heartbeat: `comp_hot`); SURVIVAL-PAST-HAZARD -- standing where
   a remembered death happened arms a 6 s clock, and being alive
   AND moving when it fires harvests the trail into succ_replay at
   weight 1.5, once per zone per leg, 4/leg cap (loitering fails
   the moving test -- L-25 audited: the laziest paid behavior is
   walking through a dangerous place, which is the wanted skill).
   Heartbeat: `surv`.

### The smoke's findings (smoke-cure1, 12 min, 2026-08-17 14:30 --
### each paid for in exactly the way a smoke is supposed to pay)
- CONFIRMED WORKING: survival channel (40 harvests at the wall),
  compliance annealing (comp_hot False at 90 s, ZERO wasted comp
  updates at 0.974 compliance, self-corrects on dips), driver labels
  flowing, replay persisting, ratchet/banks/arrivals normal.
- DISEASE 5, THE FLOOR DEADLOCK (now cured): entropy floors gated
  the WHOLE update, and blocking the update also blocked the entropy
  bonus -- the only pressure that could lift a head back. Measured:
  stick CE skipped 100% of the smoke (0.2-0.33 nats under a 0.5
  floor: command-conditioned SHARPNESS, not collapse), A/B/Z at ~11%
  duty, night2's "floors resting at their gates" was this deadlock
  -- THE PROVEN IMPROVER (L-22) HAS BEEN MOSTLY INERT IN EVERY LIVE
  RUN. And the fresh driver go-head collapsed 1.75 -> 0.16 nats in
  105 updates over a ~260-row buffer, then deadlocked the same way.
  CURE (springs, not walls): label smoothing 0.05 bounds every CE
  optimum ABOVE its floor (stick 0.345/0.25, go 0.274/0.20, binary
  0.117/0.08, C 0.214/0.08) so imitation alone can never reach a
  floor; a head below floor drops only ITS CE while every entropy
  bonus stays live, so trips recover; driver min-buffer 1024.

### The owner's mid-run review (2026-08-17 ~22:00; two more cures)
- DISEASE 6, LABEL SKEW: driver labels were paired with the frame at
  VLM reply time -- 1,690 ms median (measured) after the frame the
  teacher judged, ~17 decisions of walking. CURE: labels carry the
  judged frame's stamp and join a per-env observation ring; no match
  within 0.35 s -> dropped and counted (drv_drops). Not retroactive:
  night3a/b's ~10k driver rows keep the skew and wash out of the
  reservoir over time.
- DISEASE 7, MASK SHORTCUT: the intent-box mask channel correlates
  with the GO answer at train time and is all-zero at fresh-boot
  eval. CURE: driver rows harvest mask-blind AND the training block
  zeros the channel, which scrubs the already-stored rows too.
- Acknowledged limits, deliberately NOT changed mid-run: the student
  is feed-forward and cannot represent the teacher's transcript/plan
  context (it learns the marginal, view-keyed policy -- recurrence is
  the next architecture step, after the entitlement number exists);
  the learning stack is outcome-weighted imitation, not TD RL, by
  L-21's paid-for verdict; telemetry stays on the curriculum/scoring
  side per the ring-2 boundary (L-6, L-41), never in observations.

### The owner's second review -> the student rebuilt (2026-08-17 late)
Owner stopped the fleet: fix the code first. Three structural
additions, all green, none run yet:
- TEACHER-CONTEXT PARITY: the Net input widened 5 -> 8 channels --
  three past gray views at the teacher's own filmstrip cadence
  (2.5 s stride). The teacher judges from now + 3 past views; the
  student judged from an instant, so part of every distillation
  label was unpredictable in principle. Zero-wired; 5ch-era
  checkpoints widen losslessly (resume and eval both); persisted
  replay rows migrate via widen_rows (standing-still fill).
- SELF-DRIVE PRACTICE LEGS (--self-frac, default 0.25): once the
  driver heads are trained (gate: drv_updates>1500 or 6k+ persisted
  labels), a fraction of legs are commanded by the agent's OWN
  driver heads -- System 2 does not steer them. Film stamps
  SELF-DRIVING; heartbeat: self_legs, self_cmds.
- SPAWN COVERAGE: 15% of free-drive legs start from the
  shallowest-lineage anchors (the spawn region), where the
  entitlement eval starts.

### The third audit -> the agency loop actually closed (2026-08-17,
### after midnight; every claim graded against the code, five real)
- D-8 THE LOOP WAS STILL OPEN AT THE DECISION LAYER (the audit's
  fatal, reproduced by their no_grad test and by ours): self-drive
  sampled the driver heads under no_grad, harvested no labels, and
  outcomes trained only the ACTION heads -- the driver heads
  learned exclusively from Gemma. The first self-drive design's
  "own action -> own outcome -> update" claim was FALSE as written.
  CURE, two channels, both verified at the gradient level:
  (a) OWN-COMMAND AWR -- every self-issued command is recorded on
  the exact obs it was chosen from and flushed at leg end weighted
  PURELY by attempt advantage (min(aw,2.5); zero advantage teaches
  zero -- the teacher's judgment floors at 1.0, the student's own
  choices only pay when they BEAT the start's baseline); (b) DAGGER
  -- on self-drive legs the teacher watches at half cadence and
  labels WITHOUT steering (no go_dir, no target, no intent, no
  arrival credit), so correction lands on the exact states the
  student's own mistakes produce. Compounding imitation error and
  teacher-forcing exposure bias are both addressed by (b) + own-
  command inputs in (a). Heartbeat: dagger.
- D-9 THE CAUSAL ACTION WAS MISSING FROM ITS OWN HARVEST: the
  just-executed action was appended to seq AFTER event processing,
  so the action that entered the door, grabbed the star, banked
  the cell, or caused the death was absent from the exact replay
  rows built to teach it -- and leaked into the NEXT segment as
  its first row. The rarest labels were the corrupt ones. CURE:
  the (state, action) row is stored the moment its consequence
  frame arrives, before any harvest reads seq.
- D-10 NO FULL-ROUTE OUTCOME LEARNING: outside the drill, good and
  bad legs all flushed at weight 1.0. CURE: EVERY drive-mode leg
  is scored (cells x death-quarter + banks + 150/arrival + bonus;
  axis term drill-only) against its start anchor's trailing
  baseline -- one AWR rule for drill practice, route legs, and
  self legs alike.
- D-11 ARCHIVE BATCH MATCHING WAS BLIND TO ITS OWN MINTS
  (reproduced): the batch distance matrix predates cells minted
  in the same call, so identical frames in one fleet step minted
  duplicate cells -- inflating novelty, scores, and the store.
  CURE in archive.py + a golden suite (test_ge_archive.py).
- HONESTY CUTS: the value head and the phi shaping reward are
  DELETED (computed-and-consumed-by-nothing was a costume, not a
  channel; L-21 retired the critic and the doc now says what the
  learner IS: outcome-weighted imitation + unlikelihood).
- Claims graded and REJECTED, with reasons: "telemetry use breaks
  pixels-only" (the ring-2 boundary is observations-only by
  design and golden-tested; the scoreboard may read the world --
  L-6/L-41 -- and bar #4 is where generality is tested); "needs a
  critic to be an agent" (episodic outcome-weighted regression IS
  return optimization; seven instrumented A2C failures are the
  paid-for evidence here).

### THE FOURTH ROUND: the system completed BEFORE any run (owner's
### order, 2026-08-18 -- "everything built, no shortcuts"; seven
### claims graded, five confirmed + fixed, the student rebuilt)
- THE RECURRENT STUDENT EXISTS. Net: GRUCell(512->192) over the
  fused trunk; every head (actions AND driver) reads
  cat(features, h) through columns that START AT ZERO -- behavior
  identical until gradients give memory meaning (golden-tested:
  outputs independent of h at init; donor preserved). Hidden state
  zeroed on restore/settle/process-restart (a teleport has no
  history), carried across every decision of a leg at act time and
  at eval. widen_ckpt migrates EVERY older checkpoint losslessly
  (5ch conv, 512 heads, no GRU); the value head is deleted for
  good. This is the cure for "identical views need different
  actions depending on task phase": the phase now lives in h.
- SEQUENCE REPLAY (replay_store v2): trails -- ordered rows
  [obs, cmd, act, label|None, label_src] with per-trail
  w_act/w_cmd/w_self and source (teacher/dagger/self) -- ragged
  npz persistence, quota-stratified cream (minorities first: the
  audit measured teacher rows crowding self rows out of cross-run
  retention). v1 flat rows are dropped on load with a note (their
  driver labels carried the pre-cure skew and cream destroyed
  their ordering).
- THE SEQUENCE ENGINE: one unified loss over 16-step BPTT windows
  (8 burn-in): advantage-weighted action CE + driver CE at labeled
  steps (teacher/DAgger at w_cmd >= 1; OWN commands at pure
  advantage w_self -- zero teaches zero, golden-tested), per-head
  smoothed-CE + entropy springs throughout; guarded unlikelihood
  runs on pre-death windows. Labels are written INTO live rows by
  the stamp join, so every harvest carries its labels.
- SCORING CURES (ge/scoring.py, testable): cold-start attempts
  with no per-anchor baseline are judged against the GLOBAL
  trailing distribution -- a failure teaches zero from the first
  leg (the old aw=0.5 default paid three identical zero-score
  failures 0.5/0.5/0.0, reproduced by the audit). Baselines
  PERSIST (replay/scores.json). Scores are mode-independent
  machine outcomes only: cells (death-quartered) + banks + scene
  entry 400 (ALL modes now; a self-driven transit through the
  correct door used to score zero) + boss 600 (all modes) +
  counter 2000; VLM-claimed arrivals pay nothing (they made
  teacher and self legs incomparable under one baseline, and
  REACHED was once an arrival farm).
- DAGGER IS STATELESS: labels come from a one-shot observer call
  (objective + route note + the student's ACTUAL recent commands),
  leaving the drive transcript untouched -- the old path wrote
  advice into the persistent conversation as if executed, and
  later labels reasoned from a fictional trajectory (audit,
  confirmed in vlm.py send semantics).
- ARCHIVE: same-batch anchor SPACING now enforced (two mints 1.2
  apart under anchor_tau no longer both anchor-worthy;
  golden-tested). NOT done: migrating the historical 447k-cell
  store's accumulated duplicates -- resumable data, working
  matcher, migration is a separate offline tool if census numbers
  ever matter more than they do.
- STABILITY FOR 12-24 H (the owner's standing question): every CE
  is label-smoothed so its optimum sits ABOVE its entropy floor
  (collapse unreachable by imitation alone); all weights are
  capped (aw<=4, w_cmd<=2.5, w_self<=2.5) and denominators
  floored; grad-clip 5.0, lr 5e-5 Adam unchanged; GRU gates bound
  h intrinsically; buffers are hard row-capped; baselines are
  trailing windows so score drift self-normalizes; compliance
  anneals on LIVE measurement (comp_ema), so if recurrent drift
  ever degrades obedience, comp_hot re-heats by itself. KNOWN
  WATCH ITEMS for the first smoke: train-horizon (16) vs
  act-horizon (a whole leg) hidden-state drift, and the sequence
  engine's wall-clock cost (~320 conv passes/step at cadence 2).
- STILL OPEN, HONESTLY: explicit goal INPUT (the mission is
  single-objective today, so task phase in h suffices; game #2 or
  multi-star needs goal conditioning); DAgger label quality vs the
  transcript-rich teacher (stateless labels trade context for
  truthfulness); the historical archive census.

### THE FIFTH ROUND: the pre-flight audit (2026-08-18 -- an outside
### engineer graded the built system NO-GO before any compute was
### spent; every claim verified against the code, five confirmed,
### one more found by our own pass, all cured, all green, still no
### run)
- R-1 THE MASK SHORTCUT WAS BACK (disease 7's regression): the
  sequence rebuild left TEACHER-labeled driver rows mask-lit; only
  self rows were zeroed, and the training block no longer scrubbed
  the channel. CURE, terminal this time: the intent-box mask channel
  is RETIRED as a net input -- all-zero at act, train, and eval
  (NO_BOX), persisted replay scrubbed on load. The channel stays in
  the observation for checkpoint-shape compat only; boxes remain
  scaffolding (servo, arrival gates, film). No code path can relight
  it.
- R-2 COMPLIANCE WAS TRAINING THE MEMORY IT CLAIMED NOT TO TOUCH:
  net(x, cmd) ran gru(z, 0) per shuffled one-step sample and heads
  read cat(z, h2) -- measured: head memory-column grad 2.37, GRU
  grad 0.0117 after one update, at the stack's highest cadence,
  against the sequence engine. CURE: the REACTIVE forward
  (reactive=True) -- no GRU in the graph, memory columns read zeros,
  gradient to memory exactly zero (golden-tested).
- R-3 THE GRU TRAINED AT THE WRONG HORIZON: random 16-step windows
  presenting h=0 at arbitrary mid-leg points (which actively rewards
  IGNORING memory), 8-step burn-in, a 400-row live cap that meant NO
  trail ever started at a leg start, and mid-leg harvests that
  cleared seq -- snapping training sequences exactly at the transits
  memory exists to carry across, while act-time h flowed on. CURE:
  stateful 96-step segments with full BPTT; h=0 presented only where
  it is TRUE (per-trail t0 flag; live cap raised to a full 600-row
  leg and t0 tracked through every trim); 24-step burn-in mid-trail;
  harvests copy without clearing; scaffold stand-rows kept for
  temporal continuity at amask=0 (replay v3: amask + t0; v2 loads
  with amask=1/t0=False; no real run has produced replay yet, so
  nothing is lost). The engine now runs ONE batched conv pass + a
  GRUCell chain, numerically identical to sequential forwards
  (golden-tested) -- 98 ms/step on the 4090 at B=4 L=96 (uint8
  crosses the bus, float32 minted on-GPU), cadence every 3rd
  iteration. Residual, honestly: act-time h runs 600-900 decisions
  vs 96-step training exposure over <=600-row trails -- reduced from
  structural to bounded; watch long-leg behavior in the first smoke.
- R-4 THE FLOOR DEADLOCK, THIRD OCCURRENCE: with every CE gated the
  function returned BEFORE its entropy bonus -- zero optimizer step
  on valid labeled data, reproduced. CURE: the springs step whenever
  any head sits under its floor (entropy-only recovery step,
  golden-tested). A gate that also blocks its own recovery force is
  now a named disease class; audit any new gate against it.
- R-5 THE EVALUATOR WAS UNTRUSTWORTHY: displacement paid death/menu/
  warp teleports as travel (dying off a cliff could out-score
  walking), the star counter and course altitude were absent from
  the instrument built to measure exactly them, process restarts
  were scored as gameplay, hidden state and command state walked
  through deaths, and policy sampling was unseeded. CURE:
  displacement within alive same-scene segments (METRIC V2 -- not
  comparable to any earlier eval.json; every arm including babble/
  bc-t6 must be RE-MEASURED under v2 before the entitlement
  comparison), counter_gain + max_altitude per env and in summary,
  restarted-process handling, h/cmd/filmstrip resets at death and
  world entry mirroring live-loop semantics, torch.manual_seed.
- R-6 (our pass, beyond the engineer's list) THE ECHO SHORTCUT IN
  DRIVER DISTILLATION: the command in force is net INPUT, and a
  persistent teacher's next label usually EQUALS it -- echoing the
  input reaches low CE without ever consulting pixels, and the
  closed self-drive loop turns that echo into self-confirmation (the
  compliance trap one level up; same family as R-1 and disease 6).
  CURE: driver-CE steps where the teacher CHANGED the command weigh
  2x, so the echo solution can never be sufficient; DAgger stays the
  structural backstop on self legs.

### THE FIRST SMOKE OF THE CURED SYSTEM (smoke-audit1, 40 min,
### 2026-08-18 02:11 -- drill 9-1, 4 envs, init night2 + fresh
### driver/GRU; and THE FIRST ENTITLEMENT NUMBER, bar #1, positive)
- TRAINING WAS HEALTHY END TO END: 4,366 sequence updates, loss
  1.211 -> 1.150 (half vs half), driver-go entropy settled in a
  1.4-1.7 band (never near the 0.20 floor; visibly SPRINGS -- rose
  when new labels diversified), seq grad-norm 3.6-3.9 with brief
  clip touches on fresh high-advantage trails, comp grad-norm ~2.8,
  stick entropy RECOVERED 0.53 -> 0.92 (the springs repaired
  night2's baked-in over-sharpening live), 1,117 driver labels at
  ZERO stamp-join drops, 111 survival harvests, 45 plan revisions
  (3 rejected), 84 route memos, compliance ~0.90 with comp_hot
  annealing and re-heating itself on dips. Loop held the 10 Hz
  pacer (30.0-30.2 s heartbeats throughout).
- THE ENTITLEMENT TEST RAN (first time ever) under eval metric v2,
  fresh boots, seed 21, 4 envs x 1500 ticks: SELF-DRIVE
  policy-latest med max-displacement 7,988 / med max-alt 1,209 vs
  bc-t6 3,204 / 928 vs babble 3,226 / 815. The 40-minute student
  SELF-DRIVES 2.5x ITS DONOR AND CONTROL; its worst env (5,292)
  beats both baseline medians. bc-t6 == babble under v2 -- the old
  recorded BC edge was partly teleport inflation, which is what v2
  exists to expose. No scene changes/stars in 150 s legs; no claim.
- THE DRILL AT 9-1: 36 banks, 4 peaks (best banked 1262), standing
  frontier settled at 1998, best single attempt reached axis 1899
  (a12173). 264 REJECTS vs 272 adopts: the pre-cure pool's top band
  is largely flight-apex liars and the revalidator burned them
  permanently (~14% of fleet time -- now persisted, see below). 16
  verified arrivals vs 22 unverified claims rejected.
- SMOKE-FOUND DEFECTS, ALL CURED SAME SESSION:
  (a) SESSION BUDGET vs SLOT CONTEXT: ChatSession budget (12000)
  sat above the server slot (4096) -- sessions grew to the ceiling,
  400'd, burned 2 extra calls, then hard-dropped the transcript
  WITHOUT the lessons digest (152 wasted calls; L-34's memory was
  amputated every ~2 min/env all run). CURE: budget 6500 / hard
  7800 sized under 8k slots (server relaunched -c 49152 parallel
  6); a 400 drops the transcript immediately (1 wasted call, not
  3); EVERY reset path re-seeds the carried lessons.
  (b) T0 STARVATION: --leg 900 vs the 600-row live cap meant NO
  attempt trail started at its leg's first decision -- the zero-h
  truth the sequence engine trains on existed only in short death
  trails. CURE: the live cap follows leg length; disk cream 9000.
  (c) POOL HYGIENE IS PAID-FOR KNOWLEDGE: drill_bad and settled
  values were run-local, so every run re-buys ~14% hygiene tax.
  CURE: both persist in replay/scores.json.
- STILL UNEXERCISED (gated, by design): self-drive legs + DAgger
  (labels_n 5000 gate is ~3 h of drive time at the measured ~25
  labels/min), neg engine (246 of 256 rows -- most summit deaths
  are sub-16-row post-restore falls that store nothing).

### NIGHT4 (2026-08-18, 6.1 h of a planned 12, stopped by the owner
### on a measured disease -- the system passed its stability test and
### failed its usefulness test, and both verdicts carry numbers)
- STABILITY: PASSED. 42,663 updates over 6.1 h; every entropy spring
  held (drv_ent oscillated 0.98-1.6, never within 4x of its floor;
  stick/ABZ healthy); gradient clipping bounded the DAgger-era load;
  10 Hz pacer exact all night; ZERO context-400s (the slot-sizing
  cure held); no crash, no leak (GPU 5.7 GB steady). The self-drive
  gate opened at hour 3 exactly as designed: 177 self legs, 4,763
  own commands, 2,624 DAgger labels, 6,042 neg updates -- every
  previously-unexercised channel ran for hours. Deaths/h 30, 25,
  12, 28, 23: NO decline (bar #2 unmet, reported as the zero it is).
- USEFULNESS: FAILED FLAT. Entitlement eval (metric v2, seed 21):
  night4 policy 7,534 median displacement / 989 altitude vs the
  40-minute policy's 7,988 / 1,209 -- WITHIN NOISE. Six hours of
  experience added nothing to fresh-boot competence (still ~2.3x
  babble/bc-t6; no regression either -- the weights did not decay).
  Scene changes from power-on: 0. Stars: 0.
- DISEASE 8, THE DOWNHILL RATCHET ECONOMY (the cause, quantified):
  attempt best-altitude by thirds 1434 -> 1388 -> 1340 while
  attempt SCORES rose 393 -> 1237; 34 summit-band (>=1600)
  attempts in hour 0 decayed to 2/h by hour 4; 184 ratchets walked
  the starts downhill; banks hit 266/h farming fresh low terrain.
  Root: cells (8/ea) + banks (120/ea) pay novelty wherever it is
  cheapest (L-25), the axis term pays 1/unit, and the lateral
  ratchet accepts anchors 150 BELOW the start -- compounded for six
  hours. AND the summit is unreachable by construction: the top-5
  high attempts (best 1958, near the boss) ended by TIME LIMIT not
  death, while no bank can mint above 1489 (pixel-novelty streaks
  cannot fire on explorer-covered views), so no foothold ever forms
  and every attempt re-climbs 500 units against a 90 s clock.
  Deaths cluster at altitude ~1190 (the slides), not the summit:
  the wall is a CLOCK+CHECKPOINT problem, not a skill problem.
- THE PRACTICE-EVAL GAP, said plainly: the drill trains course-
  segment behavior; the entitlement bar measures the route from
  power-on (castle grounds -> castle -> painting). Drill data
  cannot bend that curve until the route itself is practiced --
  spawn coverage exists only in free-drive mode and was 0% of this
  run's legs.
- CURES OWED (next session, before any long run):
  1. Drill economy: axis term x5-10; NO downhill ratchets (bank
     must be >= start value to promote); position-novelty banks --
     standing above the previous frontier stand IS bankable novelty
     (curriculum-side telemetry, ring-2 legal) so footholds can
     form on covered ground; a leg actively gaining altitude earns
     clock (L-46 applied to the leg timer).
  2. Split or re-aim practice at the route the bar measures: legs
     from spawn-region anchors driving castle -> painting (the
     mission's own route), so distillation covers what fresh-boot
     evals measure.
  3. Cosmetic: the drill-pool banner prints before the persisted
     blacklist loads (adoption already uses it).
1. SYSTEM 2'S DEPTH IS CAPPED BY THE HARNESS (was bottleneck 3):
   STEP echo 0/618, wrong boss belief self-correctable only by its
   own attempts (L-39), thinking-mode unused for strategist/route.
2. CURRICULUM SMOG (was bottleneck 4): banks mint faster than
   drilling validates; raise the streak bar or relevance-gate all
   banks, spend attempts deeper per anchor.
3. The driver heads start FRESH -- no offline data exists to warm
   them (comp/drive rows were never persisted before). They fill
   only during live drive runs (~10k labels/h at 4 envs, and
   drive_replay persists from now on).

### THE BAR (unchanged; agreed with the owner 2026-08-17)
1. FRESH-BOOT COMPETENCE (the entitlement test, still OWED): from
   power-on, no restores, no VLM, the policy alone must beat its
   own babble/bc-t6 baselines on scenes-reached and course
   altitude. NOW RUNNABLE: `eval_policy.py --checkpoint
   <policy-latest.pt>` self-drives. Until this number exists, only
   "the system found and stored progress" may be claimed.
2. A DECLINING DEATH RATE at a fixed hazard band (was flat at ~45/h
   across 8 night hours = zero reflex learning). Watch `surv` > 0
   and the curve bending.
3. FULL-STACK OBJECTIVE PROGRESS a human can watch: stand above
   1896, boss engagement (`boss-grab`), the star (counter-up).
   Frontier-by-ratchet alone is search, not skill.
4. TRANSFER: game #2 via only `rl/games/<game>.py` + prompts.

### Next session, in order
1. IMPLEMENT DISEASE 8's CURES (economy + route practice, above) --
   smoke them in minutes, watch attempt best-altitude STOP drifting
   down and a bank form above 1489.
2. Then a long run is re-earned. The curve that must bend:
   entitlement eval (metric v2, seed 21) -- 40 min: 7,988; 6 h:
   7,534 (flat). The third point must be higher, or the next
   autopsy starts at the distillation channel, not the scheduler.
3. Bar #2 watch continues: deaths/h showed no decline over 6 h at
   the drill band.

### Where everything is
Runs: `runs/ge/smoke-audit1` (the cured system's first run, 40 min,
film + metrics), `runs/ge/night1` (8.4h), `runs/ge/night2` (3.2h),
`runs/ge/proof1`. Weights: `runs/ge/smoke-audit1/policy-latest.pt`
(NEWEST -- trained driver heads + GRU, the 7,988 eval artifact),
`runs/ge/night2/policy-latest.pt`, donors `bc/bc-t6.pt`/`bc-t7.pt`.
Evals: `runs/ge/eval-v2-{smokepol,bct6,babble}/eval.json` (metric
v2, seed 21 -- the baseline triplet every later checkpoint compares
against). Archive: 12.6k anchors, 468k cells, 680 route plans.
Persistent replay LIVE at `runs/ge/main/replay/` (succ 6k rows /
144 labels, neg 246 rows, scores + blacklist). VLM server: UP
(pid-verified on the serving 4090, 6 slots x 8192 -- the SS3
sizing). The owner instructs the next session directly. This
document is the context; the mission in SS1 is the goal; the laws
in SS5 are binding.
