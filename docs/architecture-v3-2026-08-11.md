# Architecture v3 — a learned policy in the loop (2026-08-11)

This is the single source of truth for what we build. It supersedes
all prior architecture documents ("v1"/"v2", 2026-08-06 → 2026-08-10),
which were deleted in the 2026-08-11 refocus — everything from that
era still worth knowing is distilled, with numbers, into
docs/findings.md, and nothing else from it is needed to build. (The
complete pre-refocus repo, docs included, survives in a git bundle on
the owner's machine, outside this repository.) Where this document
mentions v1/v2 below, it is naming that failed program as history,
not citing a readable reference.

## 1. Mission (unchanged)

A general agent that LEARNS to play video games from pixels and beats
them. Super Mario 64 first; the same learner must move to a second
game with only a thin adapter changed. No cheating, defined by three
rings:

- **Ring 1 — CLAIM runs.** Fresh power-on. The agent acts from pixels
  only. No telemetry, no savestates, no memory of a route a human
  wrote. This is the only ring that earns capability claims.
- **Ring 2 — TRAINING LABELS.** Game-emitted telemetry (position,
  events, counters) may be used as disclosed labels DURING TRAINING:
  reward computation, evaluation scoring, dataset labeling. It never
  enters the policy's observations, at training time or claim time.
- **Ring 3 — PRACTICE.** Savestates are legal for practice. Weights
  trained in practice earn claims only through ring-1 runs.

Allowed priors: pretrained weights (DINOv2, Gemma-class VLMs). Game
knowledge may enter only through the VLM's own priors, generically
elicited — never hand-written routes, never per-star hand-authored
reward functions.

## 2. Why v1/v2 failed — the five root causes

Each of these is backed by the measured record in findings.md. The
new design exists to negate them.

1. **Learning was never in the control loop.** 100% of deployed motor
   behavior across two architectures was scripted (confirmed by the
   v2 program's own external audit; never fixed). The system learned
   perception and
   statistics ABOUT scripted options; the thing that acted was
   hand-authored state machines — game-specific by construction. The
   single motor-learning exercise that ever ran (session 26 CEM skill
   factory) got 32 episodes and died on an infrastructure bug.
2. **Self-imposed reward asceticism.** The old invariant stack banned
   scalar reward; dense progress signals were quarantined behind
   gated-instrument preregistration. This put the project voluntarily
   in the hardest RL regime (sparse terminal-only) while the
   mission's own ring 2 permitted telemetry as training labels the
   whole time — the v2 spec's final amendment (2026-08-10) admitted
   this in writing, and it was never used.
3. **Process mass.** Preregistration, immutable gates, byte-pinned
   evidence, acceptance-first scripts, external-review rounds,
   provenance walks. Three consecutive FOSC attempts (V1/V2/V3) died
   in line-ending validation, commit-shape validation, and a
   preflight guard — zero models trained. The main output of the
   final sessions was NOT-RUNNABLE receipts. The ceremony built to
   prevent self-deception ended up preventing learning.
4. **Perception-first sequencing.** Months of maps, codecs, and
   detector ladders before any policy learning. When the place codec
   failed indoors, the response was more perception ladders (ACPS,
   FOSC) instead of asking whether the agent needs an explicit map at
   all. Model-based RL agents learn spatial structure implicitly.
5. **VLM in the wrong roles.** Measured: VLM action-picking at
   chance; single-frame progress ranking at chance. Its measured
   strengths — binding/pointing (~0.9 precision), naming, high-level
   priors — were underused in favor of trying to extract structure it
   does not have for a 1996 game.

## 3. The system in one paragraph

A single recurrent policy (with a learned world model) consumes
pixels and emits controller actions at decision rate. It is trained
by reinforcement learning in the practice ring: savestate-anchored
episodes with DENSE reward computed from ring-2 telemetry by a
game-generic reward adapter. It is evaluated in the claim ring:
fresh boots, pixels only. A Director layer — the VLM plus the
experience ledgers already built (options, operators, outcome
records) — decides WHAT to practice next: which targets, which
savestate rings, which stars, allocating practice by measured
improvement. The retained perception instruments (Eye, HUD readers,
screen classifier) score claim runs from pixels on the evaluator
side. The scripted Phase-2 castle-entry chain is retained as a
frozen BASELINE to beat, and as reset plumbing. Generality is
enforced structurally: the learner and Director are game-agnostic;
everything game-specific lives in one small adapter per game.

```
                    +--------------------------------------+
                    | Layer 2  DIRECTOR (game-agnostic)    |
                    |  VLM (generic prompts) + ledgers     |
                    |  picks practice targets, curriculum  |
                    +-------------------+------------------+
                                        | practice orders
                    +-------------------v------------------+
                    | Layer 1  LEARNER (game-agnostic)     |
                    |  world model + recurrent policy      |
                    |  pixels -> actions @ decision rate   |
                    |  RL on dense adapter reward (ring 3) |
                    +-------------------+------------------+
                                        | actions / frames
   +------------------+ +---------------v----------------+ +------------------+
   | REWARD ADAPTER   | | Layer 0  ENV SUBSTRATE         | | EVAL INSTRUMENTS |
   | (per-game, thin) | | sm64rl: EnvironmentPool,       | | Eye, HUD, screen |
   | telemetry ->     | | savestates, telemetry wire,    | | classifier score |
   | generic reward   | | reset scripts, native builds   | | ring-1 runs      |
   +------------------+ +--------------------------------+ +------------------+
```

## 4. Layer 0 — environment substrate (exists; extend, don't rebuild)

`src/sm64rl` already provides: native SM64 processes with per-instance
working directories, a pipelined command API designed to drive many
instances from one thread (`EnvironmentPool` with slot grow/shrink/
burst), SAVE/LOAD savestates, and the telemetry-v1 wire. The native
build comes from `extern/sm64-port` + `scripts/patches` +
`scripts/build_sm64_port.ps1`.

- **Boot and menus are reset plumbing, not agent competence.** A
  deterministic reset script (donor code: MenuPolicy v4 in
  director.py, the fixed-prologue escape, the reprologue guard) takes
  the env from power-on to standing-in-world. Every RL benchmark
  treats resets this way. v2 spent a program's worth of effort making
  menu navigation a measured agent skill; that ends.
- **Named unknowns, measured in M0:** actual steps/sec per instance
  headless, max concurrent instances (the one-native-instance lease
  was a fleet-safety rule, not a hard constraint — revisit it),
  savestate save/load latency, end-to-end frame->action->frame
  latency at the decision rate.
- **Action interface:** the env accepts factored controller states
  (`ControllerState.from_factored_action`). The policy's action space
  is the factored controller (stick direction/magnitude + buttons) at
  100 ms decision grain to start. The 40-chunk grammar remains a
  legal discrete fallback. Finer grains are a measured upgrade, not a
  redesign.

## 5. Layer 1 — the learner (the new core)

**Observation:** pixels, downscaled (start 96x96 RGB at decision
rate). Frozen DINO features are a legal auxiliary input or encoder
initialization — an allowed prior — but the default is the learner's
own CNN encoder end-to-end. No telemetry, ever, in observations.

**Policy/model:** DreamerV3-class world-model RL is the default
algorithm: it is the strongest published single-GPU result for
pixel-input, sparse-ish-reward 3D games (Minecraft diamonds from
scratch), it learns spatial structure implicitly (replacing the whole
atlas/codec program), and its imagination training amortizes emulator
throughput. Fallback if M0 measures very high emulator throughput and
Dreamer proves fragile: PPO + recurrent policy over many parallel
envs. One of the two, chosen by M0's measurements; not both forever.

**Training loop (ring 3):**
- Practice episodes start from savestate rings placed by the Director
  (around a target: a star, a location frontier, an interaction).
- Dense reward from the reward adapter (§6). Short horizons, fast
  resets — this is where savestates convert a sparse game into a
  dense curriculum.
- Replay buffer + world model training run on the 4090 concurrently
  with env stepping.
- Intrinsic exploration (world-model disagreement or RND bonus) is on
  by default in EXPLORE-designated practice, off in claim runs.

**Claim protocol (ring 1):** fresh boot, reset script to in-world,
then the policy acts from pixels alone until episode end. Scored by
evaluator instruments + telemetry truth (scoring is evaluator-side,
ring-2-legal). A capability claim cites: N fresh boots, success
count, and the baseline it beats (random policy; where relevant, the
frozen scripted chain at .800 castle entry).

**No train/test input gap:** the policy consumes pixels in practice
too — telemetry touches only the reward channel. Promotion from
practice to claim changes the reset source and removes reward, not
the observation or action pathway.

## 6. The reward adapter — where generality is enforced

One small module per game (target: a few hundred lines, mostly
declarations). It declares:

- **State channels:** a continuous state vector from telemetry
  (position, velocity), used only inside reward primitives.
- **Progress counters:** monotone game counters (stars, keys).
- **Terminal events:** death, level exit, level entry.

From those declarations, GAME-GENERIC reward primitives (shared code,
never per-game) compose the practice reward:

- **Target-progress:** potential-based shaping on distance-to-target
  in the state space, where the TARGET is a recorded state from the
  agent's own experience (selected by the Director), never a
  hand-typed coordinate. Potential-based means policy-invariant at
  the optimum — standard, and it neutralizes most reward-hacking of
  the shaping term.
- **Event bonus/penalty:** counter increments (star grabbed), death,
  timeout cost per step.
- **Novelty:** intrinsic bonus, adapter-independent.

Hard rules: no per-star hand-authored reward functions; no route
waypoints authored by humans; targets trace to agent experience or
Director selection over agent experience. The adapter for game 2 is
the generality test: if moving games requires touching the learner or
Director, that is a design failure to fix, not to waive.

## 7. Layer 2 — the Director

The compounding "learns over time" layer, built on substrate that
already exists (taskstate.py, options.py, operators.py, planner.py,
registries.py — all generic).

- **Bookkeeping:** every practice campaign and claim run writes
  outcome records (the existing durable-journal path). Per-task
  success posteriors and time costs accumulate exactly as the option
  ledgers already do.
- **Allocation:** practice budget goes to expected improvement:
  tasks near the frontier of ability get rings; mastered tasks get
  retention spot-checks; blocked tasks get exploration or are shelved
  with a recorded reason.
- **VLM (Gemma-class, generic prompts only):** proposes subgoals and
  names for things the agent has seen (its measured strength),
  proposes curricula ("what would an experienced player try first?"),
  and answers screen-level questions during analysis. It never picks
  low-level actions (measured: chance) and never supplies routes.
- **Savestate ring placement:** rings are minted from the agent's own
  trajectories (max-progress frames, novel-area frames) — the
  session-26 mechanism, kept, minus the ceremony.

The Director starts as simple scheduling heuristics over the ledgers
plus VLM proposal calls. It earns sophistication (planning over
learned operators) only when the ledger volume demands it — v2 built
the planner before there was anything to plan over (K6/K7 fired).

## 8. Evaluation — instruments and honesty

- Retained pixel instruments score ring-1 runs: Eye events (death
  .994, transitions), HUD readers (star/lives digits), screen
  classifier (WORLD/FILE_SELECT gated). Telemetry may also score
  ring-1 runs evaluator-side; the pixel instruments keep us honest
  about what is visible.
- **Behavior is the scoreboard.** Loss curves, world-model metrics,
  and offline probes are diagnostics only — the record shows offline
  metrics do not predict live behavior (6x measured).
- Claims name their evidence: N boots, success rate, baseline
  comparison. A claim about a learned component cites a comparison
  where only that component varies. That's the whole epistemic rule
  set — the old apparatus (preregistration ceremony, immutability
  law, audit rounds, firewalls with provenance walks) is retired.
  What replaces it is small and cultural: report the number you got,
  including zeros.

## 9. Kept / retired / baseline

**KEPT, load-bearing:** sm64rl env substrate; native build + patches;
features.py (DINO retina, optional prior); Eye/HUD/screen instruments
(evaluator); ledger substrate (options/operators/taskstate/
registries/planner) as Director memory; elicitation
channel (elicit.py, generic prompts); harness plumbing; VLM client;
episodes/corpus loaders; the practice-ring minting idea.

**BASELINE, frozen, labeled scripted:** the Phase-2/M2 castle-entry
chain (attempt2 + entrychain + director's MenuPolicy + servo2 +
point_live). It is the .800 fresh-boot benchmark the learned policy
must eventually beat end-to-end, the donor for reset scripts, and
nothing else. No new scripted competence gets built.

**RETIRED (code kept only where listed above, programs ended):** the
atlas/place-codec mapping program (world model owns space; atlas2
stays as an offline instrument only); per-class detector route
compilation (4b-4f); conditioned pointer; ACPS/FOSC perception
ladders; the acceptance-script/audit/firewall process stack; menu
competence as agent skill; the Sol-review loop — external review is
the owner's call on the owner's schedule, never a standing gate.

## 10. Milestones — behavior-anchored, each cheap to verify

Each milestone names a kill/pivot so failure produces a decision,
not a stall. No preregistration ceremony: write the number down when
you get it.

- **M0 — substrate measurement (days).** Headless throughput (1, 4, 8
  instances), savestate latency, reset-script reliability (20/20 to
  in-world), reward adapter smoke on logged telemetry, random-policy
  episode harness end to end. DECIDES: Dreamer vs PPO default; the
  real decision rate. KILL: if throughput can't support ~1M practice
  steps/day, fix the substrate before any training.
- **M1 — first learned control (1-2 weeks).** From a savestate ring,
  the policy learns reach-target (location target from agent
  trajectory) beating random and a no-learning ablation on the same
  budget. This is the first learned motor behavior ever deployed in
  this repo. PIVOT: algorithm swap (the M0 loser), then convene.
- **M2 — first star in practice.** A full star grab (suggested first:
  a low-interaction star reachable by locomotion) from ring starts,
  >=50% over the final 100 practice episodes. PIVOT: curriculum
  density (more rings, shorter horizons) before algorithm blame.
- **M3 — first star from fresh boot, pixels only.** The claim the
  whole program exists for: blank file, power-on, learned policy,
  star banked. Any nonzero verified rate over >=20 boots is the
  milestone; then push the rate.
- **M4 — compounding.** Director schedules practice across >=5 star
  tasks; stars/hour and retention curves published per campaign.
- **M5 — second-game smoke.** New adapter + reset script for a second
  game; M0+M1 rerun with ZERO learner/Director code changes. Failures
  here are generality bugs, the most important kind.

## 11. Risks, stated plainly

- **Sample efficiency on one GPU.** SM64 stars are long-horizon.
  Mitigations: savestate curricula make horizons short; world-model
  imagination multiplies data; parallel instances multiply
  throughput. If M1/M2 stall, the honest reading is that this
  hardware cannot brute-force it and the Director must get better at
  curriculum, not that we return to scripting.
- **Camera + partial observability.** Recurrent state and camera
  actions in the action space; the world model carries memory. The
  old flow/ego-motion negatives don't bind a learned recurrent model.
- **Reward hacking.** Potential-based shaping + terminal bonuses are
  the least-hackable dense combo; watch for savestate-adjacent
  exploits in practice metrics; ring-1 claims are unhackable by
  construction (no reward there).
- **Forgetting across stars.** Shared trunk + per-task retention
  spot-checks in the Director's schedule (M4 measures it).
- **Long-tail capabilities** (swimming, carrying, cannons, Bowser
  fights): each is a curriculum problem for the same learner, not a
  new mechanism family. If one truly isn't learnable at budget, the
  record says so with numbers and the owner decides.
- **No guarantee of 120 stars.** This design maximizes probability of
  compounding learned competence on this hardware; it does not
  promise completion. What it does guarantee: every unit of effort
  goes into a learner that can generalize, not scaffolding that
  cannot.

## 12. Rules (complete list)

1. Behavior is the scoreboard; offline metrics are diagnostics.
2. runs/ is local data. Never committed. No evidence carve-outs.
3. No hand-written routes, waypoints, or per-star reward functions.
4. Telemetry: reward + evaluator scoring only. Never in observations.
5. Ring-1 claims: fresh boot, pixels only, report N and the baseline.
6. Scripted behavior is labeled BASELINE/plumbing, never competence.
7. Game-specific code lives in the adapter + reset script, nowhere
   else. The second-game smoke enforces this.
8. Docs update by replacement; a stale doc is a bug. One
   architecture doc (this one), one findings doc, CLAUDE.md.
9. Delete failed experiments' code; record the lesson in
   findings.md. History lives in the owner's local git bundle, not
   the tree.
10. No live fleet runs without Asav's explicit go; STOP discipline
    and the operational traps in findings.md stay binding.

## 13. Build order

M0 is next. Its work order: measure the four Layer-0 unknowns (§4),
write the reward adapter contract + SM64 adapter, wire a
random-policy episode loop end to end (savestate start, dense reward
logged, nothing learned), and pick the algorithm per §5. Then M1.
Sessions log a dated note at the top of CLAUDE.md's State section by
replacement. That is the entire process.
