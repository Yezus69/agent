# Retired architectures: `mind`, AUTODIDACT, and the v4 coach path

**Status (2026-09-02).** The retired `scripts/core/` and `src/autodidact/`
implementations and their dedicated CI, tests, configs, ADRs, and reference
snapshot were removed. The obsolete root README was removed too. The active v4
agent in `src/agent/`, game interface in `src/sm64rl/`, boot action record, and
custom SM64 source in `extern/sm64-port/` remain. The old boot certificate was
removed because it named a superseded executable; the retained action record
was smoke-tested against the current native build. `docs/ARCHITECTURE.md` is
the current design and source of truth.

This note preserves what the deleted systems attempted, what their compute
established, and why they were retired. Neither system used human gameplay
demonstrations as policy-training data.

## Legacy `mind`

### What it was

`scripts/core/mind/` was a monolithic game-playing learner. It combined an RSSM
world model, imagination actor-critic learning, replay, self-imitation, place
memory, novelty-driven exploration, savestate curricula, and optional VLM
guidance. One policy was expected to discover and learn long sequences spanning
menus, navigation, level entry, traversal, and objectives.

### What the compute achieved

- The main live-SM64 lineage consumed about **5.23 million decisions** and
  **211,000 learner steps**, discovered about **55,000 archive nodes** across
  five scenes, and recorded 189 deaths.
- Exploration entered the castle and Bob-omb Battlefield without an expert
  route or human demonstration.
- It earned **zero stars**. The strongest located sealed student-only result
  entered a second scene in **1 of 16** episodes; a later evaluation was 0 of
  16.

### Why it failed

- Credit assignment still crossed minute-long action chains. Rare discoveries
  did not become reliable closed-loop skills.
- Novelty was easier to optimize than progress. The learner repeatedly exploited
  door oscillation, moat swimming, and water novelty.
- Much of the real intelligence remained in the human debugging loop: inspect
  footage, change shaping or archive selection, and restart training.
- Slow VLM suggestions and scripted navigation were unsuitable for real-time
  motor control and did not solve policy learning.

## AUTODIDACT (v3)

### What it was

`src/autodidact/` was a much larger attempt to make the entire research loop
safe and autonomous. It combined native environment workers, DINO/RSSM
perception, policy and learner services, goals, archives, reward capabilities,
ledgers, audits, safety gates, recovery logic, and orchestration.

### What the compute achieved

- Its infrastructure reached a 12-instance native soak and a suite of **694
  passing tests**.
- A representative five-hour run processed about **684,000 observations** at
  roughly **38 observations per second**.
- In those five hours the learner completed only **93 gradient updates**, kept
  effectively random action entropy, and recorded 34 alarms.
- It demonstrated infrastructure operation, not learned live-game competence;
  no successful learned SM64 behavior was established.

### Why it failed

- Infrastructure dominated the experiment: roughly 32,000 lines of
  orchestration and 37,000 lines of tests surrounded about 10,000 lines of
  learning code. Nine soak attempts failed on ledger, locking, admission, or
  recovery defects.
- A large RSSM/DINO inference path and 12 emulators contending for one GPU
  produced about **350 ms p99 latency**, starving the learner of useful updates.
- Cryptographic reward capabilities, hashing, ledgers, audits, and sandboxed
  checkers made measurement and iteration costly without improving behavior.
- Scripted menu pilots and seed players asked a multi-second-latency VLM to do
  motor control, which was the wrong timescale and the wrong role.

## Lasting result

These systems produced useful negative evidence: archive coverage is not the
same as learned competence; intrinsic novelty does not reliably represent game
progress; rare success must be converted into short-horizon, repeatable skills;
and research infrastructure must justify its cost in measured behavior. Their
removal is not evidence that the current v4 design is solved. It means only that future
work should not carry these two failed implementations forward.

## The v4 coach path (2026-09-01 to 2026-09-05)

### What it was

`src/agent/{coach,practice,programs,archive,explore,approach,restore,detectors,tv,body,ppo}.py` (removed
2026-09-05): a local VLM coach with tools (explore, define_practice, run_practice, evaluate, play, detectors,
notebook) directing a pixel-only recurrent PPO body through skills defined as (goal cell, reward program over
telemetry, reverse-curriculum ladder of savestates). Go-Explore discovery keyed cells by telemetry position.

### What the compute achieved

Power-on to castle interior discovered in ~30 min of blind discovery; body-alone castle entry from power-on
**12/16** after 65 min of practice; Bob-omb Battlefield entered; King Bob-omb grabbed by babble at the summit
(6 archive cells with `holds_boss`); the composed skill chain played from the root; **0 stars**. The coach ran
unattended for hours, diagnosed a too-coarse curriculum from a curve, split a stalled skill into two legs, and
retired superseded skills.

### Why it was retired

Its practical advantages came from information and reset mechanisms an unfamiliar commercial game does not
provide: coordinates for the archive key, coach-written rewards over telemetry, savestate reverse curricula, one
PPO body per skill, a hand-picked progress counter. A pixel-only low-level policy did not make the system
pixel-only. The owner's objective is an agent that watches a TV and holds a controller (see ARCHITECTURE.md).

### Lessons carried into v5 (from v4's own text)

#### Why the previous stacks failed (v4's analysis)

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

#### Measured on this box (2× RTX 4090, 24 cores; 2026-09-01)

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

#### Evidence that the coach loop worked (2026-09-02, Gemma-4-26B-A4B, unprompted)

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

#### v4's backlog (for the record)

- **Async frame readback in the native port** (ring of staging textures, map N frames
  late): sighted stepping from 360 to ~1000+ decisions/s. Requires a native rebuild.
- **Rich per-step measurement** (`OBS`: health, coins, floor height, Mario action id) as
  an opt-in for programs that need it.
- **Skill distillation and long-horizon play** with the coach as a supervisor at 0.1 Hz.
- **Visual cell keys** (DINOv2) for scenes without position telemetry.
- **A world model** as a sample-efficiency upgrade for practice, not as a foundation.
- **Daily deep review by an API-class model** on a token budget: reads the notebook,
  curves, and clips; writes lessons and a plan. The local coach executes.
