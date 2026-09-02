# AGENT — architecture v4: a coach, a body, and a gym

**Status: v4 replaces the AUTODIDACT v3 specification (2026-09-01).** The v3 text is in
this file's git history. Code under `src/autodidact/` is retired: nothing new may import
it. The live implementation is `src/agent/`.

## 0. Why the previous two stacks failed (from their own evidence)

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

## 1. What the agent is

Like a person: a fast **body** that acts at 10–20 Hz from pixels and gets better by
practice, and a slow **mind** (the coach, a local LLM/VLM) that watches, decides what to
practice, writes down what it learns, and composes skills into play. The mind's latency
does not matter because the body is autonomous within a skill.

The loop that previously ran in Claude sessions — look at clips, notice the objective is
wrong, rewrite the reward, restart practice from a better start, verify — now runs
inside the agent, continuously, on the owner's own GPU. That is the sense in which this
is a true agent: it improves itself without a paid session in the loop.

## 2. Principles

- **No external gameplay data.** No human demonstrations, videos, or walkthroughs. The
  coach's general knowledge from pretraining is allowed (a first-time human player also
  arrives knowing what a door is).
- **Pixel-only body.** The policy sees frames and its own previous action. Nothing
  privileged ever enters `agent/body.py`. This is what makes the body deployable on games
  that expose nothing.
- **Privileged coach.** The coach and the reward programs it writes may use whatever the
  environment exposes (SM64 port: scene, position, stars, death; Isaac Lab: full sim
  state; a live shooter: nothing, so the coach writes pixel detectors instead). The
  measurement interface is one dict per step (`agent/measure.py`); adapters fill what
  they can.
- **States are earned.** Every start state comes from the archive, and the archive holds
  only states the agent reached itself from the power-on root. The declarative boot
  record through the menus is the one scripted sequence.
- **No routes in code or prompts.** Nothing game-specific beyond names and the adapter.
  The coach defines *what* to learn (goal, reward, start ladder), never *how* to move.
- **Behaviour is the scoreboard.** Fresh-boot, body-alone evaluation. Numbers can lie;
  clips are attached to every practice report so the coach (and the owner) see the play.
- **Boring infrastructure.** Files, JSON, PNG, one PyTorch process. Add machinery only
  when a measured failure demands it.

## 3. Components (`src/agent/`)

### 3.1 Gym — `sm64_env.py`, `archive.py`, `mock_env.py`
- `Sm64Fleet(n)`: N hidden native instances. Boots from power-on via the certified boot
  record in ~3 s. Two stepping modes because frame readback, not game logic, is the
  bottleneck on this box:
  - **blind** (`step_blind`): STEP with rendering muted, telemetry only — **~3000
    decisions/s** with 8 instances. Used for discovery.
  - **sighted** (`step`): ACTFRAME, frames + telemetry — **~360 decisions/s** at 160×90
    regardless of instance count (shared readback ceiling). Used for practice and play.
  Instance 0 captures at 320×180 for the coach's eyes; the rest at policy resolution.
  Savestates are in-memory blobs (6.6 MB, ~1 MB zlib); save/load is sub-millisecond.
- `Archive`: Go-Explore cells keyed by (scene, area, stars, x/200, y/120, z/200) with
  the savestate that first reached them, parent cell, depth, thumbnail. `chain(cell)` is
  the root→cell path and doubles as the reverse-curriculum ladder. Selection weight
  1/√(1+chosen) shaped by the coach's focus (scene weights, prefer high/far/new/frontier,
  near, height band). A cell is minted only after its key has held for 3 decisions (a
  place is somewhere you can stay, so mid-jump states are not cells), at most 4 per env
  per rollout (the rest are rediscovered from those). Savestates are stored as zlib'd
  xor-deltas against the parent with a full keyframe every 8 levels (a 2-step child is
  57 KB instead of 2.6 MB), compressed and written on a background thread parent-first
  with backpressure, so discovery never waits on zlib. The first live run wrote 6 GB
  and ran at 55 decisions/s because it did none of this.
- `MockFleet`: a CPU world with the same interface (two scenes, a moat with one bridge,
  a door, a star) so the whole loop is tested in minutes without the emulator.

### 3.2 Body — `body.py`, `ppo.py`
- IMPALA-style residual CNN over 2 stacked 160×90 RGB frames → 512 → concat skill
  embedding (32) and previous action one-hot (36) → GRU 512 → five categorical pad heads
  (stick 25, A, B, Z, C 5) and a value head. 10M parameters, ~2 ms per batched step.
- Recurrent PPO: rollouts of 128 steps, GAE, clipped objective, entropy bonus (0.004: the
  five heads' entropies add, so this matches the usual single-head 0.01–0.02), running
  return normalization, two minibatches of whole env sequences, lr 1.5e-4. Nothing exotic.
  The step size was tuned from live evidence: 512-sample rollouts in 128-sample
  minibatches at 2.5e-4 gave clip fractions of 0.44 and rung rates that slid while
  "training" (policy churn); healthy is 0.1–0.2 with entropy trending down. Entropy is
  kept in a band [2.5, 4.5] by a controller on the coefficient (a fixed 0.01 sat at ~6.0
  forever; a fixed 0.004 collapsed to 0.12 and the body could no longer explore), and
  every head mixes in 1% uniform probability as a hard floor against collapse. Acting and
  learning overlap: the fleet is stepped with an actor copy while the previous rollout
  trains on a background thread; the actor is refreshed after each update (one rollout
  stale at most), so PPO updates no longer block the emulators.
- One body **per skill**, warm-started from the latest trained body. Sharing one body across
  skills forgot them: live, castle entry went from 12/16 to 0/16 while the same body spent
  two hours on the Bob-omb skills, even with distinct skill embeddings. Warm starts keep the
  transfer (the inside leg of the castle learned in 150 s from the castle-entry body);
  separate checkpoints keep finished skills finished. `play` and `evaluate` switch bodies
  per skill. Distilling the library back into one body is the road to a single 20 Hz agent
  and stays on the backlog until the library is worth distilling.

### 3.3 Practice — `practice.py`, `programs.py`
A practice is (ladder of archive cells hard→easy, program, horizon, budget). The
program is small Python the coach writes:
```python
def reward(prev, cur, ctx) -> float      # dense, small
def success(prev, cur, ctx) -> bool      # ends the episode with +bonus
def failure(prev, cur, ctx) -> bool      # default: death
```
`ctx` carries the start and goal measures, the chain root→goal, a scratch dict, and
`progress_along(points, pos, last)`: dense progress along the agent's *own* discovered
path, which is route-agnostic and works for any goal cell. Promotion happens when the
current rung clears 0.7 over its last 16 episodes, or when the next harder rung's probe
episodes already do (ladders are not monotone in difficulty: a rung can sit on a hilltop
detour the babble took, and live the harder rung ran 0.75–0.94 while the detour rung sat at
0.4). Rungs are spaced by distance
travelled along the chain (≤1200 units) and by babble time (≤80 decisions), with a rung at
every scene change: discovery chains wander and neighbouring cells can be a whole rollout
apart, so spacing by cell count once put a rung on a hilltop 4,700 units from the next
one, and that rung sat at 0.0 success for a thousand episodes. When discovery mints a cell in
a new scene it records the last measure in the old scene (`entry_from`), and the chain
carries that point, so progress keeps its gradient through the door instead of peaking at
the cell before it. Scene transitions are also **world knowledge**: every forward scene
change a practice triggers is recorded in the archive as "from scene A you enter B at about
(x,y,z)", and any later practice whose chain crosses A→B without its own point inserts the
shared one (live: the Bob-omb skill's outside rungs had no castle-door shaping until this,
because the door had been learned on the castle-entry skill's chain). The episode horizon
grows with a rung's distance from the goal (60 decisions per rung to go, capped at 3× the
base). Skills compose: `define_practice(start_skill=A)` makes the new skill's hardest rung
the **handover states** of A, the actual end states of A's successful episodes (minted as
retired archive cells during A's evaluations and plays), so the next skill is practised
from exactly the distribution it will be handed in `play`. Live lesson: an inside-the-castle
leg practised from a deeper lobby savestate went 0/8 when handed the interior spawn by the
castle-entry skill, and walked back out the door. `start_cell` is the manual form. The
advice line points the coach at this decomposition when a chain crosses a scene another
skill already reaches, and at retiring whole-journey skills a composed pair supersedes. Cells discovered before entry recording existed get their transition
point *learned*: a practice records the last spatially continuous old-scene measure of
every successful scene change (the emulator zeroes Mario's position for a few frames
while a scene loads, so discontinuous measures are ignored), shapes toward the running
mean, and persists it into the goal cell. Three lessons paid for live: a template whose progress stopped at the
last same-scene cell taught the body to loiter there; a template that paid the whole
starting progress on an episode's first step swamped the return normalizer; and a
ratchet that charged every step spent below the best progress produced timeout returns
of −100 to −320 against a +10 success. Shaping is now a plain potential difference
(progress now minus progress last step), so an episode's shaping is bounded by the ladder
length. A mock A/B (same archive and ladder, 2 seeds × 60k decisions) found the ratchet
and the potential difference within noise of each other (rung-1 rates 0.92/0.75 vs
0.83/0.50, easier rungs at 1.0 for both), so the bounded one stays. Verify a reward
program on synthetic transitions before trusting its curve. Reverse curriculum starts at
the rung nearest the goal and promotes when the last 16 episodes at the current rung
clear 0.7 success; 25% of episodes replay easier rungs, 15% probe the next harder one.
Every practice writes `practice.jsonl` (curve), `episodes.jsonl`, 8-frame clip strips
of recent successes and failures, and `body.pt`.

### 3.4 Coach — `coach.py`, `llm.py`
Any OpenAI-compatible endpoint with images. Today: Gemma-4-26B-A4B (Q4) on the second
4090 via llama-server, ~5 s per decision. Tools: `look`, `archive_summary`,
`show_cells`, `chain`, `explore`, `define_practice`, `run_practice`, `evaluate`, `play`,
`notebook_read/write`, `done`. Each turn: system prompt + notebook + last few tool
results (+ images from the latest) → reasoning → exactly one tool call. Transcript,
notebook, and skill library are plain files under `<run>/coach/`.

The coach is the only component that "knows" anything about games. A stronger model
drops in by changing `--llm-url`; an API model can be pointed at for a rare deep
review; a `MockLLM` scripts the loop for tests.

## 4. The learning loop

1. **Explore** (blind, fast): branch from archived cells, babble, mint firsts. Entering a
   new scene mints a `first_of_level` cell and an event the coach sees.
2. **Define**: the coach picks a goal cell (a new scene's first cell, a high place, a
   star), a ladder from its chain, and a program.
3. **Practice** (sighted): PPO from ladder starts; promote rung by rung to the root.
4. **Evaluate**: success rate from a rung, no learning, clips attached.
5. **Play**: chain skills from the root on all instances; where the chain breaks, the
   junction becomes the next practice (end states of skill A are starts for skill B).
6. **Distill** (next): merge practiced skills into one skill-conditioned body and run
   long body-alone episodes; the coach only intervenes on stalls.

The coach decides cadence, but the default is: explore until a new scene appears,
practice it to the root, play the chain, explore again from the new frontier.

## 5. Measured on this box (2× RTX 4090, 24 cores; 2026-09-01)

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

## 6. From SM64 to "any 3D game"

What stays fixed at every rung: pixels→pad body, PPO practice from starts, the archive,
coach-written programs, the notebook. What changes per game:

- **Adapter** (`*_env.py`): capture + input injection + reset/savestate tier + whatever
  measurement the game exposes. SM64: native port with savestates (tier A). Isaac Lab:
  sim state and resets (tier A, richest measurement — the Eureka regime). GTA-class:
  checkpoints and interiors as tier-B anchors, pixel/HUD detectors for measurement.
  Fortnite/COD private matches: no savestates (tier C) — the archive keys on place
  embeddings and "return" is a navigation skill; opponents come from league self-play
  against own checkpoints.
- **Cell key**: privileged position when available; a frozen visual embedding (DINOv2)
  otherwise. Same archive.
- **Coach prompts**: none game-specific. The coach reads the screen.

Scale is a database problem, not a weights problem: a 100 km² map is many cells and
many skills, and the skill library plus notebook are what make it tractable on fixed
compute.

## 7. Running it

```bash
python src/agent/run.py bench --envs 8                               # throughput
python src/agent/run.py explore --out runs/agent/<run> --minutes 10  # discovery
python src/agent/run.py practice --out runs/agent/<run> --goal-cell <id> --minutes 60
python src/agent/run.py coach --out runs/agent/<run> --hours 8       # the agent
python -m pytest tests/test_agent_mock.py tests/test_agent_coach.py  # ~6 min, mock gym
```
Coach model server (second 4090): see `src/agent/run.py coach --help` for the
llama-server line; health at `http://127.0.0.1:8090/health`.

**Verification bar** (unchanged in spirit from the README): body-alone, fresh-boot
evaluation. Report zeros. Watch clips before believing curves.

## 7.1 Evidence that the coach loop works (2026-09-02, Gemma-4-26B-A4B, unprompted)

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

## 8. Backlog, with the gain each is worth

- **Async frame readback in the native port** (ring of staging textures, map N frames
  late): sighted stepping from 360 to ~1000+ decisions/s. Requires a native rebuild.
- **Rich per-step measurement** (`OBS`: health, coins, floor height, Mario action id) as
  an opt-in for programs that need it.
- **Skill distillation and long-horizon play** with the coach as a supervisor at 0.1 Hz.
- **Visual cell keys** (DINOv2) for scenes without position telemetry.
- **A world model** as a sample-efficiency upgrade for practice, not as a foundation.
- **Daily deep review by an API-class model** on a token budget: reads the notebook,
  curves, and clips; writes lessons and a plan. The local coach executes.

## 9. What happened to the v3 code

Kept and reused: `src/sm64rl/` (native transport, telemetry, artifacts) and the certified
boot record `configs/boot/sm64_menu_v1.yaml`. Retired in place, not deleted:
`src/autodidact/*` and `scripts/core/*`. Their tests still run but are not the gate; the
gate is the mock-gym suite above plus live behaviour.
