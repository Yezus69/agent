# AUTODIDACT — build specification v3

**Audience: coding agents** (Claude Fable, GPT 5.6 Sol, and successors) implementing this system in this repo. The human owner does not write or review code. Therefore: nothing in this project is "done" by claim — **done means a listed command exits 0**. Every component below has an interface, a config, failure modes, and acceptance tests. Read §0 before writing any code.

Hardware: one Windows 10 box, **2× RTX 4090 (24 GB each)**, many CPU cores. Target game #1: SM64 via the repo's native instrumented port ([src/sm64rl](../src/sm64rl), [scripts/build_sm64_port.*](../scripts)).

---

## 0. How to use this document (rules for implementing agents)

1. **Contracts first.** `src/autodidact/contracts/` (§3) is implemented and frozen before anything else. After freezing, work packages (§7) have no shared mutable surface and can be built **by parallel subagents simultaneously**. Contract changes after the freeze are serialized: one agent owns the change, lands it with all dependent updates in one commit.
2. **Fan out.** The build plan (§7) is a dependency DAG sized so each work package fits one agent session. When your harness supports subagents/teams, assign one WP per agent and run every unblocked WP concurrently. Do not have two agents in one WP.
3. **Verify, don't claim.** Each WP's Definition of Done is its test command. Run it. Paste its output into the commit message. If a test is wrong, fix the test in a separate commit with justification — never weaken a test to pass it.
4. **Never touch the guardrails.** `ci_guards/` (§4.13) enforces the project invariants mechanically. Weakening, bypassing, or special-casing a guard to make something pass is the one unforgivable act in this repo. If a guard blocks you, the design is wrong or your code is — stop and record the conflict in the ledger.
5. **Boring tech.** SQLite, ZeroMQ, NumPy, PyTorch, OpenAI-compatible local server. No exotic dependencies without an ADR entry in `docs/adr/`.
6. **Commit as you go.** Small commits, imperative messages, tests green at every commit.

---

## 1. Mission and invariants

**Mission:** an agent that learns to play arbitrary complex 3D games at 10–20 Hz control, to human-like standard, trained in days-to-weeks on this box, from its own experience — starting with SM64 and generalizing rung by rung (§8) to open worlds, shooters (private matches only), and novel simulated environments (Isaac-Lab-class) where no pre-existing data about the world exists.

**Invariants** (mechanically enforced where possible; violations are project failures, not bugs):

- **I1 — Human Envelope (observation).** Every learning component observes only what a human player can: rendered frames and game audio. No RAM, no coordinates, no engine state, no debug channels — in the policy, the reward path, memory, or the judges. *Enforced by ci_guards G1/G2 (§4.13).* Save states, resets, speed control, and parallel instances are infrastructure (compute), not observation, and are allowed; nothing they know may leak into observations or rewards.
- **I2 — Self-Generated Data Rule (data).** All training data originates inside this system's own runtime — produced by *any* of its components — or from the generic pretraining already inside off-the-shelf models. **Internal teaching is allowed in every form**: the VLM may play directly, suggest actions, set curricula, and correct the policy; all of that is the system's own experience. What is banned is **external gameplay data**: human demonstration corpora, YouTube/Twitch gameplay, expert trajectories, behavior cloning of humans. (AlphaZero's rule: everything self-generated counts; nothing imported does.) *Enforced by provenance tags (§3.6) + guard G3.*
- **I3 — No hand-shaped stationary rewards.** Every reward channel is one of: (a) a **compiled pixel predicate** authored by the VLM and audited (§4.7); (b) a **VLM verdict** on an outcome clip; (c) a bounded, decaying intrinsic signal. Dense, stationary, hand-written reward arithmetic — the failure mode that killed the sm64rl stack (door oscillation was its optimum) — is unrepresentable: there is no code path for it. *Enforced by the reward registry (§4.7.4) + guard G4.*
- **I4 — Legibility.** Every objective exists as human-readable text + a checkable predicate; every unit of credit cites evidence; the ledger (§4.9.2) is the append-only court record. When behavior goes wrong, the cause must be readable in minutes.
- **I5 — Contracts over occupants.** Every model seat (VLM, encoders, world model) is bound by config (`configs/models.yaml`) and capability tests, never hard-coded. Better open models drop in with zero architecture change.
- **I6 — No hand-authored routes in product code.** Deterministic, game-specific action choreography (fixed stick/duration/button sequences through world space) may exist only inside fixture/bootstrap tooling, never in runtime pilots, adapters, or seeding paths. Runtime seed play must be pixel-conditioned VLM decisions through the generic macro contract. One narrow exception: *boot-to-playable* sequences (menus, file select, course entry) may be recorded as **declarative manifest data** — per-game, versioned, replayable — because a human also memorizes boot flow; nothing route-like may ever be used inside playable course space, where competence must be learned. Rationale: every hand-scripted route is a walkthrough fragment; at open-world scale that pattern is unpayable debt and it silently substitutes scripting for the learning the project exists to produce.
- **I7 — States are earned, never delivered.** Nothing in the training pipeline may depend on a game state that the system did not reach itself from power-on during normal operation. Bootstrap tooling must not manufacture reachability: no human, coding agent, or VLM may hand-deliver the agent to a place as a precondition of training, measurement, or certification. The frontier archive and all anchors are minted from **agent-reached states only** — the runtime notices and remembers firsts (auto-saving a slot and writing a ledger event when a scene gate first passes for a new area); it never fabricates them. Verification that needs in-game states waits for the agent to reach them, because reaching them *is the product*. (Declarative boot data through menus, per I6, remains the one exception — a human memorizes boot flow; nobody memorizes their way to competence.)

---

## 2. System overview

### 2.1 Processes and GPU placement

| Process | Runs on | Always on? | Role |
|---|---|---|---|
| `P-DEVICE` ×N (N≈12) | CPU | during collection | SM64 instances: offscreen render, pad in, framebuffer+audio out, save states, speed control |
| `P-ACT` | **cuda:0** | during collection | batched act service: CNN encoder → RSSM step → actor head, for all N envs |
| `P-LEARN` | **cuda:0** | always | world model + actor-critic training; async DINO feature stamping of new replay |
| `P-CULTURE` | **cuda:1** | always (day) | local OpenAI-compatible VLM server (8B-class, quantized): Director roles §4.6 |
| `P-AUDIT` | **cuda:1** (night) | nightly window | 27–32B-class quantized Teacher: audits, RM labels, curriculum, checker validation |
| `P-ORCH` | CPU | always | supervisor: schedules everything, owns the ledger, evaluates tripwires (§4.11) |
| `P-EVAL` | either, scheduled | nightly + on demand | frozen-policy eval suite, dashboards (§4.12) |

Entry point for the whole system: `python -m autodidact.orchestrator.run --config configs/runs/sm64_m1.yaml`.

### 2.2 Dataflow (one line each)

Frames+audio → `P-ACT` (cheap CNN, ~2 ms) → latent → actor → pad actions → game. Full-rate experience → replay shards (§4.3) → `P-LEARN` trains world model (targets: DINOv2 features, compiled-predicate returns, continue) and actor-critic in imagination. Screenshots/clips → `P-CULTURE` → goals, verdicts, menu piloting, seed play, compiled checkers. Everything auditable → ledger (SQLite). Nightly → `P-AUDIT` re-judges, refreshes labels, adjusts curriculum. Place graph + skill library grow continuously and feed goal proposal and navigation.

### 2.3 Data stores

| Store | Tech | Contents |
|---|---|---|
| Replay | mmap shards on NVMe | uint8 frames (160×90 act-res + 640×360 keyframes), audio, actions, per-step predicate returns, episode meta; async-stamped DINO features |
| Ledger | SQLite (WAL) | goals, verdicts+evidence, alarms, audits, seed sessions, config hashes, runtime-earned anchors — append-only |
| Place graph | SQLite + npy embeddings | nodes, edges, traversal stats, thumbnails |
| Skill library | SQLite | skill records + success statistics |
| Checkers | git-versioned Python files | compiled pixel predicates per game (§4.7.2) |

---

## 3. Data contracts (`src/autodidact/contracts/`)

Pydantic models + JSON-schema exports. **This module imports nothing from the rest of the project.** Illustrative shapes (authoritative versions live in code):

**3.1 Observation** — the *only* observation type in the system (guard G1 checks this):
```json
{"frame_u8": "[90,160,3] uint8", "frame_hi_u8": "[360,640,3] uint8 (keyframes only)",
 "audio_i16": "[N] int16 @ 16 kHz (optional per adapter)", "t_game_ms": "int"}
```

**3.2 Action** — universal pad ABI: `{stick: [f32 x, f32 y], buttons: u16 bitmask, chunk_len: int}`.

**3.3 GoalSpec**
```json
{"goal_id": "g_...", "text": "Collect the star on top of the mountain",
 "predicate": {"checker_id": "sm64/star_count_delta@v3", "params": {"delta": 1}},
 "difficulty_est": 0.45, "proposer": "director|auditor|frontier",
 "context": {"place_node": "n_0412", "save_slot": "s_17|null"},
 "verify": {"clip_pre_s": 3, "clip_post_s": 5, "vlm_spotcheck_p": 0.1}}
```

*Pending serialized contract change (land at the start of the next session,
one owner, all dependents in one commit):* GoalSpec gains optional
`rationale` (one sentence: why this goal now) and `parent_objective` (the
longer-horizon objective it serves, e.g. "collect stars → beat the game").
Purpose: the ledger then records the full short-term-serves-long-term
decomposition chain (I4), so when the *decomposition itself* is wrong it is
readable as text instead of inferred from behavior.

**3.4 Verdict** — `{goal_id, episode_id, result: "achieved|failed|undecided", confidence, source: "checker|vlm|auditor", evidence: [{t_ms, note}], flips: int}`.

**3.5 SkillRecord / PlaceNode / Edge** — skill: `{skill_id, name, goal_embedding: f32[256], context_sig, n, n_success, dur_ms_p50}`; place node: `{node_id, embedding f32[384], thumb_ref, name, visits}`; edge: `{src, dst, n, n_success, dur_ms_p50}`.

**3.6 EpisodeMeta (provenance — guard G3 reads this):** `{episode_id, source: "actor|director_seed|hint_biased|eval", config_hash, adapter, speed_x, save_slot_origin}`. Replay ingest **rejects** any shard without provenance; `source` values outside this enum fail CI.

**3.7 Alarm** — `{alarm_id, tripwire, severity, detail, action_taken: "pause_channel|halt_training|notify"}`.

**3.8 PredicateReturn** — the sandbox wire result for a compiled checker:
`{step_returns: [finite f32-compatible values, one per input frame], result:
"achieved|failed|undecided", confidence, evidence: [{frame_index, note}]}`.
Checker evidence is frame-indexed because the subprocess receives pixels, not
episode metadata; the parent judge maps it to `t_game_ms` when constructing a
Verdict. The runtime rejects return-length mismatches and out-of-range evidence.
Evidence is bounded to 256 notes of at most 512 characters each, and the
worker preflights its encoded result before writing to the parent process.

---

## 4. Component specifications

### 4.1 Game Device Layer (`device/`)

**Interface (all adapters):** `read() -> Observation`, `write(Action)`, `reset(tier, slot=None)`, `set_speed(x)`, `save_state() -> slot` (Tier A only), `caps() -> manifest`.

**SM64 adapter (`device/sm64/`)** wraps the existing native port. Requirements:
- Offscreen framebuffer read at 640×360 (a framebuffer *is* pixels — I1-legal), downsampled 160×90 for the act path; audio tap if the port exposes the mixer (optional; enables audio predicates like the star-jingle).
- **Strip every RAM-derived observable** from the old env. RAM stays reachable *only* by `reset/save_state/set_speed` plumbing inside this module; guard G2 fails the build if any other module imports it.
- Speed control: headless multi-instance target ≥4× real time each with 12 instances on this CPU (autoscaled down if `P-ACT` p99 breaches budget, §4.5).
- **Failure modes:** instance crash → orchestrator restarts it and marks the episode `aborted` (never silently spliced). Desync between frame and `t_game_ms` → episode dropped, alarm raised.
- **Tests `test_device_sm64.py`:** boot 12 instances 10 min, zero crashes; observation dict exactly matches contract 3.1 (no extra keys — this is a guard-level test); save/restore roundtrip is pixel-identical within 2 frames; measured speed ≥4× per instance.

### 4.2 Perception (`substrate/`) — cheap input, semantic targets

Two encoders with different jobs (this split is load-bearing):
- **Act-path encoder (input):** trainable CNN, ~15M params, 160×90×3(×frame-stack 4) → 512-d, **≤3 ms batched** on cuda:0. This is what the world model and actor consume online.
- **Semantic substrate (target):** frozen DINOv2-B-class encoder. **Never on the act path.** Runs asynchronously at replay-ingest ("feature stamping"), producing 768-d targets per stored step. The world model is trained to *predict these features* (§5.1) — semantics flow into the latent without paying encoder latency at act time. Also provides place-graph embeddings from 640×360 keyframes.
- **Audio encoder:** small conv on log-mel, 64-d, concatenated to act-path input where the adapter provides audio.
- **Tests:** latency benchmark (batch 12 ≤3 ms p99); stamping throughput ≥5k frames/s on cuda:0 at low priority; place-embedding sanity (same-location frames cosine > different-location, on a scripted probe set).

### 4.3 Replay & retention (`worldmodel/replay.py`)

Shards of 1,024 steps, mmap-read, written by collectors, stamped by `P-LEARN`. Collection capacity (~80M frames/day) exceeds training need, so retention is explicit:
- **Keep always:** episodes with any verdict, seed sessions, frontier-archive episodes, eval episodes.
- **Downsample:** uneventful locomotion (keep 1 in K, K adaptive to keep ≤200 GB rolling).
- **Never delete:** anything cited as evidence in the ledger.
- Sampling for training: uniform + priority boost for recent, verified, and high-TD shards.
- **Tests:** crash-safe writes (kill -9 during write leaves no corrupt shard); provenance rejection; retention respects the never-delete rule.

### 4.4 World model (`worldmodel/`)

RSSM (DreamerV3-style; port the torch reference from a vendored copy under `extern/`, ADR-001) sized ~150–250M:
- **Inputs:** act-path CNN embedding + audio + previous action. **Heads:** DINO-feature prediction (cosine+MSE, symlog), reward (per registered channel, §4.7.4), continue, and a small decoder to 160×90 pixels *for audit/visualization only* (guard G4 forbids its use in any reward).
- **Training:** bs 16 × seq 64, bf16, AdamW 1e-4, KL-balance/free-bits per DreamerV3 defaults; runs continuously on cuda:0. **Acceptance benchmark:** ≥2.5 grad-steps/s co-resident with `P-ACT` at collection load (test measures it).
- **Retrieval augmentation (M4, staged post-M1):** cross-attention over K=8 retrieved memory entries (place/ledger embeddings). Behind a config flag; excluded from the M1 critical path.
- **Tests:** open-loop video prediction on held-out shards beats action-conditioned nearest-neighbor baseline; reward-head AUC ≥0.95 against compiled-checker ground truth on held-out verified episodes.

### 4.5 Actor-critic (`actor/`)

Goal-conditioned actor (~10M) + twohot critic on the latent, trained in imagination (horizon 15, λ-returns, entropy reg), emitting action chunks of 4 (20 Hz control, 5 Hz inference per env).
- **Goal token:** `[skill_embedding 64 | egocentric params 16 | style 8 | text-encoder 256]`, produced by the goal engine; text slot from a frozen small sentence encoder.
- **Extra objective — self-imitation (I2-legal, teacher-un-banned):** the current admission path performs supervised regression toward the Director's durable S1 seed successes (verdict=achieved only), with weight annealed as RL return matches their replay-registered returns. This is how seed play (§4.8.3) becomes fast policy without external data. Generic actor-success admission is not implemented and must gain an equivalent durable receipt/replay boundary before use.
- **`P-ACT` service:** batches all envs on a 12–25 ms window; **p99 act latency <35 ms** (test-enforced); orchestrator autoscales emulator speed to hold this.
- **Tests:** latency; imagination-training smoke (loss decreases on fixed replay); goal-conditioning probe (two goals from same state produce measurably different action distributions).

### 4.6 Culture services (`culture/`) — the VLM at work

One local OpenAI-compatible server on cuda:1 (default llama.cpp server, GGUF Q4, 8B-class VLM pinned in `configs/models.yaml`; WSL2+vLLM alternative if throughput fails the benchmark: ≥40 tok/s decode, image prefill ≤1.5 s). Roles (same model, different prompt suites in `culture/prompts/`):

1. **Menu Pilot:** drives *novel* menus/dialogs via the pad interface using macro actions — the generic capability for screens no boot record covers yet. On SM64, boot→in-game is handled by the declarative boot record (I6); course access is via agent-earned anchors (I7). The pilot is never a dependency of training, certification, or any DoD.
2. **Seed Player (§4.8.3):** plays the actual game slowly but sensibly.
3. **Goal Proposer:** emits GoalSpecs (frontier-banded difficulty).
4. **Clip Judge:** verdicts on outcome clips where no compiled checker applies, and spot-checks compiled checkers (`verify.vlm_spotcheck_p`).
5. **Checker Author:** writes compiled predicates (§4.7.2).
6. **Namer:** names skills and places from replay clips.
- **Cadence (dual-process contract):** the Director runs **continuously, concurrently, and asynchronously** — like cortex over spinal control, both systems always on, neither waiting for the other. It streams revisions to a standing modulation vector (goal token, style, hints) that the actor consumes at every action chunk, and receives interrupts from below (stuck, death, new screen). Target on this box: ~0.5–2 revisions/s for short judgments, plus event-driven deep looks. The one invariant is dependency, not presence: **the act path never blocks on the LLM.** As hardware improves, the cadence dial turns up with zero architectural change.
- **Failure modes:** server down → orchestrator pauses goal-dependent flows, collection continues on standing goals (never blocks `P-ACT`); malformed JSON → schema-validated retry ×3 → alarm.
- **Tests:** capability suite per model pin — HUD reading ≥95% on the zero-skill fixture (known-zero frames + structural differential cases, §7.1), GoalSpec schema validity ≥98% over 100 proposals. Menu or course traversal is never a capability requirement (I6/I7: no "VLM plays the game" in any inner loop; boot flows are declarative data).

### 4.7 The judge stack — predicate compilation (this is the reward system)

**4.7.1 Principle.** The VLM is smart but slow; reward must be fast and cheap. So culture **compiles** its judgment into code: small audited pixel-checkers run at frame rate; the VLM handles only novel/ambiguous cases and audits. (Pattern: slow intelligence compiles fast competence.) Checkers are **receipts for credit, never eyes for play**: credit assignment needs determinism (same frame → same verdict, forever, for audits) at hundreds of reads/second across instances, which no VLM provides — but nothing about *playing* depends on a checker; the Seed Player and Director read raw frames, and a checker gating play is a bug.

**4.7.2 Compiled checkers** (`culture/checkers/sm64/*.py`): pure functions `(frame_seq | crop_seq) -> PredicateReturn`, authored by the Checker Author via code-gen, e.g. `star_count_delta` (OCR on the HUD star digits), `health_pie_delta`, `entered_painting` (transition template), `star_jingle` (audio, if tapped). Constraints: whitelist imports (numpy, cv2), no I/O, no randomness; executed in a sandboxed subprocess; **versioned in git**.
**Validation loop:** Author writes checker → Auditor validates against N≥50 labeled clips (labels from VLM ensemble + human-free cross-checks like temporal consistency) → only then registered. Runtime drift alarm: spot-check disagreement (checker vs Clip Judge) >5% → checker suspended, alarm raised.

**4.7.3 Verdict flow.** Checker verdicts are instant and dense enough for RL (per-step returns for registered channels). VLM clip verdicts cover the rest, sparse. Auditor re-judges samples + all high-credit episodes nightly. Flip-unstable verdicts are excluded from training.

**4.7.4 Reward registry.** The *only* way any reward reaches the learner: `reward_registry.register(channel, source ∈ {checker_id, vlm_verdict, intrinsic}, cap, decay)`. Guard G4: any reward tensor entering `P-LEARN` must trace to a registry entry; the pixel-decoder and hand-written arithmetic are not registrable.

**4.7.5 Intrinsic channel.** World-model ensemble disagreement **computed in DINO feature space, never pixel space** — semantic features barely move on water/particle shimmer, so the classic noisy-TV attractors (the moat, the waterfall) present a far smaller surface than pixel-curiosity. Scale is a **controller, not a constant**: the channel rides the learner's return normalization, and a regulator holds its share of total advantage to a schedule (~50% of drive at hour zero, decaying toward ~10% as extrinsic verdicts come online) — the same pattern as entropy-coefficient auto-tuning. Per-place novelty budgets and Director salience gating stay. Observability is mandatory: dashboard panels for intrinsic share, per-place novelty spend, and frontier growth; tripwires at both pathologies (share stuck >80% after the early hours = wandering; share <5% before castle entry = no drive).

### 4.8 Goal engine & curricula (`selfplay/`)

**4.8.1 Proposer loop.** Director proposes goals in the frontier band (est. success 30–70%, from skill stats); the archive tracks reached states; achieved goals crystallize into skills.

**4.8.2 Frontier archive.** Keyed by place node + embedding. Tier A: return via save state. Tier B/C: return via navigation goal.

**4.8.3 Seeding — internal teaching, used aggressively (I2-legal).** Three modes, all provenance-tagged:
- **S1 Direct seed play:** the Seed Player plays via macro actions (e.g. `{stick:(0,1), hold_ms:1500}`, `press A`). It *knows SM64 from pretraining* — controls, objectives, level layouts. Its play is slow and imperfect; it does not need to be good, only informative. Seed sessions run on 2–4 dedicated instances continuously during early training and on demand when the policy stalls (stuck tripwire). **Reasoning protocol (mandatory):** seed decisions are two-phase — the model reasons freely first (unconstrained tokens: what changed, what failed, what next), then emits the schema-constrained macro; never force a reasoning model straight into JSON (schema-constrained decoding suppresses exactly the deliberation being paid for — this, plus missing scene-change feedback, was the real cause of early "VLM navigates poorly" results, not model capability). Every decision receives outcome feedback (what its last macro did, whether the scene changed) and scene-change interrupts. Seed-play progress is a measured dashboard quantity, never an assumption in either direction.
- **S2 Hint-biased exploration:** proposer attaches control hints compiled to a macro library; the actor's exploration ε-mixes toward hinted macros near the relevant context.
- **S3 Reverse curriculum from save states:** for a hard goal, orchestrator generates starts progressively farther from success (last-3-seconds first). This is the single biggest wall-clock lever on Tier A games.
- The student exceeds the teacher because RL against verified outcomes continues past seed-play skill, and self-imitation only ever imitates *verified successes* — whoever produced them.
- **Tests:** S1 seed sessions run from the boot record and, once minted, from agent-earned anchor slots; provenance-tagged; verified successes enter self-imitation — no reliability requirement on VLM play itself (opportunistic accelerator, never a dependency); S3 generates a monotone start-distance ladder from an agent-earned anchor.

Tier-A entries are admitted only through a journaled capture intent on an
active, device-bound reachability lineage. Reconciliation trusts only the
intent's exact managed destination and requires completed-intent,
frontier-entry, artifact, and ledger agreement before restore.

S2 provenance is declared before an episode: any positive hint-mixing epsilon
tags the whole episode `hint_biased`, even if no hint draw wins. Skill and S1
self-imitation credit require independently reopened, hash-chain-verified
ledger receipts. S1 binds durable goal → seed-session → verdict ordering,
exact episode/goal identity, `director_seed` provenance, `achieved`, and
`flips == 0`. S3 requires a completed Tier-A root, an active one-use lineage
bound to the exact capture device, and curriculum-issued reset capabilities.
At consumption, S3 revalidates the durable goal/verdict chain and applies a
start only through its issuing device generation while an active reset episode
still descends from the exact earned root. Reset references remain owner-private;
only the issuing curriculum resolves one after those checks pass.

### 4.9 Memory (`memory/`)

- **4.9.1 Place graph:** nodes from DINO keyframe embeddings (similarity + temporal continuity clustering, loop closure at cosine ≥ τ); edges with traversal stats; navigation = Dijkstra on empirical costs → waypoint goal tokens. Tests: on a scripted castle-grounds tour, graph recovers ≥90% of revisits as loop closures, zero false merges across courses.
- **4.9.2 Ledger:** SQLite append-only; every goal, verdict, alarm, audit, seed session, config hash, and runtime-earned anchor. The dashboard renders it; humans read *it*, not the code.
- **4.9.3 Skill library:** records per §3.5, updated by the goal engine; feeds proposer difficulty estimates and §4.4's level-2 skill-outcome models (post-M1).

### 4.10 Dream-legible bridge (`culture/bridge/`) — staged, post-M1

Projection φ: latent rollouts → VLM soft tokens; enables goal grounding and VLM judgment of imagined rollouts without pixel decoding. Gated by experiment E5 (§8): ≥85% verdict agreement latent-vs-decoded on held-out clips, else the system permanently falls back to decoded-clip judging. Bridge credit is imagination-only and registry-capped. **Not on the M1 critical path.**

### 4.11 Orchestrator (`orchestrator/`)

Owns the run lifecycle: process supervision (restart with backoff, escalate to alarm after 3 fails), the **day cycle** (collect/train continuously; hourly: skill-stat + place-graph consolidation; nightly window: pause Director → run Auditor jobs → refresh RM labels → curriculum update → eval suite → resume), GPU placement, emulator speed autoscaling, and **tripwires**:

| Tripwire | Condition | Action |
|---|---|---|
| Judge drift | checker-vs-VLM spot disagreement >5% | suspend checker channel |
| Audit drift | Auditor-vs-Director disagreement >10% | pause affected goal family |
| Reward spike | any channel's return rate >5× its 24h median | pause channel, snapshot evidence |
| Stuck | no new frontier nodes for 6h | trigger S1 seed sessions on the stall region |
| Discovery stall | next milestone area (castle, then first course) not entered within 4 h wall clock of a fresh run | alarm; diagnose seeding (S1 health, S2 hint quality) — never wait it out |
| Latency | `P-ACT` p99 >35 ms | reduce emulator speed, alarm if persistent |
| Collapse | actor entropy < floor or self-imitation loss ↑ while RL return flat | halt training, keep collecting, alarm |

Every escalated tripwire writes an Alarm to the ledger before its alarmed
action. Latency protection reduces emulator speed on the first breach and
escalates to an Alarm only after configured persistence. **Agents: tripwires
may be tuned via config with an ADR note — never removed.** Initial threshold
and delivery semantics are recorded in
[`ADR-002`](adr/ADR-002-orchestrator-safety-thresholds.md).

The controller stages each content-digested exact evaluation in its own
FULL-synchronous SQLite transition store before calling the ledger or
safeguards. Only a successful atomic state commit clears it, so controller
construction replays rather than loses an ambiguous halt, pause, suspension,
or speed reduction. An OS-held lease admits one live controller per store, and
fresh telemetry is evaluated after an in-process recovery rather than dropped.
The sink contract is therefore explicitly idempotent.

Day-cycle retries are bounded by `day_cycle.retry_interval_seconds`. Hourly
recovery retries only failed jobs; nightly recovery resumes at the first
incomplete job. A failed Director resume safety-latches the scheduler so no
other scheduled callback runs until resume succeeds. Scheduler recovery state
is currently process-local, and "nightly" is a monotonic interval rather than a
selected wall-clock window. Supervision and tripwire alarms include a
caller-issued `incident_namespace` unique to one process lifetime; the future
concrete runtime must durably allocate that identity.

### 4.12 Eval & dashboards (`evalx/`)

- Nightly frozen-policy eval: fixed seed set — boot→star-1 time, star count reachable, goal-success by family, place-graph coverage, verdict-agreement metrics, latency, entropy. History in SQLite.
- `python -m autodidact.evalx.report` renders a single-file HTML dashboard (charts + alarm feed + ledger digest) — this is the owner's window into the project; it must be readable by a non-programmer.
- Smoke suite `python -m autodidact.evalx.smoke`: boots everything, 10 minutes, asserts data flowing end-to-end. This is the integration gate for every WP merge.

### 4.13 CI guards (`ci_guards/`) — mechanical invariants

- **G1 Observation purity:** contract test — the Observation type admits only the fields in §3.1; any adapter emitting more fails.
- **G2 Privileged-access isolation:** static import-graph check — emulator-internal APIs importable only within `device/*`; symbol blacklist (memory read fns) elsewhere.
- **G3 Provenance:** replay ingest rejects untagged shards; `source` enum fixed; no dataset-download code paths anywhere (dependency and code scan).
- **G4 Reward registry:** all reward tensors trace to registered channels; decoder outputs and unregistered arithmetic cannot enter the learner.
- **G5 Test integrity:** acceptance thresholds in tests match `configs/acceptance.yaml` (single source of truth; silent threshold edits are diffs, not test edits).
- Run: `python -m ci_guards.check` — wired as pre-merge requirement for every WP.

---

## 5. Learning spec (consolidated)

1. **World model** (continuous): DINO-feature prediction + registered-reward heads + continue; DreamerV3 defaults unless ADR'd.
2. **Actor-critic** (continuous, imagination): λ-returns over registered rewards; entropy floor; chunk-4 actions.
3. **Self-imitation** (continuous): regression toward durably verified S1 Director-seed episodes, weight `w = w0 · clip(1 − RL_return/SI_return, 0, 1)` using immutable replay-registered `SI_return` values. Generic actor-success admission remains intentionally unavailable until it has equivalent durable evidence.
4. **RM ensemble** (nightly): 3 heads on verdict-labeled clips, LCB used for imagination ranking only.
5. **Exploration:** intrinsic channel (§4.7.5) + S2 hint bias + S3 reverse curriculum + frontier archive returns.
6. **Cadence:** hourly consolidation; nightly audit/eval; weekly rung review (human-readable summary auto-written to ledger + dashboard).

## 6. A day in the life (integration narrative)

**Target integration narrative; this is not current executable behavior while
the concrete factory and certified boot artifact are absent.**

**Boot:** orchestrator starts stores → device instances → `P-ACT`/`P-LEARN` → culture server → every instance replays the certified declarative boot record to a controllable scene; instances with assigned agent-earned anchors reset to them → standing goals loaded from ledger. **Minute 1–60 (fresh run):** S1 seed sessions on 2–4 instances (Director plays toward the castle and first star, slowly); remaining instances on actor collection with intrinsic reward and S2-biased exploration; the Director streams goal/hint revisions continuously (§4.6 cadence); replay filling; world model training from the first shard. **Hour 1–4:** the castle-entry tripwire is armed — some instance (seed or actor) enters the castle and then a course; each first scene-gate pass **auto-mints an anchor + ledger event**; the zero-skill fixture completes from those states and the WP-04 live measurement runs; first compiled checkers validated (star OCR, health pie); S3 ladders spawn from the new anchors; self-imitation pulls the actor onto verified seed successes at 20 Hz smoothness the Seed Player never had. **Night 1:** Auditor re-judges the day's verdicts, validates/rejects checkers, refreshes curriculum; eval suite writes the first dashboard. **Day 2–3:** frontier goals climb the mountain; reverse-curriculum closes the King Bob-omb grab-throw; first uninstructed boot→star-1 eval passes → M1.

---

## 7. Build plan — work-package DAG for parallel agents

**Freeze order:** WP-00 first, alone. Start each later package only after its
listed dependencies are green; integration remains serialized. The current G4
boundary makes WP-10 a prerequisite for any learner with reward heads.

| WP | Module | Depends on | Definition of Done (test command) |
|---|---|---|---|
| **00** | `contracts/` + `configs/acceptance.yaml` + repo scaffold | — | `python -m pytest tests/test_contracts.py`; schema exports committed |
| **01** | `device/` + SM64 adapter | 00 | `python -m pytest tests/test_device_sm64.py` (12-instance soak, contract purity, speed ≥4×) |
| **02** | `substrate/` | 00,03 | `python -m pytest tests/test_substrate.py` (latency, stamping, place-probe) |
| **03** | `worldmodel/replay.py` | 00 | `python -m pytest tests/test_replay.py` (crash-safety, provenance, retention) |
| **04** | `culture/` server + prompts + Menu Pilot + Seed Player | 00,01 | `python -m pytest tests/test_culture.py` (capability suite §4.6; live-play cases are stub-gated) |
| **05** | `memory/` (ledger, place graph, skills) | 00 | `python -m pytest tests/test_memory.py` |
| **06** | `ci_guards/` | 00 | `python -m ci_guards.check` green on scaffold; red-team fixtures caught |
| **07** | `evalx/` smoke + dashboard skeleton | 00 | `python -m pytest tests/test_evalx.py` |
| **08** | `worldmodel/` (RSSM + heads) | 00,02,03,10 | `python -m pytest tests/test_worldmodel.py` (throughput ≥2.5 it/s, pred quality on fixture shards) |
| **09** | `actor/` + `P-ACT` service | 00,02,08 | `python -m pytest tests/test_actor.py` (p99 <35 ms, imagination smoke, goal probe) |
| **10** | `culture/checkers` pipeline + reward registry + judge flow | 00,04,05,06 | `python -m pytest tests/test_judges.py` (author→validate→register loop on fixture clips; G4 integration) |
| **11** | `selfplay/` (proposer, archive, anchors, S1–S3) | 00,04,05,10 | `python -m pytest tests/test_selfplay.py` (anchor-based S1 provenance §4.8.3, S3 ladder) |
| **12** | `orchestrator/` (integration) | all above | `python -m autodidact.evalx.smoke --duration-seconds 600` green; 1-h soak zero crashes |

After WP-00, run every package whose listed dependencies are satisfied in
parallel. On the present graph, WP-10 lands before reward-bearing WP-08;
WP-08 and WP-11 can then proceed together, followed by WP-09. WP-12 is one
agent integrating. Post-M1 packages (retrieval augmentation, skill-outcome
models, bridge/E5, rung-1 adapter) get ADRs + WPs when scheduled.

### 7.1 Status (2026-08-30, verified live on this box — single source of truth; history lives in this file's git log)

**Done and accepted:** WP-00, 01, 02, 03, 05, 06, 07, 08, 09, 10 — including
the 12-instance native soak (6/6 in 10:03, zero crashes, ≥4× speed,
save/restore within 2 frames), GPU substrate acceptance (18/18), world-model
gradient throughput (≥2.5 steps/s at batch 16×seq 64 on a name-selected RTX
4090), and P-ACT batch-12 p99 latency (<35 ms). WP-04's code is complete and
its hardware-free suite is green: durable anchor save/restore across device
lifetimes, 2-of-3 pixel scene gate, deterministic HUD OCR, the schema-v3
zero-skill fixture generator, and request-size-bounded transport.

**WP-04 live certification is a during-training measurement, never a gate
(I7).** It runs when early training has produced the needed states. The
checked-in `sm64_menu_v1` boot record is now certified from live pixel evidence
and binds its executable behavior, device manifest, terminal verifier, and
baseline-plus-every-action evidence. Its authority ends at the controllable
castle-grounds scene. Course-entry and babble-pair frames are captured at the
agent's own first course entry, whose state the runtime auto-mints as the first
anchor. Nothing schedules a human, coding agent, or VLM to produce those
playable-course states - the training loop does. This is application-managed
semantic evidence, not PKI or hardware attestation.

**WP-11 is done and accepted:** its hardware-free DoD is green, including
archive-owned reachability provenance, bounded S1/S2 seeding, verified-success
handoff, and agent-earned S3 ladders.

**WP-12's concrete runtime is implemented and its pre-live gate is accepted.**
The real `RuntimeFactory` owns the certified 12-device fleet, batched P-ACT,
concurrent P-LEARN, replay ingest plus feature stamping, S1/S2/S3 and generic
actor-success self-imitation, the continuous Director, crash-durable wall-clock
day cycle, all seven tripwires, and durable dashboard/evidence production.
Run generations and the four-hour discovery clock are opened at power-on;
agent-reached anchor/scene receipts reconcile without allowing historical
anchors to satisfy a fresh run. On 2026-08-30 the authoritative pre-live gate
completed with **694 passed, 11 skipped** from `python -m pytest tests/` and
**G1-G5, zero violations** from `python -m ci_guards.check`.

**First live M0 attempt (2026-08-31): the training loop ran, and the ledger
proves it.** The 600-second live interval completed with zero crashes:
25,985 observations / 25,975 actions / 20,769 replay steps / 15 learner
updates; healthy actor entropy. The run's hash-chained ledger recorded
**57 agent-earned anchors** (provenance `hint_bias`/actor episodes;
`save_slot_origin: null` on firsts, later anchors chained from earlier
agent-earned ones — I7 intact end to end), 131 seed sessions, 36 goals,
100 verdicts, 1,107 audits, 29 alarms. M0 was held **honestly red on one
defect**: ordered shutdown raised `RuntimeShutdownError` (actor-success
admission thread exceeded its 180 s stop bound). That repair landed as commit
96fb3a9, and on 2026-08-31 the exact M0 gate was rerun clean: **M0 is GREEN**
— `smoke passed in 627.0s` with 24,785 observations / 24,784 actions / 17,269
replay steps / 17 learner updates / 65 ledger events, ordered shutdown within
bounds, zero orphan processes after teardown.

**First M0.5 soak attempt (2026-08-31): not passed — and the legibility
machinery earned its keep.** ~5 h up per session generation; collection and
exploration healthy (684k observations at ~38 obs/s, **155 agent-earned
anchors**, 198 achieved verdicts, I7 intact) — but **the learner made only 93
gradient updates in 5 h** (design target ~2.5/s) and actor entropy never moved
(12.6 ≈ random policy). Three interacting defects, all evidenced in the run's
own ledger/flow samples, define **Session C3**:

1. **Learner starvation under co-residency (primary).** P-ACT p99 pinned at
   ~350 ms (14 latency alarms, 10× the 35 ms budget) while P-LEARN was starved
   to ~1 update/2 h — both sides of the cuda:0 contention losing. Fix the
   GPU/process scheduling (stream priorities, batching cadence, stamping
   placement, emulator speed autoscale actually engaging); acceptance = a
   sustained learner rate near the ≥2.5 steps/s benchmark *under full live
   co-residency*, with P-ACT p99 back under budget.
2. **Collapse tripwire miscalibrated for cold start.** Fired 4× on
   `self_imitation_loss_increasing AND rl_return_flat` with entropy healthy at
   4× the floor — a conjunction that is *inevitably* true before learning
   exists, so it halted the tiny amount of learning that was happening. Add a
   cold-start grace (no collapse verdict before N learner updates) and require
   the entropy signal, via config + ADR note per §4.11 (tuned, never removed).
3. **Castle goal family paused by audit drift → discovery stalled.** 14
   audit-drift alarms paused the `sm64.castle` goal family, after which the
   proposer degenerated to one generic explore-template goal ×61 and the
   castle was never entered (2 discovery-stall alarms). Investigate the
   Director-vs-Auditor disagreement on castle goals (an E2 signal), add an
   unpause/retry path for paused families, and enforce proposer goal
   diversity.

M0.5 reruns after C3. The first soak's evidence is archived under
`runs/archive-soak1-2026-08-31/`.

**Session C3 (2026-08-31, implemented and verified live by the reviewing
agent — commits c5171aa..86ed554):** all three defined fixes landed, plus
three more that live iteration surfaced: the reward-spike tripwire suspended
the sole reward channel at minute 16 off a minutes-old "24h median"
(baseline now requires a 1 h span, and a suspended channel yields no credit
instead of a terminal learner error — the epistemic ensemble keeps
learning); the Director cadence watchdog killed a run over a 0.3% target
miss (failure floor now 0.2 Hz, decoupled from the 0.5–2 Hz display band);
and py-spy on the live learner found the update loop spending ~19.6 s/update
re-SHA-256-hashing every sampled shard under the store's exclusive lock,
twice (digest verification is now cached per unchanged file identity;
tamper detection preserved and test-proven). Measured across the fix
sequence: learner 93 updates/5 h → ~0.12/s and climbing; stamping 2.5% →
80%+ pace; act p99 350 ms → ~140–165 ms (still over the 35 ms budget —
under autoscale, stable). **Known remaining optimizations, deliberately not
taken mid-soak (Session D scope):** replay-store exclusive-lock contention
(writers hold it across fsyncs; learner queues behind 12 collectors —
py-spy evidence in git history), manifest parse caching, act-service p99
to budget, and wiring the FrontierGoalEngine Director-proposal loop into
the live runtime.

**Environment facts:** torch 2.13+cu126. **GPUs by PCI order: 0 = RTX 2080 Ti
(11 GB), 1–2 = RTX 4090** — never trust bare `cuda:0`; select devices by name.
llama-server launch (`--jinja` is mandatory) and the I7-compliant live artifact
handoff are documented in `src/autodidact/culture/README.md`.

### 7.2 Session plan

Sessions A, B, and B2 are complete (WP-04 chain, WP-08/09); their
post-mortems — including the cancelled WP-04b bootstrap inversion that
produced I7 — live in git history, not here.

- **Session C (in progress) — close the loop: WP-12 + M0 + M0.5.** WP-11 is
  accepted. The remaining work is the real device/collection/learner/culture
  `RuntimeFactory`, durable boot certification from live pixel evidence, then
  the M0 smoke/soak and M0.5 live acceptance. Training starts
  from power-on via the declarative boot record with **intrinsic and seeding
  concurrent from minute one**: S1 seed instances, S2 hint bias, and the
  bounded decaying intrinsic channel in parallel; verified seed successes
  feed self-imitation immediately. The Director runs continuously per the
  §4.6 cadence contract. First scene-gate pass on a new area auto-mints an
  anchor + ledger event; the WP-04 live measurement runs on those
  agent-earned states. Exit = **M0.5** (§8).
- **Session D — M1.** The ≤72 h first-star run, watched via the evalx
  dashboard and tripwires.

---

## 8. Milestones (2×4090 wall-clock targets)

| # | Milestone | Target | Acceptance (command-verifiable) |
|---|---|---|---|
| **M0** | Integration smoke | Session C | smoke 10-min green; 1-h soak; dashboard renders |
| **M0.5** | Training live from power-on — zero hand-delivered states (I7) | Session C exit | ≥6 h orchestrator soak with concurrent collection + gradient steps; ledger shows only agent-reached anchors; guards green |
| **E2** | Judge reliability (continuous from M0.5, on agent and seed clips) | during M0.5 | checker+VLM verdicts vs blinded VLM-ensemble relabel: ≥95% HUD-anchored, ≥85% world-state; flip-detection catches the rest |
| **M1** | Cold start → first star, uninstructed | **≤72 h training** (stretch: 24 h) | 5/5 fresh-boot evals: file-select→star-1 ≤10 min play; guards green throughout |
| **M2** | 8 stars incl. all Bob-omb Battlefield | +2 weeks | nightly eval reaches 8 stars from boot ≤90 min |
| **M3** | 30 stars, robust | +6 weeks | eval suite; place-graph covers castle+6 courses; zero unresolved critical alarms |
| **E4/M4** | Rung 1: second world (Isaac env or second emulated game) via shared trunk | +1 week from start of rung | ≥2× sample-efficiency vs from-scratch at matched compute (the Ladder go/no-go) |
| **E5** | Dream-legible bridge | post-M2, ~4 days | ≥85% latent-vs-decoded verdict agreement, else permanent fallback |

**Why ≤72 h for M1 is credible (and 2 weeks was wrong):** the previous estimate assumed unseeded exploration. With (a) the boot record + Seed Player using the VLM's pretrained knowledge of SM64 to produce sensible trajectories from minute one, (b) self-imitation converting those verified successes into fast policy, (c) S3 reverse-curriculum collapsing the hard tail (the grab-throw is learned from 3-second-to-success starts in minutes of game time), and (d) ~10⁶–10⁷ frames/day of Tier-A collection with imagination amplification on a dedicated training GPU — the binding constraint is world-model convergence on castle dynamics, which is a 1–2 day process at this scale. 72 h includes margin for one bad night.

---

## 9. Risk register

| Risk | Signal | Mitigation |
|---|---|---|
| VLM verdicts unreliable on world-state predicates | E2 fails | predicate design shifts toward HUD/OCR-anchored + audio; more Auditor sampling; E2 measures continuously from M0.5 |
| Checker gaming (policy exploits a compiled predicate) | reward-spike tripwire; audit disagreement | suspend channel; Auditor rewrites checker; evidence preserved in ledger |
| Seed Player too weak in twitch segments | S1 stalls on a segment | S3 from the far side of the segment; intrinsic exploration on the gap — seeding is an accelerator, not a dependency |
| Learner/act contention on cuda:0 | latency tripwire | speed autoscale; move stamping to idle slices; worst case: dedicate collection windows |
| Windows friction (server stacks, emulator IPC) | build-time | llama.cpp default (native); WSL2 documented fallback; device IPC is plain shared memory |
| Multi-agent worlds (later rungs) | non-stationarity | league freshness (design ready); explicit opponent modeling deferred, flagged open |
| Cross-game forgetting (Ladder) | E4 regression | per-game adapters + replay across rungs |

---

## Appendix A — design rationale (compressed; full lineage in git history of this file)

1. **Why not shaped rewards:** every dense hand-written proxy gets Goodharted; the old stack's door oscillation was the *optimum* of its objective. Hence I3: rewards are compiled-and-audited predicates, sparse verdicts, or bounded intrinsics — nothing else exists.
2. **Why not BC from human video:** caps at the demonstrators, compounds errors off-distribution, and — decisively — provides nothing in a novel world (the Isaac test). Hence I2.
3. **Why a world model:** AlphaZero's decisive asset was a free simulator. Commercial games run at 1× and can't be queried counterfactually — so the agent learns its own simulator and trains in imagination at orders of magnitude beyond wall clock (MuZero→DreamerV3 lineage; DreamerV3's single-GPU Minecraft-diamond result is the consumer-hardware existence proof, minus its programmatic reward, which our judge stack replaces).
4. **Why the VLM is legitimate under "no cheating":** AlphaZero kept the rules and removed the human games. For open worlds, "the rules" = what the screen means — which every first-time human player also imports from a lifetime of pretraining. The VLM reads only pixels, and everything it contributes (goals, verdicts, seed play, hints) generates *internal* experience under I2.
5. **Why this matters beyond games:** the recipe that transformed reasoning — pretrained prior + self-generated experience + cheap verification — has not run for embodiment because acting lacks cheap verifiers and cheap rollouts. This system manufactures both (judge stack; dream engine) in any pixel-observable world. Games are the cheapest diverse embodied worlds to close the loop in; the same stack then applies to simulated and physical devices, where the constraint driver becomes a safety envelope and the manifest a device contract.
6. **Beyond rung 0 — what changes for GTA-6/Fortnite-class worlds, and what doesn't.** *Unchanged:* the pad+pixels ABI (§3.1–3.2), the Human Envelope, the learned world model, the culture channel (a VLM reads GTA's mission text and Fortnite's HUD exactly as it reads SM64's — that is what its pretraining is for), compiled checkers (kill feed, health bar, objective markers are all OCR/crop predicates), the place graph (a 100 km² map is a database, not weights — this is the organ that makes open-world scale tractable on fixed compute), and the I6 rule (no scripted routes, ever — at open-world scale that debt is unpayable, which is why it is banned at rung 0 where it is merely expensive). *What generalizes by tier:* agent-earned anchors (I7) are the Tier-A form of a general concept — Tier B (GTA: mission checkpoints, interior spawns) anchors via the game's own restart affordances at places the agent reached; Tier C (live-service Fortnite: none) anchors via place-graph navigation-return (§4.8.2), which the trained policy performs. Reverse curriculum (S3) becomes checkpoint-relative instead of save-state-relative. *What's new per rung:* multiplayer curriculum is league self-play against own checkpoints on private servers/bot lobbies only (anti-cheat and unconsenting humans make public matchmaking off-limits); opponent non-stationarity is handled by league freshness first, explicit opponent modeling later (§9). *Per-game marginal cost, by construction:* an adapter (capture + pad injection), a manifest, declarative boot data, and a zero-skill fixture — hours of skill-free work, then the Ladder's transferred trunk does the rest. Every mechanism above is exercised at rung 0; no rung introduces a mechanism that rung 0 has not already proven in miniature.

## Appendix B — notes to implementing agents

You will be many agents across many sessions, possibly from different vendors. Assume no shared memory between you beyond this repo: **the ledger, the configs, the tests, and this document are the project's mind.** Keep them true. Verify claims by running commands, not by reading descriptions. When you find this document wrong, fix it in the same commit as the code that proves it wrong. Do not add cleverness where the spec says boring. Do not weaken a guard, a tripwire, or a test to make your task pass — that is how this project's predecessor died, one reasonable-looking shortcut at a time.
