# COUCH

An agent that learns unfamiliar 3D games from pixels at 10 Hz, with a slow VLM teacher.

The spec is `docs/COUCH_agent_architecture.md`. It is the only source of truth. Appendix A holds every number
(mirrored verbatim in `couch/configs/default.yaml`), section 13.1 the layout, 13.2 the milestones, 13.3 the
tests that must exist, Appendix D the gradient-ownership oracle. Build from it; do not reinterpret it. A
deviation (a third GPU, 20 Hz, a different emulator) is reported as a deviation.

## Current handoff (2026-09-14)

Read `docs/COUCH_next_session.md` before resuming. The user ended this session's live work and requested a fresh assessment of
the learning problem. All session-owned processes are stopped. The latest fixed run reached approved step 1640 in 38 minutes,
with no castle or painting entry; the planned three-hour test was not completed. The handoff separates measured design risks
from confirmed remaining wiring gaps, explains the visible-castle video moment, and locates preserved weights and evidence.
Runtime is committed at 4162fee, the evaluation-only follow-up at 979caaa, and the native D3D11 adapter selector at 9b76826c.
The spec is unchanged. Unwhitened tracker matching is an explicitly approved experiment. The historical inventory below is
not the current open-issue list; some entries were fixed and some claimed connections were found incomplete in the new audit.

## Historical build (2026-09-13 evening, HEAD cea21ad)

d6bf31f revised the spec (servo 4.7, control hints, camera-only map rule, comparative HUD reads, approved-snapshot publish,
the 13.1 completeness list). GPT-6 astra implemented that list in f588099..8a19d86: `perception/tracker.cu` + `tracker_gpu.py`
(the live tracker; `tracker.py` is the CPU reference used by the learner), `runtime/tick_graph.py` (one CUDA graph, one host
sync per tick), `perception/servo.py`, `learn/streams.py`, `learn/anchors.py`, `memory/skills.py`, `scripts/prerequisites.py`
(a 10-15 min smoke with a synthetic 12-image teacher load and a profile). MGR losses live in `learn/trainer.py`.

A 10-reviewer audit of that build against the spec found real regressions; 6216fa1 fixed them: `Calibration.push_cos` kept a
view of the tick graph's reused host buffer, so every calibration sample was cos(desc, desc) = 1 (tau_merge 1.0000001, tau_loc
at the 0.95 ceiling: the 487 nodes of astra's last run); the HUD change reference was re-taken only on `changed: false`, so the
detector latched and the comparative read drifted past the change (58/58 reads "not changed", a real death lost); the 25%
admission raise was a permanent unbounded floor (Delta_live pinned at 26.7 s at 43% utilization); the STRATEGY window was not
reserved; `recover` shared the shelving key (-1, (None, None, None)) with schema-less student proposals; the servo pinned
eps to 0 after yielding once and handed off at once on a lost target with unmeasured camera controls; a reacquisition on a lag
tick was dropped; map events cleared on same-node localization; verified crossings never healed the teleport edge; hazard
tags, place names and the schema table never reached the actor; attempt burn-ins seeded a misaligned stored latent; the GPU
tracker hardcoded sm_89 and 6 slots and hid compiler errors. 09128e6 widened the same-goal keep; cea21ad fixed the anchor gate.
Tests: 238 passed, 4 skipped without llama-server (`pytest -q`, 8-14 min, boots the game once); ruff clean.

Decisions recorded here (interpretations of the spec, not changes to it):
- 9.7: before any skill anchors exist the 20-update check approves the current state (anchor_started=false, null KL). Once
  anchors exist the measured gate is: mean KL(approved || current) on <= 256 held-out anchors must be <= 1 nat and <= 1.02 x the
  same drift on 64 random held-out replay steps + 2 SE; three consecutive failures accept anyway (rule 9, `anchor_forced`).
  The literal "risen < 2% relative to the last accepted publish" froze the learner at update 160 for 27 min in runs/m3_fix
  (rise 0.1-0.3 nats against a 0.01-0.24 baseline; 80 restores in 88 checks; the first anchors were frontier `node_reached`
  segments of the untrained policy). `anchor_kl`/`anchor_rise` against the recorded distributions are still reported.
- 10.3: the raise multiplies the clipped Delta_live, capped at 30 s (the 1.5 p90 floor stays), released one step per 60 s
  under target; HUD_SCHEMA is not a utilization term; in the STRATEGY window HUD_CHANGE/HUD_READ/VERIFY wait until the
  window's STRATEGY has popped (follow-ups and forced LIVEs do not).
- 4.3/8.3: the HUD_CHANGE reference is re-taken on every reply; a queued HUD_READ keeps the earliest change tick; a step seen
  across two reads (the crop trigger missed it) schedules the +2/+6 s follow-ups at the earlier read's tick, so the event is
  credited late by up to the read gap; root and lives elements not labelled for 60 s get a comparative read against their
  last labelled frame; a "not changed" read also labels the current frame.
- 7.5 #10: the IoU arm also tests the active target's current tracked box (actor_stats `target_box`); a `target_lost` LIVE whose
  new contract has the active success type and an e_g within merge_cos of the active is a keep that re-boxes (4.7).
- 6.1: map events clear only when the node changes; a verified place_transition heals the newest in-edge of the destination;
  narrative hazards set the frontier hazard flag and place names reach `map.names`; the actor's manager reloads the schema
  table from `run/schemas` (self TTLs and nearest-schema candidates).
- 4.7: yields are last-writer-wins, once per instance per controller; a lost target with hinted but unmeasured camera controls
  sweeps them 2 s each instead of handing off; the lost branch obeys eps_servo; reacquisition is latched across lag ticks.
- 9.1: attempt-boundary burn-ins start from a zero state (stored latents never used). `rewards.completion` is read from config.
  recover's key is (-2, ("recover", None, None)) and it is never shelved. `lag` is measured over the whole tick. RETRO asks
  `within` before `end_state`. The M3 note "the pause mask starts when controls.json arrives" is stale: `Sm64.control_hints`
  masks START from t = 0 and CONTROLS extends the sets.

Live check (one M3 start on 6216fa1: `scripts/m3.py runs/m3_fix 1`, 30 min, telemetry scorer): castle entry 0/1 (level 16
throughout; Mario walks 5-8k units from the bridge and never returns, as in M3). Map: 16 nodes, tau_loc 0.5 -> 0.68, tau_merge
0.73, births 1-4 per moving minute. Publishes: 33 applied (swap p50 0.42 ms), but the learner sat at approved step 160 from
minute 5 (the gate above; fixed after the run, not yet run live). Tick: p50 20.9 / p99 39.4 ms, 0 lag ticks over 13800 policy
ticks outside a llama-server stall at 1193-1460 s (one LIVE hung to the 180 s client timeout, the next took 130 s, ticks 125 ms
p50 meanwhile); whole run p99 240 ms, lag 8.3%. Teacher: 122 LIVE (p50 6.6 s, Delta_live 12.7 s), 206 HUD_CHANGE, 46 HUD_READ
(0 changes: stars stayed 0, no death), RETRO 23/32, STRATEGY 0/2 (both aborted by forced LIVEs), JSON validity 0.998. Manager:
19 instances (10 teacher, 9 frontier), p50 life 50 s (M3: 25 s), 4 `node_reached` completions (all frontier), 0 crossings, VERIFY 2
(both no). Tracker: slot 0 lost on 60% of active ticks, 24 reacquisitions, mean tracked area 0.004 (the door is about one patch at
320x240 from the start position); 47 of 81 forced LIVEs were `target_lost`. Servo: 130 holds, mean dPhi -0.011 (rising 45%) against
+0.015 (61%) on actor-owned stretches; eps ended 0.75, 68 handoffs, 15 trust resets. IDM: not armed (f* = A, stick at chance);
nocontrol 0. Film: none (no entry).

Plasticity recovery is implemented; validation and limits are in `docs/plasticity_learning.md`.
Unbuilt or open: runtime checkpoint/rollback, self mode
beyond the eligibility gate, root_verify, STRATEGY plan diversity/restart, the lambda_prior calibration gate (9.6), the overfit
monitor (9.1), hud_crops for the HUD head are cut from the stored JPEG while the live HUDCNN sees raw frames, the learner's
endpoint re-tracking guesses the tracker's low streak, exposure ignores release_ns (lockstep unaffected), the ctrl EMA runs only
once armed (so 4.6 (b) cannot fire before arming), schema-less student proposals share one args key, lag-repeat ticks are logged
as `injected`, `crossing` has no via_feat column, the RETRO grammar still carries `camera_only`, STRATEGY-ROOT's prompt keeps the
spec's "(e.g. the star counter)" example.

Next, in order: (1) run `scripts/m3.py` on HEAD with llama-server up (5 starts for the gate): confirm tau_merge < 1 in
map/snapshot.npz, `approved_step` advancing in learner_stats.json, blobs in pub/, ledger rows, and judge the film. (2) The door is
one patch from the start, so the tracker cannot hold it and the servo measures nothing: make templates robust for boxes under
~4 patches or have the teacher box the castle first (a spec question). (3) The IDM never arms on the stick (M1, M3, this run):
check the frozen delta-grid input and the non-neutral labels. (4) M4: lambda_prior
gate, overfit monitor, checkpoint/rollback. (5) hud_crops parity. The M0-M3 sections below are historical measurements; use the
current spec for new gates. History before 9a1de86 is not reference.

## M0 (13.2), measured 2026-09-12 on this box

- p99 tick with the teacher's 12-image prefill on the same GPU and the learner ladder on the other: 28.0 ms (p50 9.7, max 34)
  over 3000 paced ticks on the real game (`scripts/m0_actor.py`), 0 lag ticks, 80 LIVE-shaped requests of ~1485 prompt tokens
  at 4-6 s each. Gate < 40 ms: met. Exposure exact on every tick.
- Publish swap on the tick thread: 0.18-0.39 ms (bf16 live student, one flat buffer, raw copy_); rebuild of 128 ticks ~300 ms on
  a side stream. Gate < 1 ms: met. `test_publish_state_rebuild` is bit-exact.
- Learner on random replay, every stream: 3.16 updates/s at B=12, T=48+1, burn-in 64 (13.7 GB); the spec rung B=16, T=64+1 gives
  2.32/s (17.6 GB, GEMM-bound: ~412 ms of SM work per update against 333 ms). The rung is the bottom of 9.1's own ladder.
  Deviation to report: L_open rolls out from 4 starts per window (`Trainer.open_starts`; every start costs 2.31/s at B=12).
- Decisions made at M0: SM64 declares `[("stick_l","grid",25), ("btn","tap_hold",14)]` (no stick_r/trig: the N64 has neither;
  the C buttons are the camera), so S=15 sub-factors and 67 logits, not the default gamepad's 20/104. Lockstep time is game time:
  `capture_ns = frame_id * 1e9/30`, one command id per set_pad, a tap is two ACTFRAMEs under one id. The teacher shares
  torch cuda:0 = PCI index 1 (bus 0x42). Window starts are multiples of 16 so the stored (h,z) initialises the burn-in exactly.
  A 10 Hz paced loop on an idle GPU downclocks it (tick 9 -> 40-50 ms); measure with the teacher running.

## M1 (13.2), measured 2026-09-13 on this box

`PYTHONPATH=. python scripts/m1.py runs/m1_1 1`: 540 s paced at 10 Hz on the real game, the learner as a subprocess on cuda:1 at
the 1/s cold-start cap (325 updates, 55 publishes), no teacher load. Sequence: probe 0-66 s and 75-141 s (START zeroed: the real
probe holds START, which pauses SM64 for 960 of 1500 ticks and puts the pause menu into the PCA; an owner-side deviation),
PCA at 60 s from 1800 native frames, map calibration at 150 s, reset, a hand-checked circle twice (held `right`, 45 ticks per lap,
laps retrace within ~30 units), a fence jump into the moat, reset, 4 min of seeded wander. Telemetry is read only by the scorer.

- One-way drop: met. Land node -> water node has a traversable forward edge, no reverse edge, hops(water, land) = -1; the later
  reset adds a non-traversable teleport edge back.
- Revisit consistency: degenerate at the spec's calibration. tau_loc = P25 of cos(desc_t, desc_{t-10}) over the 248 moving
  probe ticks = 0.28, clipped to the 0.5 floor (tau_merge = P90 = 0.73), so both laps are one node and 45/45 says nothing.
  Offline replay of the same descriptors at a fixed tau_loc (`sweep` in m1.json): 0.65 -> 38/45 with 2 lap nodes, 0.70 -> 39/45
  with 3, 0.80 -> 28/45 with 6, 0.85 -> 24/45 with 7.
- Births per moving minute (wander): 1.0 at the spec's tau ([3, 0, 1, 0]); the controller moved tau_loc 0.50 -> 0.51 in five
  moving minutes. Sweep: 0.60 -> 2.5, 0.65 -> 4.75, 0.70 -> 8.3, 0.80 -> 39, 0.85 -> 61.
- Place coherence of the nodes (telemetry): mean radius of a node's ticks 1338 units at tau 0.50, 823 at 0.65, 198 at 0.80;
  P(same node | two ticks within 1500 units) = 0.25 at 0.50; P(within 600 units | same node) = 0.12 at 0.50, 0.25 at 0.70,
  0.87 at 0.85. On the castle lawn the nodes are view clusters, not places, at every tau that meets the birth target; the
  descriptor (PCA-192 CLS + PCA-64 mean patch) and the P25/+-0.005 calibration are the spec's, left as specified. This is a spec
  decision (descriptor, calibration percentile, controller step), reported here; the castle interior (M3) is the case the map
  was designed for and has not been measured.
- IDM: held-out accuracy on non-neutral ticks of each sub-factor (see decisions). f* = A: 0.81 at 5 min (73 updates, a handful
  of holdout taps), 0.23 at 9 min (325 updates); the stick 0.017 at 9 min (chance 0.04): after 325 updates at the cold-start cap
  the IDM predicts the majority class. Gate (> 70% on f* after 5 min) not met in substance; the 5-min mark is 73 updates under
  9.1's own cap. `idm_armed` fired on A at 5 min; ctrl 0.34 at the end, 0 nocontrol ticks. loc head held-out cosine 0.30 (enable
  threshold 0.7), so the loc term never entered localisation.
- Tick: wander p50 18.8 / p99 82 ms with 55 publishes (swap 0.2-0.4 ms, 7 lag ticks in 5400; the M0 publish path stalled one tick
  per publish, 52 in the first run: a 320 MB host-to-device DMA blocked the tick thread's small copies; now chunked 8 MB with 2 ms
  yields). Phases 1-2 p50 46-48 ms are the idle-GPU downclock (no teacher). The PCA fit tick is 1.7 s once (lockstep loses no frame).
- Decisions at M1: the teleport rule's "directed-hop distance > 5" is applied on the undirected graph over all edges (the literal
  directed reading marks every first loop closure a teleport) and a later normal traversal heals a provisional teleport edge;
  IDM held-out accuracy is measured on ticks where the sub-factor is non-neutral (the literal argmax over raw accuracy picked Z,
  never pressed after the probe, at 1.0 by predicting release); the birth controller counts births per 600 moving ticks;
  scripted ticks (probe, routes) are stored with `macro = 1` and behaviour log-prob 0; the loc target of an appended view is
  the appended view; `Snapshot.known` masks merged ids too (no effect before the 4096 cap); the learner's first update waits for
  the first 16-aligned pre_pca-free window (t = 193.7 s, not 180 s).

## M2 (13.2), measured 2026-09-13 on this box

`PYTHONPATH=. python scripts/m2.py record runs/m2_3 1` (30 min of the real game, unpaced lockstep, ~10 min wall), `teach`
(the teacher process in playback at 1x wall time against llama-server on cuda:0), `score`. The recording: the cold-start probe
with an A tap after every START/C_UP hold block (START pauses and the pause persists, C_UP freezes Mario until A; the runtime's
4.5 confirm reflex is the live counterpart; this replaces M1's START zeroing), two open-loop castle entries (5 neutral ticks, 59
stick cells to the terrace, 28 A taps through the Lakitu dialog, forward: level 16 -> 6 at ticks 1808 and 6237), 20 hand-made
camera-only clips (stick centred, C_LEFT/C_RIGHT alternating or C_DOWN taps) interleaved with 20 walking clips, grouped behind
resets so they stay on the lawn, then seeded wander with a 6 s forward run every 2 min. 18 map nodes at the spec's tau.

- JSON validity: met. 1587/1587 valid over 1633 queries (46 aborted = in-flight RETRO/STRATEGY preempted by forced LIVEs, excluded
  by definition): LIVE 109, HUD_CHANGE 1000, HUD_FOLLOWUP 357, RETRO 58, CONTROLS 31, POINT 20, HUD_SCHEMA 6, VERIFY 3, STRATEGY 2,
  STRATEGY_ROOT 1.
- CONTROLS: partly met. One query per control (4 frames spread over the hold and its release plus 4 no-input reference frames
  from the gap between the probe passes, at 140 image tokens: at the spec's 70 the model saw no camera effect in any form, and a
  15-control query at 70 answered "no effect" for every button), then a text-only summary that names confirm/pause/camera. Rubric
  21/30; hand-judged: A jump, START pause, C_LEFT/C_RIGHT "turns" (the rotation), D_UP/D_DOWN/L no effect, 14/16 stick directions;
  B (punch), Z (crouch), C_UP (look), C_DOWN (zoom), R (camera mode) not seen at 320 px; D_LEFT/D_RIGHT hallucinated as turns.
  confirm = A and pause = START correct; the camera list named stick cells whose effect text mentioned the camera, not the C
  buttons.
- Pointing: 14/20 pass the coherence rule (>= 2 patches inside; mean cos(F_p, template) inside exceeds outside by >= 0.15; the
  absolute floor was dropped because the castle and the ground sit at 0.35-0.65), so box mode stays. Not a real pass: 12 of the
  20 boxes are the bottom-right Lakitu camera icon labelled "Goomba"/"small enemy" although the prompt excludes screen overlays;
  the world objects boxed were the castle (2), the ground (2), a tree, a signpost (2).
- RETRO self-agreement: not met. 19 pairs queried twice with A/B swapped and one fixed goal text: preferred consistent 5/19 =
  0.26 (within 0.82, end_state 0.08); the model answered B in 50 of 58 pairs (A 5, equal 3): a position bias.
- camera_only: not met. 0/20 on the zoom clips (the frames show the camera swinging around a standing Mario; the captions say
  "stands ... facing the castle", within = same), 0/20 false positives on the walking clips.
- Service p50/p90 (s): LIVE 4.95/5.34 (~2100 prompt tokens: 5 thumbs, 6 clip frames, current), RETRO 4.47/4.62, VERIFY 1.41/1.63,
  HUD_CHANGE 0.49/0.69, HUD_SCHEMA 2.12/2.80, STRATEGY 8.85/9.92 (no thinking, see decisions), STRATEGY_ROOT 0.92, CONTROLS
  2.44/2.56, POINT 1.00/1.17.
- Admission: met. Utilization mean 0.755 (max 0.96, 35% of the 1 s samples above 0.8, 4 raise events: Delta_live 3 s -> 18.4 s
  at the end; agreement EMA 0.61); the STRATEGY window opened twice, STRATEGY ran twice, 1 scheduled LIVE skipped; 7 STRATEGY
  and 39 RETRO in-flight requests aborted by forced LIVEs and re-queued.
- STRATEGY-ROOT: met. root_elems = ["stars"] from the HUD schema {lives [55,78,138,216], stars [61,748,138,886] progress} read at
  1280 px.
- Also measured: VERIFY on the two castle entries (before = lawn, after = interior) yes, yes; the lawn negative no. 17 contracts
  committed, 33 rejected (requery 14: no text or argument; unreachable 5; dedup 5; consistency 5; elem 2; shelved 2), 23
  re-queried; the first three: "Clear the pause menu", "Enter the castle", "Walk towards the castle entrance"; 0 macros. HUD: 1269
  labels; the star counter crop (46x18 px, letterboxed to 64x64, sent at 70 tokens) reads 1 for the glyph "0" in 87% of 592 reads
  (the full frame at 280 and the schema read at 560 read 0), which fired 89 spurious root increments and their follow-up reads:
  the crop budget is the spec's, reported here; M3's root confirmation cannot rely on the crop path as it stands. HUD_CHANGE
  triggers ~4/s (7247 pushed, 6244 dropped at the 1/s cap): the stable-pixel detector still trips on the HUD's transparent
  background.
- Decisions at M2: image-token budgets realised by resizing the stored 320x240 jpeg to widths 320/600/880/1280 (70/140/280/560;
  measured 50/119/254/542 tokens); STRATEGY runs without thinking (llama-server b10194 has no per-request thinking budget and
  Gemma 4 under the JSON grammar thinks for the whole max_tokens without answering); CONTROLS per control with a reference at 140
  (above); the HUD-CHANGE trigger is a change of the crop's temporally stable pixels (2 ticks) rather than any pixel change; the
  pointing rule is the margin form; a `target_node` on a non-place contract is a planner hint (kept when known, rejected with a
  reason when the id is not a remembered place; `node_reached` goals need hops >= 2); preconditions are recorded and encoded
  (desc of the at_node) and their sequencing is the manager's (M3): rejecting them re-queried 58 of 136 LIVEs in the previous
  run; rejected proposals do not enter the schema table; VERIFY over 1 per 5 s is deferred, not dropped; a skipped LIVE stays
  queued through the STRATEGY window; the completion cap (3/h, shelve 1 h) is a module constant; late-LIVE tagging is
  `stale(tag_ended_t, now, 5 s)`; embeddinggemma-300m from the unsloth mirror (Google's repo is license-gated on this account)
  with mean pooling, the two Dense layers, L2, a seed-0 orthogonal 768->256, L2; agreement uses cos(previous e_g, new e_g) until
  intent_next exists (M4); stuck uses Psi := 0; the forced triggers that need the actor (life lost, nocontrol, Psi crossing,
  target lost) are M3; the debounce removes a reverting blip retroactively; the CONTROLS frames come from the second probe pass.

## M3 (13.2), measured 2026-09-13 on this box

`PYTHONPATH=. python scripts/m3.py runs/m3 5` (llama-server up on PCI GPU 1; each start = `runtime.main`: game + actor + learner
subprocess + teacher subprocess, 10 Hz paced; stop 15 min after the first verified `crossing` or at 30 min). The gate was run
three times while the live loop was being fixed from what each start showed; the last two starts on the final teacher code
(`runs/m3_pre/start0c` with the old HUD trigger, `start1c` with the glyph-masked one) are the measurement. Starts 3-5 were not
run: with two misses the 4/5 gate was already unreachable and each start costs 30-45 min of the box.

- Castle entry: **not met, 0/2** (no telemetry entry either; level stayed 16). Per start (30 min): 33 instances (26/25 teacher,
  2/6 self, 2 frontier, 3/0 recover), outcomes 6/1 success (5 menu_cleared + 1 node_reached / 1 node_reached), 3/5 timeout,
  23/26 superseded (the teacher rephrases the goal: 8 schemas for 18 teacher instances at merge cos 0.9), macros run 6/4 plus
  13/51 keep-nudges; VERIFY answered 0/8 times (every `place_transition` necessary condition that fired was refuted, correctly:
  Mario was outside); no false root event; the re-proposal rule could not be exercised. Telemetry: start0c 2 deaths (both
  registered by the lives follow-ups), 5802 ticks in the moat (32%), 390 paused; start1c 0 deaths, 0 water, 1333 paused (the
  teacher's START-tap "clear the pause menu" macros, now masked). Mario's stick is forward-ish 33%/9% of policy ticks; he
  never returns toward the bridge once off it (min distance to the start position per 3 min: 1.4-3.8k units).
- Why: the teacher's macro is always "forward 2-3 s" whatever the doorway box's position (a steering hint in the prompt changes
  nothing: cx 0.82 -> forward), so approach depends on the actor learning to centre the tracked box from `Phi_target` within
  the cold start (~2100 updates); that is M4b's measurement, not M3's. Gemma also hallucinates "the pause menu is active" from
  its own narrative beliefs for minutes after a real pause and "jumped into the door / achieved" while Mario drowned; the
  verifier never confirmed any of it.
- Teacher: JSON validity 1.0; LIVE p50 6.8-7.0 s (~3100 prompt tokens), RETRO 6-6.6 s, VERIFY 2.4 s, comparative follow-up
  2.0 s; LIVE cadence p50 21.6 s / p90 59.5 s with the pixel-change HUD trigger (571 HUD_CHANGE + 296 follow-ups in 30 min)
  and 14.5 / 21.1 s with the glyph-masked trigger (12 + 8); RETRO 28 -> 108.
- Tick: p50 22 ms, p99 157-193 ms, lag 478-768 of 18000 (2.7-4.3%; the spec's p99 < 40 ms is not met in the full loop: the
  eager HUDCNN/assessor/tracker ops and ~8 host syncs per tick queue behind llama-server prefill on the shared GPU; isolated
  tick p50 20 / p99 33 ms). Swaps 0.2-0.6 ms, 265 publishes, learner at the 1/s then 3/s caps (2100 updates in 30 min).
  nocontrol 3400/638 ticks once the IDM armed (ctrl fell to ~0.1 in the moat and in dialogs); the confirm reflex cleared the
  respawn dialog every time.

- Decisions at M3: the teacher proposes and labels only; the manager (actor process) owns instances, TTLs, attempts, shelving,
  stuck/psi/target-lost/nocontrol triggers and the ledger; IPC = the append-only tables in `run/replay/` plus
  `hud_schema.json`/`controls.json`/`actor_stats.json` (contract in the M3 build notes). The LIVE schema is B.2 with the contract
  as `anyOf(keep, new)` where `new` requires text/type/success (+ completion_evidence) and the reply requires `targets` and
  `macro`: without the grammar Gemma answered "menu"/menu_cleared for every goal with no text, no box and no macro; with it every
  test frame gave navigate/place_transition with the doorway box and a forward macro. A place_transition/state_change proposal
  without a target box is re-queried (not checkable). An unknown `target_node` hint is dropped (M2 rejected it). HUD follow-up
  reads (+2/+6 s) use the full frame at the schema budget 560: the star "0" glyph reads as 1 about half the time at 70 (crop) and
  280 (frame); HUD_CHANGE keeps the crop at 70. Lives decrements are confirmed like root increments (two follow-up reads must
  agree, death credited at the decrement tick): a single misread lives crop under the pause menu was a final death. Follow-up rows
  carry `hud_changed = 2` and are the only confirming reads; LIVE `hud_reads` are rows too. Follow-up reads are comparative (the
  frame 2 s before the increment and the follow-up frame, both at 560; the label is the after-value only if the model says the
  number changed): single reads of SM64's red "0" glyph came back as 1 on 2-4 of 10 frames at every budget, the comparative form
  read 10/10. The increment/decrement detection keeps its last value per (slot, source): while labels were stale behind 11-16 s
  LIVEs the HUD head's later-tick reads made a late label row look out of order and a real death was missed. The policy never
  presses the control CONTROLS named as `pause` (masked at sampling, behaviour log-prob 0 on that factor): the neutral-biased init
  paused SM64 27% of the time and the teacher spent its LIVEs on the pause menu; the mask starts when `controls.json` arrives
  (~200 s). A teacher `keep` that carries a macro is written to a `macros` table and executed with probability eps_macro when it
  names the active instance (B.3 rule 4: a nudge on a kept goal). The HUD change detector counts changes only on pixels
  that stayed near the reference for 300 ticks (the glyphs; the scene under the transparent HUD never does): the plain
  stable-pixel rule fired 108-128 times per minute per element on the lawn and the crop reads plus their follow-ups took 62%
  of the teacher's time, starving LIVE to one query per 27-73 s; the masked rule fires ~1/min and a synthetic digit change
  fires 2 ticks after it. A follow-up that says "not changed" writes the pre-change value (the model read the lives digit when
  asked for stars, and 4 >= 1 had confirmed a spurious star). The probe carries the adapter's
  `probe_fixup` (a confirm tap after each hold of a pausing control, `sm64.yaml`): game knowledge in the adapter layer, as M2's
  recording did. The embedder runs on CPU (fp32) to keep GPU0 memory for llama-server + actor; the actor empties the CUDA cache
  after the PCA fit. The tracker replays a template at most 100 ticks back (the F ring). Ledger tokens are events strictly before
  t in both the actor and the learner. `ms` (previous tick's wall time) is a replay field. Not built: the labeled-clip stream and
  self mode (M4), STRATEGY's "plan[0] differs from the last 3 schemas" and `restart` (12.3 #3/#4), `root_verify` (8.3).

## Substrate (the SM64 game the adapter wraps)

13.1 names `adapter/sm64_mupen.py`; this box has a patched sm64-port native build instead, which satisfies
section 3 in lockstep exactly. `couch/adapter/sm64.py` wraps `Sm64Process`; the bridge facts:

- `Sm64Process(instance_dir, seed, executable=binaries/sm64.us.strict.exe, framebuffer=(320, 240), visible=False)`; `start()` verifies the exe's sha256 against `binaries/manifest.json`, launches it hidden, fast, strict-pixels, takes the single-process mutex and does the hello + SEED handshake. The client speaks only ACTFRAME and QUIT; the strict build refuses every state command at the wire anyway. No savestates inside the agent, by construction.
- `send_act_frame(sx, sy, buttons, repeat=3)` then `recv_frame()` -> `(rgb uint8 [h,w,3], tick, action_seq)`; `act_frame` does both. One tick = one ACTFRAME with `repeat=3` at native 30 fps; `realtime=False`, exposure exact, `ambiguous` always 0. A tap (`tap_frames=2`) is two calls (2 frames pressed, 1 released). Pipeline the send before the student forward.
- Buttons: A 0x8000, B 0x4000, Z 0x2000, START 0x1000, C-up 0x0008, C-down 0x0004, C-left 0x0002, C-right 0x0001. Also valid on the wire: D-pad 0x0800/0x0400/0x0200/0x0100, L 0x0020, R 0x0010. Stick axes are ints in [-127, 127], north = +y. The game applies an 8-unit deadzone, subtracts 6 and caps the magnitude at 64, so every raw magnitude >= ~70 is the same full run and ~40 is a walk: map grid cells to {-127, -40, 0, 40, 127} (diagonals ~28 and ~90 per axis), not to evenly spaced levels. The N64 has no right stick: SM64 declares no `stick_r` factor, the C buttons are the camera. Every button slot is named (`BUTTONS` in sm64.py): macros and CONTROLS address controls by name; stick directions by the `STICK` names in base.py.
- Framebuffer 64x48..640x360; the hidden Windows surface may widen a narrow request (160x90 came back 232x90): read the reply's shape. 320x240 is 4:3, P=300 (4.1). `reset()` = QUIT, relaunch with a new seed, replay `sm64_boot.yaml` then A x3 frames + 30 idle, three times, plus 30 idle. Never branch on game state.
- Measured 2026-09-12 through `couch/adapter/sm64_process.py`: start 1.2 s, the boot record 0.4 s (fast mode, no vsync), 1.1 ms per 3-frame tick, so the game costs ~1% of the 100 ms tick.
- A bridge error is fatal for the run (never auto-restart; 10.4 restarts from checkpoint). One native process per box (`exclusive=True` takes a named mutex).
- Every ACTFRAME reply carries a 24-byte TELEMv1 tail, kept raw in `Sm64Process.telem` (`struct '<IhhBBhfff'`: frame idx, level, area, flags {1 paused, 2 death, 4 holds King Bob-omb, 8 game complete}, reserved, stars, x, y, z). It is privileged state. The agent never unpacks it; an owner-side scorer for M3/M5/M6/M7 may (level 6 castle inside, 9 Bob-omb Battlefield, 16 grounds, 26 courtyard).

## Weights (HF cache `C:/Users/Asav/.cache/huggingface/hub`, token saved, all verified 2026-09-12)

- `facebook/dinov3-vitb16-pretrain-lvd1689m`: `AutoModel`, 85.7M params, `last_hidden_state` = [CLS, 4 registers, patches]; 320x176 -> 225 tokens, 320x240 -> 305; 12.5 ms/frame eager bf16 on a 4090 (4.1 wants 2-3 ms: compile + CUDA graph).
- `google/gemma-4-26B-A4B-it-qat-q4_0-gguf`: `gemma-4-26B_q4_0-it.gguf` + `gemma-4-26B-it-mmproj.gguf`. Served by `C:/Users/Asav/tools/llamacpp/llama-server.exe`; 18.7 GB VRAM at `-np 2 -c 16384`; a one-image JSON-schema query answers in 1.8 s with correct HUD reads and a box on the 0-1000 grid.
- `unsloth/embeddinggemma-300m` (Google's repo is license-gated on this account; same weights): `AutoModel`, 302.9M params, 768-d.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 C:/Users/Asav/tools/llamacpp/llama-server.exe -m <q4_0.gguf> --mmproj <mmproj.gguf> --host 127.0.0.1 --port 8090 -np 2 -c 16384 -ngl 99 -fa on --jinja --image-max-tokens 280 -b 4096 -ub 4096
```

Request facts: `--jinja` is required for `chat_template_kwargs: {enable_thinking: false}`; `response_format: {type: json_schema, json_schema: {schema}}` compiles to a grammar; check `finish_reason == "length"`; per-image token budgets are set by pre-resizing the image, not by a request field; an aborted request needs the socket closed (not urllib); never put example values in a prompt (the model copies them).

## Box

Windows 10. Python `"C:/Program Files/Python310/python.exe"` (torch 2.13 cu126, transformers 5.13). GPUs by PCI order: 0 = RTX 2080 Ti (monitor), 1 and 2 = RTX 4090. Torch's default order puts the 4090s at cuda:0 and cuda:1; pick devices by name or set `CUDA_DEVICE_ORDER=PCI_BUS_ID`. Appendix A's cuda:0/cuda:1 are the two 4090s, never the 2080 Ti. Call `torch.cuda.set_device` once per process and `torch.set_num_threads(1)` in the actor. Use bash, not PowerShell, for tooling here; the build is `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_sm64_port.ps1 -Mode strict` (MSYS2 at C:/msys64).

## Style

George Hotz. Delete before adding; collapse structures; no abstraction layers; no comments, no docstrings; small diffs; a file that is touched leaves smaller. No placeholder modules, no TODO stubs, no unused parameters. Plain functions and tensors over classes. `ruff check` and `ruff format` at 120 columns.

## Run

```bash
"C:/Program Files/Python310/python.exe" -m pytest -q
```
