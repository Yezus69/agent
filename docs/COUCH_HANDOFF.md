# COUCH — build the learner and prove it plays

Canonical handoff, 2026-09-14. The prior runtime source is `2e165b3` on `codex/painting-20260914`; `ece4d69` consolidated the guidance. The current implementation session is recorded in section 8. Before that session, all session-owned processes were stopped, no castle entry, painting entry, boss completion or Power Star had been achieved, and no frozen-student behavioral improvement had been demonstrated.

## 1. The user's mandate and why this handoff exists

The next session is to **solve the learning problem, finish the necessary architecture, implement it and demonstrate competent SM64 play**. Do not begin another broad assessment and end with recommendations. Do not spend the session repeatedly repairing isolated symptoms while treating passing tests or training counters as progress toward intelligence. Diagnose what is necessary, make a coherent change, validate the complete learning path, and carry it through to behavior.

The user explicitly permits going beyond the spec and thinking from first principles. They also explicitly say not to ignore what has been built. There is substantial useful infrastructure and there are pretrained models, embeddings, RL losses, a world model and memory. Determine what information and control they actually exchange; connect or redesign the missing mechanisms. Neither “the spec must work” nor “it is only wiring” is an established fact. Choose changes for the information they add to learning, not their novelty or module count.

The original architecture was designed by **Fable 5.1 and GPT-6 Pro**, after extensive reasoning but without access to this computer or live measurements. Fable 5.1 in Claude Code and GPT-6 astra then implemented the design. This provenance explains its ambitious, detailed specification; it does not make its empirical assumptions proven. Preserve [COUCH_agent_architecture.md](COUCH_agent_architecture.md) as the original reference. Its SHA256 is `de293c40aa69c2e94fb5f6052bae19221fa5dc5e2516b676a14d1c4effe3c7f0` (150,794 bytes). This cleanup did not change it.

### Original design brief, consolidated

- An autonomous learner enters an unfamiliar interactive 3D world, discovers its controls and physics through interaction, maintains beliefs and intent, experiments, learns from mistakes, retains useful behavior, and continues making progress without human reward repair or written routes.
- The same architecture must learn SM64, a PC shooter, an open-world game or a fresh Isaac Lab environment through a per-game adapter: frames in, controller out, and a brief. The user **does not require trained weights to transfer between games**. Large worlds, planning, spatial reasoning and eventually competent multiplayer play are part of the ambition.
- No human gameplay data or demonstrations, no privileged state in the agent, no game savestates/state restore. Normal game reset through the adapter is available; it is not a savestate. Owner telemetry may score outcomes but must never select training actions, goals or rewards.
- Two RTX 4090s, 10 Hz interaction, learning fast enough to matter in hours. Do not spend hours randomly exploring outside the castle while claiming the agent is discovering the objective.
- Use open pretrained models for priors. The whole agent cannot rely on learning everything from scratch. A slow text/token-producing VLM must contribute useful intelligence to a fast pixel/controller loop. Explain and implement how that intelligence reaches trainable control, planning and memory, and how useful behavior becomes retained in weights rather than permanent dependence on teacher instructions.
- Address partial observability, control latency, optimization stability, credit assignment, catastrophic forgetting and memory that can reinterpret past failures under changed circumstances. Remembering “approach the door” must not cause endless entering/exiting loops. Novelty must not reward circling in water instead of progressing.
- The original brief sought inspiration from Michael Levin's view of memory as messages from past selves that are actively interpreted, not merely copied faithfully: [original Substack reference](https://mlevin77.substack.com/p/my-current-understanding-of-deep). This is historical inspiration, not a required literature detour before implementation or a validated neural mechanism.
- The user asked for a detailed, cohesive, practical architecture—not reassuring descriptions. Its requested certainty must be earned with measured behavior. Do not promise that an untested design is guaranteed to work.

Working memory outside weights is allowed. The requirement is that **learned competence** reside in weights. The immediate behavioral progression remains **enter castle → enter painting/course → beat the boss → obtain a Power Star**, followed by evidence of retention and improved performance. A movement-only test is an intermediate gate, not a replacement task.

## 2. What exists and is worth retaining

Read the architecture completely, particularly the loop and data flow, §13.1 layout, §13.2 milestones, §13.3 checks, Appendix A configuration and Appendix D gradient ownership. Then inspect the actual code where a proposed change depends on it. The implementation is considerably beyond a scaffold.

| Path | Existing capability and important limit |
|---|---|
| [adapter](../couch/adapter/) | Strict native SM64 process bridge, frames/pad at 10 Hz, deterministic action exposure, normal boot/reset. Native port is an explicit departure from the spec's named emulator. |
| [encoder.py](../couch/perception/encoder.py), [tick_graph.py](../couch/runtime/tick_graph.py) | Frozen DINOv3, PCA features, live CUDA graph with one synchronization, student inference and tracked-target inputs. Keep live/replay/learner parity. |
| [student](../couch/student/), [trainer.py](../couch/learn/trainer.py) | Recurrent world model, goal-conditioned policy/critics, semantic heads, manager heads, assessor, V-trace, filtered BC, HER and supporting streams. Gradients exist; useful control has not been demonstrated. |
| [teacher](../couch/teacher/), [teacher_loop.py](../couch/runtime/teacher_loop.py) | Gemma VLM requests, goal contracts, controls, HUD, verification, RETRO/STRATEGY, embeddings and scheduling. The **VLM weights are frozen**. Written narrative changes are not teacher policy learning. |
| [manager](../couch/manager/), [memory](../couch/memory/) | Goal/attempt lifecycle, schemas, topological map, typed ledger, working memory, replay and skill/anchor infrastructure. View-cluster and node-completion accuracy is not physical navigation accuracy. |
| [verifier](../couch/verifier/) | Explicit completion checks, comparative HUD changes and root/life event handling. No true entry or star-positive coverage from these runs. |
| [publish.py](../couch/runtime/publish.py), [checkpoint.py](../couch/runtime/checkpoint.py), [initial.py](../couch/runtime/initial.py) | Approved weight publication and state rebuild; learner checkpoints/rollback; learned-state initialization with a fixed PCA. This is **not exact whole-runtime recovery**. |
| [m5.py](../scripts/m5.py), [m4b.py](../scripts/m4b.py), [tests](../couch/tests/) | Live scorer, frozen-weight evaluator and extensive focused checks. The frozen evaluator has not yet produced a live comparison. |

Recent completed connections include prompt publication of LIVE narrative/schemas; schema outcome statistics and typed memory events; exact-source positive/negative grounding labels; menu validation before LIVE side effects; complete current goal proposals; reset-source rejection; compatible navigation reboxing without restarting the same attempt; raw RGB primary geometry shared by actor/assessor/replay/reward endpoints; isolated servo actions; and initialization that retains model/optimizer state rather than starting random weights again.

Known limits left by this session include reliable motor identification, usable physical-progress credit, tracker extent stability, demonstrated policy transfer/retention, independent completion-positive assessment coverage, and planning that produces real game progress. Whole-runtime recovery remains incomplete; the narrative budget still uses character approximations, and a held-out HUD accuracy milestone has not been established. Self mode and imagination have code and eligibility gates, but no demonstrated useful autonomous gameplay. Historical “unbuilt” lists are stale: check current code before declaring a missing implementation. Do not claim every requested part is now complete.

## 3. Why training has not produced play

These are measured failures to act on, not a new demand to write an assessment:

1. **The teacher knows the objective, but is not learning to teach or control.** The [brief](../couch/configs/sm64.yaml) says to collect Power Stars, enter the castle and then paintings; the teacher selects stars as root progress. Its slow proposals can still misidentify objects or invent menus. Independent current-frame grounding and menu checks improved specific errors. The VLM receives no training updates from student success/failure. Any claim of an adaptive teacher must identify an actual implemented learning mechanism.
2. **Two-tick action probes do not identify settled action effects.** In seventh, probes 17→13→7→11 lasted about 0.2 seconds each. The “back” probe mostly continued right; the “left” probe mostly continued backward. Longer holds showed first-two-tick image effects with the opposite sign to ticks 4–6. These are measured momentum/camera carryover, not a newly discovered wire/action-offset bug. The current table pools effects across states; isolated buttons alone do not resolve that problem.
3. **Image potential is not established physical progress.** Useful approaches can have nearly constant doorway area under camera reframing. Camera pitch interrupted a productive sixth-run action despite growing area. RGB tracking improved identity, but repeated flow/reacquisition can shrink the reported extent; raw and JPEG tracker replay may disagree. A faithful training gradient on an unreliable proxy is not useful supervision.
4. **There is little trustworthy motor teaching.** Sixth had 70 qualifying overlapping BC windows covering 155 distinct ticks (15.5 seconds), and positive BC actually reached the actor. Seventh's first castle attempt had 15 stable-action candidates but none passed its progress filter; BC stayed zero. Large counts of reconstruction, labels or manager updates do not enlarge that motor-supervision denominator.
5. **No behavioral learning curve has been shown.** Some assisted runs physically approached the castle; the third reached the Lakitu dialogue. None entered. A changing checkpoint, an armed IDM, lower loss, an internally verified map node, or a successful servo action does not show learned student navigation. Prior runs often restarted weights; recent initialization/retry work fixes that process problem, not the learning problem itself.

A conditional effect-prediction prototype was rejected: per-control RLS using geometry, previous motion/action and compressed DINO context had held-out scaled MSE 16.24 versus 12.95 for the table on 269 old-replay transitions across 17 episodes. Its old target labels were unreliable. It was removed from production. This is evidence against that prototype, not proof that history-conditioned prediction cannot work.

## 4. Current runtime versus experiments

Baseline [default.yaml](../couch/configs/default.yaml) and the architecture were left unchanged. The latest live experiments use [control_bootstrap.yaml](../couch/configs/control_bootstrap.yaml), plus the separately recorded unwhitened tracker-matching option.

The committed experiment includes: reset after the standard probe; up to 60 seconds waiting for a grounded goal; RGB primary tracking; area-weighted potential with zero value at zero area; isolated actions; debiased effects; four adjacent half-stick probes; positive-area validity; two-tick unmeasured holds and five measured samples; area-conditioned interruption (`0.01` potential drop with area below `0.95` of hold start), outward-edge guard and UCB coefficient zero; BC horizon 10, gain 0.002, final-area ratio 0.95; caption HER disabled until assessor validation; exact-source visibility labels; current-only high-budget LIVE, full contracts, independent grounding and menu checks; semantic-label validation; and interleaved bootstrap teacher scheduling.

The retry experiment resets normally after 120 seconds continuously without a visible primary target and 300 seconds since reset, a crossing/root event, or a non-soft completion other than `node_reached`. Actor, PCA, replay and learner/teacher processes remain. Seventh fired at tick 4500 and learning continued. Source frames preceding resets are rejected; fresh proposals remained available. Three-timeout shelving did **not** block this run—only one castle timeout occurred. Do not turn that hypothetical into a confirmed issue.

These are declared departures, not a validated replacement architecture. Do not silently promote them into defaults. Do not reflexively apply the next prototype:

| Local artifact | Actual status |
|---|---|
| `runs/control_bootstrap_20260914/servo_settled.patch` and matching `.py`/test | **Unapplied.** Per-control streak excludes early transient/invalid measurements. Four settling ticks with eight held ticks yields five samples. 14 CPU tests passed; CUDA capture, actual eight-tick behavior and a settled replay comparison were not tested. |
| `runs/control_learning_20260914/staged_rgb_scale/` | **Unapplied.** Source-anchored scale search and full-resolution candidate refinement. Three synthetic CPU tests passed; no actual clip comparison or regenerated raw-frame validation. No raw regeneration script was completed. |
| Sandbox area-guard, retry, initial-transfer and proposal-boundary patches | **Already applied** in `2e165b3`. Their old sandbox copies are not pending work. |

## 5. Exact evidence and saved state

All paths below are repository-relative, local and ignored under `runs/`. They remain on this computer. Do not delete or feed owner telemetry/annotations into learning.

| Run | Actual result |
|---|---|
| `runs/painting_20260914/long_gemma/` | Earlier baseline: 38.04 wall minutes, approved 1640, no castle/painting entry. The planned three-hour test was not completed. |
| `runs/control_learning_20260914/grounded_learning/` | Sixth diagnostic: 9,469 ticks, 16.2 wall minutes, training 736/approved 720, actual positive BC, no castle/painting entry. |
| `runs/control_learning_20260914/persistent_learning/` | Seventh: initialized from sixth step 680; stopped by user interruption after 6,002 ticks/625.45 wall seconds of a planned 45 minutes. Training 990/approved 980, 310 new full updates, no anchor restores, final BC zero. Four recorded successes were `node_reached`; no crossing or root event. |

Useful files within each run are `build.json`, `config.yaml`, `source.tar`, `run.json`, `m5.json`, `actor_stats.json`, `learner_stats.json`, `teacher.log`, `replay/`, `pub/`, `checkpoints/`, and owner films/measurements. A stopped open attempt is not automatically a timeout. Some owner monitor snapshots are stale; use final stats and replay lengths.

**Choose weights by what they actually contain:**

- Latest approved inference weights: `persistent_learning/pub/blob-104.bin` and `sidecar-104.json`, **step 980**, with `persistent_learning/pca.pt`. Blob SHA256: `e41569b537b2c17bf6accb1055d588e1ccdde5de69caa827952d016dc9ae5427`.
- Latest full seventh model/optimizer checkpoint: `persistent_learning/checkpoints/snapshot-1789418502821-760.pt`, **step 760**, saved at tick 3077. **No full checkpoint 980 or 990 exists.**
- Sixth full checkpoint used for seventh initialization: `grounded_learning/checkpoints/snapshot-1789417724412-680.pt`, with that run's `pca.pt`.
- The common PCA SHA256 is `b797bea1712a6824a58da149de9514d48a72f545238ae01693b1f58b9c628c0c`. Initial staged/published weights matched source step 680 byte-for-byte; evidence is `persistent_learning/initial.json` and `owner_motor/initial_integrity.json`.
- Matched early steps 20/100 with blobs, sidecars, PCA and configs are under `grounded_learning/owner_motor/early/`. Similar earlier bundles exist in `guided_balanced` and `rgb_axes`.

For decisive motion evidence, use sixth `owner_motor/servo_reconstruction.json` and `effect_decisions.json`; seventh `owner_motor/settling_diagnostic.json`; fifth `rgb_axes/owner_rgb_approach.jpg` and `owner_motor/rgb_credit_compare.json`; and seventh `owner_rgb_frames/trace_1584_2730.jpg`. Grounding/menu query evidence is under `runs/control_learning_20260914/grounding/`. Historical M2 scripted-route frames were used **only for evaluation**, never for learner training.

Validation is bounded: a GPU RGB integration test passed (canonical geometry, old-goal endpoints, single synchronization); focused CPU suites covered control, teacher, memory, rewards and initialization. Latest integration selection had 102 passes plus 12 menu-test failures caused by an incomplete test double; after that fixture repair all 13 menu tests passed. A separate 71-test focused selection passed. Ruff passed. There was **no final complete test-suite run**, no completed 45-minute/several-hour run, and no live frozen-weight comparison. Do not combine overlapping suite counts into a new total or call this a proven agent.

## 6. Operating this computer

- Windows 10; use bash tools and Windows Python `C:/Program Files/Python310/python.exe` (from bash: `'/mnt/c/Program Files/Python310/python.exe'`). Installed torch 2.13/cu126 and transformers 5.13. `rg` is unavailable. No installation is needed for the existing runtime.
- PCI order: 0 = display RTX 2080 Ti; 1 and 2 = RTX 4090. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=1,2` **inside the Windows child environment** for the agent. Actor CUDA0 shares PCI1 with the teacher; learner CUDA1 uses PCI2. Set `SM64_DXGI_ADAPTER=2` for the verified native D3D11 render adapter. CUDA, PCI and DXGI indices are different namespaces.
- For isolated GPU tests, select only PCI2 in the Windows child (`CUDA_VISIBLE_DEVICES=2`, then test CUDA0). Never run those beside the live actor/learner. Do not use the 2080 Ti to hide a third-GPU departure.
- Strict SM64 executable is `binaries/sm64.us.strict.exe`, SHA256 `94662dae49263b7f8f5384a53005397f927f07402ae0073a961c7df1b49a29de`, native revision `9b76826c`. One native process per box. The adapter verifies its manifest and speaks ACTFRAME/QUIT; privileged telemetry remains opaque to the agent. Bridge errors are fatal, not an excuse for silent state reset.
- Models are cached in `C:/Users/Asav/.cache/huggingface/hub`: `facebook/dinov3-vitb16-pretrain-lvd1689m`, Gemma-4-26B-A4B Q4 GGUF plus projector, and `unsloth/embeddinggemma-300m`. Teacher executable: `C:/Users/Asav/tools/llamacpp/llama-server.exe`, localhost:8090. The local `runs/control_learning_20260914/start_teacher.py` and server metadata preserve the working command/device selection. Inspect before reuse; the server is currently stopped.
- Live entry point: `scripts/m5.py RUN SEED MINUTES unwhitened URL CONFIG [INITIAL_CHECKPOINT INITIAL_PCA]`. Initial transfer preserves optimization/model state but starts fresh replay, working memory and validation. It is not exact resume, and old replay is not automatically rehearsed. The fixed PCA must accompany learned weights.
- Frozen evaluation: `scripts/m4b.py RUN BLOB SIDECAR PCA --config CONFIG --seed SEED --minutes 15 --unwhiten-tracker`. Learner, servo and teacher macros are off; teacher goal guidance and confirm/recover remain. It checks unchanged weights. The local `start_eval.py` launcher is prepared, **not executed**. Use matched conditions and distinguish teacher-guided control from teacher-free competence.
- Stop runs through their `STOP` file and allow cleanup/checkpoint writes to finish. Record processes you launch and close them when done. Whole-loop timing must be measured with teacher load; sixth p99 was about 49.5 ms, so the strict original <40 ms gate was not met.

## 7. How the next session should work

Start from the causal learning loop, not a new architecture essay or an inherited bug checklist: what useful prior reaches the fast policy, what intervention teaches an action's consequences, what distinguishes task progress from camera/novelty changes, where credit reaches weights, and how the next attempt uses what was learned. Make those mechanisms coherent across acting, replay, training, publication and memory. Resolve the smallest blocking uncertainties with actual evidence, then implement the complete path and test it. Do not require a separate user decision for every routine implementation choice already authorized here.

Prevent avoidable integration bugs before spending live time: review action/exposure timing, complete-action semantics, target identity and geometry, goal/reset boundaries, reward endpoints and gradient ownership together. Add meaningful regression checks for those contracts and inspect an actual trace. Retain useful experience and learned state; do not keep collecting short unrelated runs from random weights. Measure useful supervision and held-out behavior, not just total updates. Do not weaken gates merely to activate modules.

Demonstrate the full requested progression and show that trained weights improve control under matched fresh starts with assistance clearly identified. Preserve successes and failures, denominators, timings, configs and checkpoints. If a mechanism fails, replace the failed assumption rather than indefinitely adjusting thresholds around one film. Keep working toward the gameplay result; be candid about what remains unproven.

Use this document as the sole current handoff. Historical notes, the prior assessment and previous `AGENTS.md` are preserved in [archive/2026-09-14](archive/2026-09-14/); consult them only for a specific missing detail. Their embedded requests for another assessment and “do not reinterpret the spec” instructions are superseded by the user's mandate above. Update this file when the implementation or evidence changes instead of creating another competing next-session document.

## 8. Current learning-loop implementation session

The user explicitly requested implementation and live demonstration of castle entry, painting entry, boss completion and a Power Star, including improvement retained in weights. This supersedes the earlier cleanup-only sentence in AGENTS.md. The original architecture and default configuration remain intact.

The opt-in [motor_learning.yaml](../couch/configs/motor_learning.yaml) combines settled action-effect identification with teacher control experiments. Each experiment is a full controller action, with unnamed factors released, optional simultaneous buttons, a maximum two-second duration, and no concurrent servo override. LIVE sees the actual preceding experiment's before/after images and executed controls, the current frame, and recent reviewed outcomes. This deliberately departs from the original steering-macro prohibition: a measured servo remains a fallback, rather than the sole bridge from pretrained reasoning to control. The teacher weights remain frozen; adapting its working memory is not claimed as teacher weight learning.

An independent image comparison reviews each eligible executed macro in both image orders. Only agreed physical progress with no damage becomes `clip_labels.kind=2`, attached to exact observation endpoints. Learner BC credits only actions in `[start,end)`, checks exposure against `a_exposure[start+1:end+1]`, and rejects goal/reset/death/pre-PCA violations. Every fifth experiment is withheld from this BC path and area BC. Half the main windows may oversample eligible progress experiments; the other half retains ordinary replay sampling. The experimental recency holdout is 15 seconds; episode holdouts support action NLL, full-action accuracy and non-neutral factor accuracy. BC still reaches ACTOR only, as Appendix D specifies. These labels remain judgments, not proof of successful gameplay.

Settled effects now require four consecutive valid same-control exposure intervals; eight-tick holds supply five settled samples. Ambiguity, mixed controls, loss, zero area, reacquisition and target rebasing break the streak. Early potential-drop interruption waits for settling; edge protection remains. Saved replay comparisons reduced scaled next-step error by 15.1% and 10.7% on 215 and 96 transitions respectively; horizontal direction accuracy was mixed. Evidence is `runs/learning_loop_20260914/settling_replay_comparison.json`. This supports the measurement change, not gameplay competence.

Graceful shutdown now writes the latest full training state, the separately approved rollback state, and an atomic final marker. Initial transfer optionally overlays the latest published student/assessor weights while retaining the older full checkpoint's optimizer moments and EMAs, with explicit provenance. This is hybrid initialization, not exact recovery of missing optimizer state. M5 no longer stops automatically after painting entry. Frozen M4b comparisons reject mismatched conditions and report their actual number of starts.

Preflight: 30 servo CPU tests and 12 GPU/integration checks passed, including actual eight-tick holds, single-sync RGB geometry, action exposure, complete macro authority and reward endpoints. Teacher/macro/admission selection: 62 passed, four skipped. Checkpoint/initialization/evaluation selection: 33 passed; separate owner scoring test passed. Additional learner-side tests are recorded with the run artifacts. No full-suite claim is made. Live and frozen gameplay outcomes are still pending at this entry.

The planned run is `runs/learning_loop_20260914/motor_learning`, seed 1, 60 wall minutes, using seventh-run step 980 model/assessor publication, step 760 optimizer/EMAs, and the unchanged common PCA. Launch metadata lives beside the run. Teacher uses PCI1; actor/learner use PCI1/PCI2, and the native renderer uses DXGI2. Owner telemetry remains scoring-only and does not determine actions, rewards or stop time.
