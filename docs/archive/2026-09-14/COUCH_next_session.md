# Fresh-session handoff: why COUCH has not entered the castle

2026-09-14. The user ended implementation and live testing and requested an independent reassessment for the next session. This document records findings, not a replacement architecture. Read the complete `docs/COUCH_agent_architecture.md` before deciding changes. It remains the implementation source of truth; its effectiveness is an empirical research question.

The objective remains an agent that learns unfamiliar 3D games through frames, a controller and a brief, on two RTX 4090s at 10 Hz. Learned competence must reside in weights. No human routes, gameplay demonstrations, privileged state, or savestates inside the agent. Owner-side telemetry and visual judgments in these diagnostics must never become training labels. The immediate behavioral target is entering the castle and then a painting, followed by evidence that practice improves autonomous performance.

## Status and what the evidence establishes

All session-owned gameplay, learner, teacher and observer processes are stopped. No runtime changes were made during the final forensic audit. The latest run, `runs/painting_20260914/long_gemma`, ended at the user's request after 22,568 ticks / 2,256.8 game seconds / 38.04 wall minutes. It had **zero castle entries and zero painting entries**, in both the owner scorer and the agent's verified events. Its 30-minute castle gate failed. The planned three-hour test was not completed: `m5.json`'s false `verified_painting_within_3h` must not be presented as a completed three-hour failure.

There is **no demonstrated positive behavioral learning curve**. Updates, valid JSON, lower tracker loss and better throughput are real measurements, but none establishes learned approach or traversal. Conversely, these short, partly repaired runs do not establish that no version of the architecture can learn. The next session must identify whether the current learning problem supplies usable supervision and causal feedback before assuming that more training will fix it.

The user noted the large code addition this session. Treat that as a reason to simplify and prioritize causal evidence, not to defend implementation volume or add another layer for every symptom.

## The castle visible at two seconds in the video

The user was right. The castle is plainly visible at video 2 seconds in `owner_review/long_gemma/long_gemma_last60s.mp4`. That maps to replay tick **17162**, wall 1741.937 seconds. The active goal was **frontier instance 17, “reach place 11”**, with **no visual target**, and the actor owned the action. It was not executing an accepted castle-entry instruction.

| Tick | Current image and response | Consequence |
|---|---|---|
| 17067 | Partial castle visible; teacher named the entrance but selected H5 over the bottom-right HUD/wall region. | Forward-for-three-seconds proposal was shelved. |
| 17143 | Green hill view, 1.9 seconds before the user's moment. Teacher invented an entrance at A1 over the top-left HUD/tree; reply took 7.578 seconds. | Another shelved forward proposal. |
| 17162 | Castle clearly visible in the user's video. | Frontier goal, target mask zero, policy-owned action. |
| 17327 | Current teacher image clearly shows the castle front. Teacher named the entrance but selected D3 over Mario's head/foreground. | Wrong target plus a shelved forward proposal. |

The teacher sees six sampled recent frames, the current frame and remembered thumbnails, rather than every 10 Hz frame. The user's moment was not the current image of the in-flight request. Other actual teacher images did show the castle, so asynchronous timing is only part of the explanation.

Castle-entry schema 2 had its third timeout at tick 10610 and was shelved until 19610. A renewed visible opportunity did not override that 15-minute cooldown. Removing it alone would still leave bad targets and largely unconditioned forward advice. No counterfactual execution was tested.

The failure is the gap between recognizing a castle in language and obtaining effective control: unreliable target grounding, delayed advice, rejection of renewed opportunities, and no demonstrated independent approach skill. See [the exact trace](../../../runs/painting_20260914/owner_review/long_gemma/castle_visible.md) and [four source frames with reconstructed selected cells](../../../runs/painting_20260914/owner_review/long_gemma/castle_visible_trace.png). The frames are not a complete archive of each original multimodal request.

## Major issues, ordered by their connection to learning

### 1. Teacher supervision is often semantically wrong

All 194 long-run LIVE replies were valid JSON. This says nothing about correctness. In the pointing probe, 14/20 proposals selected the bottom-right region; the camera HUD icon was labeled “Goomba enemy” and could pass appearance coherence. The HUD schema contains lives/stars but omits that icon, so the overlap guard cannot exclude it. Earlier corrected-run checks found 0/8 sampled entrance targets on a visible entrance. The exact video trace supplies current-run examples.

The teacher's words, pointed region, current scene and action suggestion must be evaluated separately. There were 137 proposed forward macro entries, versus two right and two forward-right entries. These are proposals, not executed actions: tracked-target stick macros are suppressed by the spec. Correct control names also did not imply effect knowledge: A/B/Z were labeled “no visible effect,” and the first menu-clear attempt timed out despite unpaused current frames. The menu guard depends on IDM arming, which never happened here.

Recorded Qwen comparisons do not supply a demonstrated replacement. With its measured native image budgets, only 1/4 frozen LIVE targets matched the claimed feature; increasing current-image tokens left 1/4. Thinking reached 2/4 but completed replies took 27–50 seconds and the absent-object case timed out at 69.5 seconds. These tiny offline samples justify uncertainty, not a universal model ranking. See `teacher_qwen_compare/findings_cap560.md`, `findings_cap1120.md`, and `findings_thinking.md` under the run root.

**Research question:** how can slow semantic priors become grounded, temporally valid, learnable control objectives when the teacher itself misidentifies regions and scene state? More consistent imitation can reinforce its errors.

### 2. Tracker persistence and its reward are not validated physical progress

The approved unwhitened matching experiment reduced lost ticks from 72.67% to 12.98% in matched 15-minute diagnostics, with no entry in either. The latest run had 7.02% lost ticks among 12,860 active-target ticks. Yet **38.6% of nonlost target ticks had zero area**, with positive potential (median .168, maximum .496). Confidence uses a .5 threshold, extent uses .6, and centering remains rewarded at zero area. The actor, servo and macro guard can therefore treat a degenerate extent as a tracked target. This is a conflict to resolve in the specified signal, not a proven coordinate implementation bug.

Unwhitening changes similarity geometry while retaining the original thresholds. It can preserve a wrong correspondence and increase apparent extent. It remains a labeled §4.4 experiment; stored features, templates, replay and student inputs remain whitened. Do not silently promote lower loss to calibrated confidence or successful navigation.

All 100 audited post-bootstrap templates exactly reproduced from their recorded source features and boxes. Query-to-commit age was p50 6.85 s, p90 7.9 s, maximum 13.1 s; four exceeded the ten-second feature ring. Exposure alignment and override behavior-log-probability checks passed. The measured semantic and confidence failures are more strongly supported than a frame-index or box-axis bug.

**Research question:** does the local objective distinguish moving the body toward a real target from camera motion, appearance changes and false matches, while still supplying dense useful gradients?

### 3. There is no demonstrated motor bootstrap or increasing policy competence

After the probe, 1,338.3 seconds were fully actor-owned, 752.8 servo-assisted and 15.7 injected. A pretrained visual encoder and a language teacher do not constitute a pretrained motor policy. Earlier diagnostic starts reset student weights; they are not one accumulated training history. This fixed run reached approved step 1640, with the 1,000-update warmup first observed complete around 23 game minutes.

The servo has actual authority, but its usefulness is weakly established. In clean positive-area one-second spans, both centering and area improved in 19.1% of actor spans and 25.2% of servo spans. These are correlated, nonrandomized image-space observations on different states, not a causal controller comparison. Its per-control mean effects pool target geometry, body orientation and camera regimes. Camera measurements were especially sparse, and many control-effect candidates ended at zero area. Actor buttons can also interfere with nominally isolated servo controls.

The latest IDM never armed. Final nonneutral stick accuracy was 14.58%, below the exact held-out majority-class baseline of 20.93%; selected C_UP accuracy was 36.41%, below a constant-tap baseline of 91.28%. An earlier baseline audit found 10.52% held-out nonneutral stick accuracy but only 3.51% balanced accuracy; predicting the most common training movement class scored 25.55% on that holdout. Inputs were finite and action exposure matched. Passing a multiple-of-uniform-chance threshold did not establish useful control recognition. Do not relabel this as an unresolved action-offset bug.

**Research question:** what experience, representation, objective and action timescale can learn reliable goal-conditioned control in the available hours? Test that mechanism before assuming an unconditioned effect table plus sparse actor rewards will supply it.

### 4. Positive credit and independent assessment evidence are extremely sparse

Of 24 attempts, 12 timed out, ten were superseded, one remained open, and one succeeded: frontier “reach place 17.” That is the only ledger completion. All 36 VERIFY replies were “no.” There were no verified crossings, root increments or death events. Of 19 completed RETRO pairs queried in both orders, preference agreed in seven. Only 14/212 clip-label rows had usable within-clip judgments: 12 same, two farther, zero closer. Many missing rows are LIVE labels that do not ask `within`, rather than parser failures. LIVE also supplied partial/achieved labels without verified traversal.

Skill replay ran 685 batches from the one frontier success; this is not 685 acquired skills. Final grounder IoU .159 was measured on only 21 labeled held-out frames. Intent cosine .884 came from three held-out switches; eligibility needs 50. Kappa had 18 held-out negatives and no validated threshold. Pair accuracy was logged as zero without its evaluation denominator; distinguish an empty usable holdout from universal prediction failure. Anchors sampled the narrow observed success distribution, not established castle skills.

Self mode stayed off. Imagination weight and imagined updates stayed zero; final action-sensitivity ratio .952 did not meet its .8 gate, reward log-loss improvement was 5.12% against a 10% requirement, and the holdout had zero goal-event base entropy. QH was uncalibrated. `H_eff=12` means 1.2 seconds of feature prediction at 10 Hz, not useful planning. The first assessor-version refresh at step 2000 was never reached. Gates should not be weakened simply to make modules run. Determine whether the preceding system can generate the independent evidence those gates require.

**Research question:** what genuinely new information reaches the weights, which trajectories receive credit, and can useful behavior improve without a verified positive task event? Audit reward decomposition, label dependence and replay distribution, not just aggregate loss.

### 5. Memory and goal management can leave the agent without useful intent

There were 3,542 post-probe ticks without an active goal. In one 2,130-tick interval only its boundary tick had a goal, despite 604 node changes. The specified frontier supply had exhausted eligible nodes; no root/nonplace success supplied returns, `nocontrol` was zero, and student candidates were ineligible. A new frontier activated correctly when a new node appeared. This is not a demonstrated missing candidate call: the current predicates permit the empty state.

There were 36 shelved LIVE proposals, 19 node-4 proposals rejected at zero/one hop, and 21 invalid keeps. Conversely, text clustering allowed another entrance schema while the first was shelved. The combination can both block a new opportunity and admit the same failure under different words. Narrative patches happen before contract guards, so rejected proposals can reinforce unverified place interpretations. Only one STRATEGY response was accepted, after 30 minutes; it retained the entrance/enter/painting plan. Two later valid replies were rejected for repeating schemas.

The map ended with 53 nodes. Owner-only position assessment found broad node assignments: median distance from an assigned node's median physical XZ position was 1,139 game units, p90 2,992. This challenges spatial coherence but does not isolate appearance aliasing, view grouping or command-based camera gating. It is not a license to feed coordinates to the learner. Map-node completion alone is weak evidence of physical navigation.

**Research question:** how should remembered failure be reinterpreted when conditions change, and how can the agent maintain a useful experiment when teacher contracts, frontier supply and student eligibility all fail? Evaluate whether these map abstractions support the planning the objective requires.

## Confirmed remaining implementation and observability gaps

These are separate from the research questions. Fixing them is necessary for their specified functions, but is not evidence that castle entry will follow. Line references describe runtime commit `4162fee`.

| Gap | Evidence and effect |
|---|---|
| LIVE narrative is not promptly published | `couch/runtime/teacher_loop.py:884` patches memory; the file is saved only on accepted STRATEGY at 743 or shutdown at 1081. Actor reads the file at `actor.py:288`. Live place/hazard changes therefore do not promptly reach the map; first accepted STRATEGY was after 30 minutes. |
| Schema table is published only at shutdown | `teacher_loop.py:1082` saves it; `actor.py:297` reloads `schemas.json`. Fresh live actors lack the current table for nearest-schema candidates and self TTLs. Student ineligibility limited the effect here. |
| Schema statistics have no runtime update | `couch/memory/schemas.py:66` defines `SchemaTable.update`, with no runtime callers. All five saved schemas had zero attempts, successes, duration and root reward despite 23 closed attempts. |
| Narrative ledger events are not wired | `Ledger.hazard_tag/place_name` at `couch/memory/ledger.py:132` have only test callers. Direct map mutation does not produce §6.2 typed events for actor/learner memory. |
| Narrative budget is characters, not tokens | A 2,400-character approximation and per-field caps truncate strings. Exact-token fixtures discarded 13/16 places yet still used 613 tokens, or reached 1,044 tokens. The complete adapter brief separately reaches LIVE. Resolve the fixed-budget/preserved-memory tension explicitly. |
| Full non-LIVE responses are not retained | `teacher_loop.py:638` truncates logged results to 200 characters. Rejected STRATEGY/RETRO bodies cannot be fully reconstructed. This is logging loss, not invalid server JSON. |
| HUD accuracy milestone is not measured | No held-out HUD accuracy metric establishes the specified 95% milestone. The 34 persisted raw labeled frames and 1,685 HUD training batches are different quantities. |
| Full runtime recovery remains incomplete | Learner snapshots/restart exist; complete actor/teacher recovery and exact RNG/prefetch continuation do not. No game savestates are involved or authorized. |

HUD crop parity was repaired and raw inputs retained, but this run supplies no positive death/root detection coverage. Held-out assessor, self-mode, recovery and forgetting gates require evidence beyond their existence in code. Recheck the complete current implementation against §§13.1–13.3 and Appendix D; the historical AGENTS.md unbuilt list is not a current audit oracle.

## Performance, hardware and work already verified

Whole-run actor timing was p50 22.30 ms, p99 41.25 ms with two lag ticks, including startup/probe effects. The strict p99 <40 ms target was not met. There were 341 swaps, maximum 2.82 ms; not every swap met <1 ms. These misses matter but do not explain away wrong goals or targets.

The final stopped-replay learner profile improved ordinary throughput from .916 to 1.290 updates/s through exact CPU sampling/cache changes. Including the periodic first anchor/graph-capture step it averaged .891/s. Preparation remained the bottleneck (735 ms sampling, roughly 398 ms GPU kernels, overlapped). This is below the configured 3/s cap and is distinct from the 1,685 live full updates, averaging .738/s over the complete run. Approved step advanced from 600 near minute 15 to 1640 at stop; two anchor restores undid 40 updates, not a publication freeze. The overfit monitor tracks feature reconstruction, not policy competence or teacher-label truth; its healthy ratio does not clear those concerns. Plasticity intervention did not trigger or reach its 10,000-update baseline.

Repaired earlier in this session: CONTROLS context/vocabulary, LIVE Set-of-Mark fallback, macro-name/keep guards, currently-observed-tracking macro suppression, camera-role/reacquisition contamination, provisional-death correction, HUD raw-crop/schema joins, self-mode audit wiring, checkpoint/plasticity paths and exact replay preparation optimizations. Their details and bounded tests are in [session decisions](session_20260914.md). Do not assume their old symptoms remain the explanation; do not assume focused tests establish end-to-end competence.

The native renderer is **Direct3D 11**, not OpenGL; the earlier diagnosis was wrong. The strict build now selects DXGI adapter 2 with `SM64_DXGI_ADAPTER=2`. The actual D3D device was verified as RTX 4090, LUID `00000000:0000D5CB`. DXGI, PCI and CUDA ordinals are different namespaces. NVML also shows a display context on the 2080 Ti; that was not used as proof of the selected render device. The Windows per-executable preference experiment was restored. Keep this hardware provenance when relaunching.

- Runtime commit: `4162fee982e5c55f790e676e7981842df7b11768`, branch `codex/painting-20260914`.
- Evaluation-only follow-up: `979caaa`, adding `scripts/m4b.py` and its CPU tests; long-run runtime source did not change.
- Native submodule: `9b76826cd8987581bd94a5a0ae9dec0558b3d1da`, branch `codex/dxgi-render-device`.
- Strict executable SHA256: `94662dae49263b7f8f5384a53005397f927f07402ae0073a961c7df1b49a29de`.
- The native port remains a reported substrate deviation from the spec's named emulator. The only newly approved tracker deviation is unwhitened cosine matching. No live Qwen/high-budget/thinking change was adopted.
- Source archives, `build.json`, executable manifest and hardware evidence pin each run. No pushes were made.

Validation was staged: an earlier full suite finished with 410 passed and one test-double failure, followed by a corrected 16-test selection. Later focused suites, 13 adapter tests including a real boot, native selector checks and nine M4b CPU tests passed; Ruff passed on the changed code. There was no final full-suite rerun after every later change and no live M4b evaluation. Do not report an unrun complete green suite.

## Preserved evidence and a behavioral comparison still to do

All paths in this section are relative to `runs/painting_20260914/` unless stated otherwise. Files under `runs/` are local ignored artifacts; keep them on this machine. Published weight hard links preserve immutable blobs before normal retention deletes earlier names. They are learned model state, not game savestates.

| Artifact | Purpose |
|---|---|
| `long_gemma/{m5,run,learner_stats,teacher_report}.json`, `teacher.log`, `replay/` | Final outcomes, timings, labels, attempts, actions and source evidence. |
| `owner_review/long_gemma/castle_visible.md`, `castle_visible_trace.png`, `long_gemma_last60s.mp4` | Exact answer to the user's video question. |
| `owner_review/long_gemma/measurements.jsonl` | Thirty-second snapshots of live stats and published sidecars. |
| `owner_review/long_gemma/weights_15min.bin` and `.json` | Immutable approved step 600 publication. |
| `owner_review/long_gemma/weights_stop.bin` and `.json` | Immutable approved step 1640 publication, version 341. |
| `owner_review/long_gemma/early/` | Full learner checkpoint at tick 9129, step 600; fixed PCA. |
| `owner_review/long_gemma/final/` | Last retained full learner checkpoint, tick 21142, step 1540. This is earlier than the step-1640 stop publication. |
| `owner_review/long_gemma/hardware.json` | Native device verification, model/server launch and binary provenance. |
| `owner_review/teacher_manager_handoff.md` | Detailed teacher/manager findings and source lines. |
| `owner_review/long_gemma/perception_handoff.md`, `.json`, `perception_details.json` | Tracker/control audit, counts, latency, owner-only spatial assessment. |
| `owner_review/long_gemma/learning_handoff.md`, `learning_audit.json` | Learning signals, exact IDM null baselines, optimization budget, gates and unperformed evaluations. |
| `owner_review/control_quality.md`, `teacher_target_comparison.png` | Paired diagnostic behavior and grounding evidence. |
| `baseline/diagnostics/idm_cpu_audit.py` and `.json` | Recorded-data IDM accuracy, baselines and input/label checks. |
| `learner_profile_bootstrap/comparison.json` | Final recorded-replay performance profile. |

`scripts/m4b.py` supports a fresh game and working memory with fixed approved weights/PCA, teacher goal guidance on, learner off, teacher macros off and servo off. Confirm/recover remain. It checks unchanged weights and records source/hardware hashes. Its 15-minute wall timer includes startup and the standard probe. It has nine CPU tests, but **has not been validated live**. Five-start aggregation and a matched early-versus-late behavioral comparison have not been completed. This evaluator is not teacher-free and must not be labeled as such.

A later session can compare the preserved step-600 and step-1640 publications with the same PCA and evaluation protocol, after reviewing the evaluator. Compare goal-conditioned motor behavior and actual traversal across multiple starts, distinguish scaffolding-assisted outcomes, and record uncertainty. Neither an isolated success nor another failed short run establishes a learning curve. Do not launch this automatically as part of closing the present session.

## Starting prompt for the next session

> First read `C:\Users\Asav\.claude\projects\C--Users-Asav-source-repos-agent\memory\coding-style-hotz.md`, then the entire `docs/COUCH_agent_architecture.md`, then `docs/COUCH_next_session.md` and its decisive evidence. Take an independent look at the actual implementation and the learning problem. The last session produced no castle/painting entry and no demonstrated improvement with training; it stopped after 38 minutes at my request. Do not treat code volume, lower losses, valid JSON or working infrastructure as intelligence.
>
> Explain which observed failures are implementation bugs, which follow the specified design, and which remain untested. Think at the level of representations, action-conditioned dynamics, policy learning, reward and credit assignment, partial observability, supervision reliability and sample/compute budgets. Trace how correct actionable information could reach the weights from the actual data we collect. Challenge unsupported assumptions, including the assumption that more training or another teacher automatically solves the problem. Use primary research if useful, but connect any proposal to a falsifiable mechanism and our hardware rather than a list of fashionable components.
>
> Prioritize the smallest set of changes or experiments that can establish reliable grounded control and a measurable learning curve. Use recorded evidence first where it can discriminate hypotheses. Preserve the original objective: general architecture, pixels/controller/brief only, two 4090s, 10 Hz, no human routes/gameplay demonstrations, no privileged state or savestates in the agent, and competence retained in weights. Keep architectural departures explicit; the spec remains the build reference and unwhitened tracker matching is the already approved labeled experiment. Simplify where possible. Entering a painting would be encouraging, but even that would not prove the full cross-game architecture. Be candid about uncertainty and do not promise that an unvalidated research design is guaranteed to work.
