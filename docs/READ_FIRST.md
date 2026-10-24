# Read before working on the agent

Owner-requested research guidance, 2026-10-23. Read this, then `STATE.md`, then the relevant entries and original evidence in `FAILED.md`. The owner's current instructions and `../AGENTS.md` define the constraints. This guide explains how to work within them; it does not introduce an approval process or ban research directions.

## What we are trying to build

One persistent agent learns games from its own screens, controller actions and a text brief. SM64 is a first test of the same learning mechanisms intended for other games, including real-time opponents and precise action games. A star obtained through a developer-written route is not the result. Neither is an impressive model loss with no better play.

Preserve the owner's ambition and the latest rules: pretrained priors are wanted; the thinker may keep its own experience-derived notes, images and hypotheses; the controller learns and acts while the thinker is busy. No expert gameplay, demonstrations, developer-authored game solutions, privileged training inputs or game-state restores. Natural deaths, respawns and ordinary game restarts are allowed. Telemetry is evaluation-only. Own experience replay for training is allowed; executing recorded action tapes as a substitute for control is not.

The requirement is cumulative competence: continued experience should improve decisions without developers changing the solution between attempts. Same code learning different games, one agent retaining earlier learning, and solving all 120 stars are distinct claims. Test and report them separately.

## Understand both kinds of agent

The coding assistant is an inference model operating through a harness: instructions and conversation enter its context; it proposes text or tools; tool results become further context. Reading this repository does not itself fine-tune the assistant's weights. Persistent files and retrieved memories can inform a later invocation only if the harness supplies them or the assistant reads them. A convincing explanation is a generated hypothesis until checked.

Context is finite and includes instructions, conversation and tool output. Exact capacity and compaction behavior depend on model and harness; do not invent one context length for Fable, Opus, Astra or their subagents. Long tasks can compact earlier context. Treat a summary as an index to evidence, not a lossless transcript. A large nominal window does not establish that a particular fact was supplied, remembered or used. Codex documents [compaction](https://developers.openai.com/api/docs/guides/compaction) and optional file-based [memories](https://learn.chatgpt.com/docs/customization/memories); do not assume another harness has identical behavior.

The history does not isolate which model family caused a failure. It does show a recurring sequence: a plausible explanation becomes code, passing tests become confidence, and a long run starts before anyone checks whether the learner can change the relevant action or receive useful evidence. Assistants can complete the visible coding task while missing the research question. Give a successor the causal question, falsifier, exact active path and evidence that would change the verdict; another confident architecture description is not an answer.

After a handoff or compaction, recover the objective, latest owner decisions, current commit/worktree, changed files, checkpoint parents, running PIDs, experiment command, controls and stopping rule. Read the small current record before reopening the whole archive. Record corrections where future readers will encounter the old claim. Keep operational notes under the run directory; keep STATE's current entry short. Do not repeatedly pour whole logs into context or convert every thought into another design document.

Delegated assistants can reproduce the same mistaken premise. Agreement is not independent evidence. Give independent tasks explicit ownership and a shared interface; require evidence and a check of the actual integration path. Parallelize useful inspection and disjoint work, not dozens of speculative architecture proposals. Do not reset, stash, overwrite or launch against another worker's changing files.

The game agent is different: its learned model/controller weights really are updated by training, and its own notebook supplies persistent experience to System 2. The owner's requested approximately 15-second history/prediction is a target, not a description of every active path: ordinary Dyn currently sees three frames and predicts 20 ticks (about 0.3 s / 2 s at 10 Hz). Player samples four frames across roughly 15 seconds. Separate WM/CRL paths encode longer histories. None of these is the coding assistant's language context, and a configured history length does not prove that useful information survives in learned state.

## The current experience-to-action path

Read the exact launcher; names and flags do not establish which path runs. At the October 23 audit:

1. The adapter supplies frames and executes pads. `perception/encoder.py` supplies DINO features. `motor.py` contains Foot/Flow/Dyn, coherent action chunks, the planner, labels, Store and Study.
2. The thinker and its notebook (`player.py`, `review.py`, `chain.py`, `scripts/route.py`) supply intentions or experience-derived waypoints. The tracker/identity path and `loop.py` can alter the active goal and propose program families.
3. `scorer.py` forms/ranks action candidates using Dyn, CRL or WM-policy components. `play.py` combines goals, permissions, programs, overrides and the selected pad. Inspect the FINAL executed pad, not only the actor output.
4. Own visual outcomes and judged events enter the Store. `crl.py`, `wm.py`, `wmp.py` and their trainers learn from sampled windows. Reloading a checkpoint matters only if the changed component influences the selected, executed action.
5. Recorder frames and event logs supply the thinker's later reflection. Verify that the relevant frames actually arrive and are aligned to their boxes, actions and timestamps.

Button authority is path-dependent: ordinary planner proposals obey an explicit pointer `use` list; an empty list means walking only, while `None` means no restriction. The distilled Head and chain defaults now use `None`: a target location must not silently forbid the learned controller's buttons. Live System 2 retains its explicit list, including on edge instructions. Updating a tracked target must preserve permissions. Programs, temporary families and explicitly enabled experiments have separate authority. Do not conclude that every button was blocked, or globally disable those paths to repair one mask.

Legacy `policy.py`/`learn.py` and the newer controller coexist. An implementation elsewhere in the tree is not evidence that the active runner uses it. The current drive runner is SM64-specific, despite a broader adapter registry; cross-game competence remains to be demonstrated.

## What the failures actually teach

| Repeated failure | Evidence | Working lesson |
|---|---|---|
| Orchestration outran learning | AUTODIDACT: 684k observations, 93 updates in five hours; see FAILED, Whole architectures | Trace the learning path before expanding infrastructure. |
| Reviews missed lost competence | `9edb85e:docs/STATE.md`: after extensive reviews, removing the base navigator produced 0/210 course entries | Preserve a frozen behavioral baseline and run the exact launch path. |
| Incorrect temporal credit | `25ddd06`; FAILED, Credit: about 55 hours used misaligned advantages; fixing it alone did not improve the live gate | Verify action/frame/reward alignment and the contribution of each action, not gradients alone. |
| Scene prediction passed as decision competence | FAILED, The rule these entries teach; WM raw screen foot targets versus camera-compensated navigation | Check alternative-action rankings and then behavior. A low prediction loss does not establish a useful planner. |
| Some learned button proposals were masked | `play.py` permissions, `motor.Planner` masks, program/forced-action overrides | Separate not proposed, masked, interrupted and executed-but-failed. |
| The wrong surrogate was optimized | S4 real-outcome arm took less harm and approached the guarded goal less often | Harm avoidance and expectation confirmation are not automatically objective progress. |
| Huge runs contained little relevant practice | `runs/s5/loop/RESULT41.md`: nine arrivals, zero judged true-target attempts, about 351k policy updates | Count informative encounters and contrasting outcomes; frames and updates alone do not measure practice. |
| The thinker lacked decisive evidence | Run41 target sheets blank in 24/24 calls; run42 still blank in 10/10 after a recorder fix | Inspect actual thinker inputs; a passing synthetic test can miss the semantic failure. |
| Evaluation contaminated the learner | PROTO seeds from diagnostic placement; `proto_gate.py` used telemetry truth to choose live thresholds | Audit data, thresholds, model selection and inherited checkpoints, not just runtime inputs. |
| Incorrect conclusions survived corrections | `runs/s3/MINED_SYNTHESIS.md` retracts the 0/144 alive-arrival claim repeated in FAILED | Correct the prominent record and link the superseding evidence. |

These are conditional findings. Some earlier systems learned useful navigation or controls; some earned stars with forbidden hand-written scaffolding. Do not call those equivalent. Record a verdict as supported positive, valid negative, insufficient evidence, invalid experiment, constraint-incompatible, or superseded. A broken implementation is not a refutation of RL, hindsight, world models, hierarchy or pretrained priors. Revisit an idea when the mechanism, evidence or conditions materially change, explaining what changed.

## Make a defensible experiment

Start with one unresolved causal question and the smallest change that can answer it. Before a run, write its hypothesis, expected outcome, subjective odds, maximum compute/time/token budget, relevant-event forecast, control arms, evaluation distribution and stopping rule. Include a stop for insufficient exposure; do not wait forever for a success gate that cannot receive enough attempts.

Trace at least one real example through observation -> proposed action -> executed action -> delayed outcome -> stored row -> sampled target/update -> changed choice. Check coordinate frames, units, action delay, episode boundaries and missing labels. Count loss coverage in the states where play fails: recording experience does not mean the sampler or targets let the model learn from it. In the October 23 collection, motion labels required a standing endpoint and all 53123 sustained-neither windows were excluded from continuation. Use focused tests for meaningful invariants and an integration smoke of the actual command. Tests establish mechanics, not learned gameplay.

Keep the repaired implementation identical across learning and control arms. Separate a code-fix gain from an experience gain. Use a frozen parent and an appropriate shuffled control, with matched initialization, budgets, action permissions, thinker protocol and relevant data access. Check that shuffling actually changes the signal without destroying unrelated inherited skill. Split by independent bodies/runs/seeds as appropriate; adjacent frames are not independent trials.

Report frozen checkpoints on new seeds with thinker on and off, alongside retention of earlier competence and the real-time deadline. Define what remains available when the thinker is off, including its already-written memory. Examine ordinary play and failure/success contact sheets, not just chosen highlights. A one-event bootstrap interval cannot establish high reliability. Label exploratory analyses and historical comparisons; changing several things at once cannot isolate their individual effects.

Record wall time, simulated game time, body-hours and learner updates separately. A lock-step training run is not a real-time deployment result. Measure throughput only when it does not interfere with live work. Stop only owned PIDs; preserve the game save and learned state.

## Preserve information without preserving mistakes

Record artifact parent paths/hashes, training sources and relevant launch settings. A preregistration records intent, not proof of execution: resolve conflicting prose with original commands, files and tensors (f3's stated parent was f1; its launch and weights establish f2). Diagnostic models and placement-derived examples may inform diagnosis but must not enter a claimed compliant learner. Evaluation telemetry must not set learned labels, live thresholds, rewards, goals or runtime parameters. Removing a dataset from a later command does not cleanse an inherited checkpoint. Preserve such artifacts explicitly as diagnostic; use a traceable clean ancestor for compliant experiments.

A learned sensor or VLM verdict can be wrong systematically. Validate it on the actual candidate distribution, including negatives and off-screen cases. Repeated similar looks are not automatically independent confirmation. An auxiliary loss can teach perception or control without being game reward; keep its purpose explicit. A better surrogate score needs a gameplay check.

Trace a bad thinker decision separately from its execution. In two October 23 dialog stalls, six fresh responses prescribed walking with no buttons and five claimed success despite unchanged dialog-visible source frames. No requested dismissal was lost. A busy thinker, plausible notes and self-reported success do not establish perception or closed-loop correction. Inspect its actual inputs, decision and resulting pixels before attributing failure to latency or motor control.

Preserve weights, optimizer state, replay, agent-written memory and ordinary saves across continuation. Fork controls without overwriting the parent. If a compatibility or provenance problem requires a new descendant or clean ancestor, state what is retained and what is excluded; never quietly restart learning from zero.

## Keep the research open

Use judgment and take authorized action. This file is not a demand for permission at every step, endless audits, or a fixed architecture. A developer-written default is not an owner constraint; missing button instructions must not silently become a restriction on learned actions. Generic engineering choices are hypotheses to measure; game-specific answers must not be smuggled into them. Do not infer a ban on useful priors, the agent's own notes, self-supervised targets, imagined practice, search or reusable learned skills.

No assistant can certify universal learnability from a code review or promise all games on this compute. The owner should receive measured progress and candid uncertainty, not another declaration that every ceiling is closed. When a result is negative, identify whether the method failed, the implementation failed, or the experiment could not answer its question. Preserve what worked and make the next experiment more informative.
