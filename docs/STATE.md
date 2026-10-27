# State (core, 2026-10-27, goal-learning comparison running)

Read AGENTS.md and lab/QUESTION.md. Q3 remains proposed; instruments cannot pass B1. No charter/question changes. No learned policy has a recorded star.

## Request and resources

- Owner asks for goals learned from own play, better gameplay with more compute, and the first star, without routes or human judgments.
- Authorized absolute Codex ceiling:80percent; latest measured69 at18:24. Do not raise it. Owner also authorizes Claude or local RTX models. Claude CLI uses existing claude.ai authentication; actual haiku alias is claude-haiku-5-5.
- One builder plus reviewer `/root/reviewer`. No restores, placement, human gameplay data, or telemetry in learning. Keep every learned state and ordinary save. Owner pushes commits.
- A full longer programme under proposed Q3 still needs proper authorization. Do not relabel it as an instrument to bypass ratification.

## Active comparison

- Q3-goal-gameplay-read launched18:07:48 local, PID2588509, immutable commita0a9ca4e81eb.
- Directory: `runs/lab/Q3-goal-gameplay-read/20261027-180748/`. Prior+middle8bodies each×20min, then final+shuffled8each×20min, then prior_off+final_off8each×5min. Expected finish about18:55 local. Stop only broken instrument/resource/constraint breach or2hours, never interim gameplay.
- Same new seed527211, same sealed notebook, Claude Haiku5.5 in all thinker-on arms; controllers alternate GPUs0/1, fleet GPU2. No training or timing benchmark beside the read. Programs off; no thinker-written controller exists.
- Primary: water exits per actual water body-hour, nominal50percent gain vs both controls and a later-checkpoint gain. Report castle before firstdeath, room/course access, deaths/timealive and stars separately. Water escape is not winning.
- Nominal sizing at R085 rate123.84/hour and50percentwateroccupancy gives165events/arm; actual exposure/body clustering may make this UP. Final-vs-shuffled is contemporaneous; prior/middle precede it, a service-window confound. Terra supplied training feedback; Haiku supplies all frozen proposals, an explicit provider shift.
- Prior/middle finished18:28 with source=start=end and exact notebooks/Skills, all98/194choices reconstructed,0pad mismatches across1016/1841planner decisions;102/207actualHaikuanswers,0errors. Both arms chose candidate0 every time, so any difference there cannot establish learned selector benefit. Final/shuffled are running; start hashes match and minute2 timing/pad checks pass. No evaluation telemetry read yet.
- Earlier broken partial read at175649 is retained and excluded: R147 BR, frozen hash hook was in training-only start. Repaired at prepare(tick0), R14830tests; R149 native2min source=start=end hash,33valid answers,28choices, no state/notebook mutation. Do not merge the old partial read into the current result.

## Goal evidence and retained state

- R137 PP native mechanism:4min+3.017min×8bodies, cap64→66.241choices,210grades:183unknown progress,25unchanged,2backward,0forward/objective events.27usable rows;16initially fitted,11pending. Four greedy preferences changed, three executed. This is limited avoidance, not learned winning.
- All old Body/pointer weights, optimizer,70879replay rows and word prefix remain exact. Exact attempt images and actual pad delivery audited; see `lab/cards/Q3-goal-control-native.trace.md` and the run's reviewer_audit.py/reviewer_final.json.
- R144 completes the11pending neutral observations: `runs/lab/Q3-goal-finalize/20261027-174542/final.pt`,27fitted/0pending. All old checkpoint fields and rows exact. This is finishing retained work, not new experience or checkpoint selection by gameplay.
- Canonical lifetime is still `runs/lab/Q3-point-learn/20261027-043820/learn/learner.pt` with27rows/16fitted/11pending. After the read, atomically copy R144's full checkpoint there so continuation does not lose completed work; retain all immutable sources. Original directory,n8,seed36001,cuda:0/cuda:0,xp0.05,0.05,replan3 and ordinary save/notebook must persist.
- Immutable pre-goal baseline q3_goal_parent: `runs/lab/Q3-goal-control-native/20261027-171118/sealed/parent.pt`, SHA b8402a78dcebd16fedafaabfef5d6164149c54f741a9bcc23fb46d869d05986a; sealed notebook beside it. Native middle/final snapshots remain under171118.
- Separate motion lifetime remains `runs/lab/Q3-motion-native/20261027-142927/native/learner.pt`,16581rows/16576fitted/5pending,n1seed641330,cuda0/cuda1, motion steering enabled. Current goal instrument uses the retained pointer/Dyn navigator, not the motion-practice controller. Neither state replaces the other.
- Original210grades also include59worked=yes,25partly,126no. A seeded12positive-clip audit shows plausible approaches/surfacing but several loosely specified movement goals. Completion is not objective utility. No audit judgment entered training. Sheets and perbody counts: native171118/completion_audit/.

## Local and Claude models

- R138 BR local sampler lacked nvcc; VLLM_USE_FLASHINFER_SAMPLER=0 repaired launch. Qwen3.8-27B-FP8 loads28.51GiB onGPU2 from `/home/yezus/models/Qwen3.8-27B-FP8` with `~/venvs/vllm/bin/vllm`.
- R139 VN:32valid reconsiderations of own exact clips,15forward/16backward/1unchanged, but false pit/death/arrival claims. None fitted. Retained under Q3-goal-local-replay/20261027-172643. All local servers stopped.
- R141 BR Claude probe transport format; repaired stream input/output. R142 VN neutral endpoint sense:24valid answers,22equal/1unknown/1last;8/8identical pairs equal,6/8reverse pairs consistent, no objective events. No labels fitted.
- R140/R143/R148 validate async encoding, provider continuation, zero-Codex-budget loading, Claude model/error metadata and frozen lifecycle. Current providers codex|claude|local; active provider/model saved separately from old lineage manifest. Local/Claude do not poll Codex or consume its points.

## Implementation and pending repair

- `couch/agent/goals.py`: persistent contextual ridge selector, visual context×goal text, independent alternatives,25percent randomized training choices, logged propensities, matched outcome shuffle. Whole-attempt grades; completion/progress/objective_event distinct. Selector keeps rows,batches,weights,statistics,pending and RNG.
- Main Body supports goal-select learn|prior|shuffled, off keeps old behavior. Goal mode pauses old head/pointer fitting while preserving their state. Unknown progress does not train. No Ledger/coin/star-head payment. Explicit thinker-cap amendment remains bounded by owner ceiling.
- `scripts/goal_read.py` requires unchanged start/end hashes in every frozen arm, reports exposure/latency and body bootstrap. Zero-event bootstrap[0,0] is not population precision.
- Working-tree repair (not executed yet): explicit evidence-bearing objective_event with forward/unknown progress can enter reward, including preboundary clips after a fade resolves as nondeath arrival. Arrival alone never pays; identical clips, contradictory grades, death/reset/unread fades remain excluded. Reviewer is writing independent tests. Run only after active real-time read ends; current frozen code is unaffected. No actual star/event has occurred, so this is credit wiring, not a validated objective sense.
- Q3-goal-objective-check is queued after the read;25independent lifecycle/falsifier tests plus regressions. Goal mode no longer requires scene novelty to offer a nondeath fade, and an objective target can trigger a partial background update. No tests executed yet.
- Q3-goal-completion-probe is queued after the read:185own yes/no labels, leave-one-body-out97feature ridge, context-only and five outcome shuffles, half/full experience prefixes. Tests executability information only; no new labels, gameplay, reward replacement or checkpoint promotion. Modest effects may be underpowered with8bodyclusters. Reviewer has been asked to audit before launch.
- Then Q3-goal-claude-resume: guarded atomic installation of the full R144 state into its unchanged original lifetime;2min×8Claude continuation followed by2min×8with provider/model flags omitted. This tests actual provider inheritance and state preservation. Card retains old checkpoint/notebook first and refuses if canonical state advanced. Reviewer approved read-only source/control flow. It replaces the manual-copy step above; no Codexcalls.

## Prior gameplay and next read

- R133/R134 PP motion steering: final sensory error11percent below parent and23percent below shuffle; middle already as good. Motion arms0/8castle vs old navigation2/8(after death),0stars. Useful gameplay and precise jumps unproved.
- R085 PP pointer: water exits/hour71.08parent,115.03middle,123.84final,30.37shuffle; no reliable later gain, incomplete retention/on-off evidence,0stars.
- Old HUD stars are false (R038; even38consecutive false frames in current data); Ledger was telemetry-tuned. Never reuse either as goal reward. Prior VRL spread delayed grades across many pad chunks and failed.
- Finish the registered read, inspect play, independently audit, record verdict and preserve latest full lifetime. Update this handoff and BIOLOGICAL_LEARNING/FAILED. First star remains unmet unless actual gameplay establishes it.
