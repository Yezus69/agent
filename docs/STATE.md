# State (core, 2026-10-27, goal gap still open)

Read AGENTS.md and lab/QUESTION.md. Q3 remains proposed; instruments cannot pass B1. No charter/question changes. No learned policy has a recorded star. No experiment is running.

## Owner request and resources

- Learn which goals help win from own play, without routes or human grades; demonstrate better gameplay with more compute and earn the first star. Neither gameplay improvement nor the star was established this session.
- Absolute Codex ceiling80percent; latest measured72 at19:07, with zero model calls for that meter check. Owner also authorized Claude or local RTX inference. Haiku uses existing claude.ai authentication; actual model is claude-haiku-5-5. No new API purchase/key.
- One builder plus reviewer `/root/reviewer`. No restores/placement or human gameplay data. Telemetry remained sealed evaluation only. All learned state, stores, ordinary saves and failed evidence retained. Owner pushes; nothing pushed.
- Full longer learning under proposed Q3 still needs proper authorization. Do not relabel a sustained programme as an instrument to bypass ratification.

## Latest gameplay: R150 VN

- Frozen eight bodies×20min/arm, new seed527211, same Haiku provider and sealed notebook, programs off. Prior/middle then final/shuffled; separate five-minute thinker-off pair. Native real-time fleet, no concurrent training.
- Water exits per exposed water-hour: prior88.724 (162/1.825889h), middle92.679 (114/1.230056h), final95.661 (146/1.526222h), shuffled98.266 (165/1.679111h).
- Final−prior+6.94 CI95[-22.56,39.11]; final−middle+2.98[-21.08,27.69]; final−shuffled−2.61[-34.00,26.58]. Final/shuffled ratioCI[0.710,1.308] excludes the joint50percent target. Smaller effects remain unresolved. No reliable increasing curve.
- Stars0all. Onlyshuffled reaches a course (1/8). Castle before firstdeath: prior0/8,middle3/8,final1/8,shuffle1/8. No retention or objective-access pass.
- Prior/middle never override candidate0; differences there cannot establish selector benefit. Final5/151nonprior choices,4grounded; shuffle7/130. Later-update choice119 is independently traced through target→planner→sent/native pad. Changed control is real; usefulness unproved.
- All6 source/start/end state hashes and notebook/Skills exact.614valid actualHaikuanswers,0errors. Post-warmup logged capturep99<=56.17ms, fleetp99<=89.15ms,10Hz; startupheld24/96016thinker-on,40/24016off,none later. Lastminute percentile summary absent in everyarm.
- Offpair water rates102.27vs46.61 despite identical effective policy/state. Its cause is not isolated; body-bootstrap uncertainty omits some fleet/trajectory variation. Do not call this forgetting or a retentionpass.
- Full evidence: `runs/lab/Q3-goal-gameplay-read/20261027-180748/`: report.json, sized_contrast.json, reviewer_gameplay_counts.json, reviewer_*state/choice/pad audits, inspected six play sheets, goal_gameplay.png. Earlier partial175649 is R147BR and excluded; frozen lifecycle repaired R148/R149.
- These reads tested16fit middle and27fit final. The subsequent43fit continuing state below has NOT had a new frozen gameplay comparison.

## Continuing lifetime: R153 SP integration only

- Canonical: `runs/lab/Q3-point-learn/20261027-043820/learn/learner.pt`, also sealed as `runs/lab/Q3-goal-claude-resume/20261027-190102/final.pt`.
- Same original directory, n8,seed36001,device/train_device cuda:0,xp0.05,0.05,replan3,goals think,goal-select learn. Provider now persists as Claude/haiku; second native leg omitted provider/model flags and inherited it. Capnull,0Codex calls. Future continuation needs a NEW launch card, not a rerun of the old guarded installation card.
- Two2min legs×8bodies:64valid answers,0errors;54choices,39grades (27neutral,12unknown),0objectiveclaims. Goal state27rows/27fit→41rows/27fit/14pending→54rows/43fit/11pending. All54rows and pending work retained; no reset or lost evidence.
- Sealed post-run evaluation of all2400new frames/body confirms0stars on everybody; objective_evaluation.json is retained under190102. No evaluator output entered learning.
- Old Body/pointer weights, optimizers,70879replay rows, config and word prefix exact. Both scorer sufficient statistics, all54contexts/scores and all26resumed random choices plus batch permutation/endRNG independently reconstructed.
- One16-row neutral update changed two later greedy preferences; one selected. Concrete763301: old27fit picks0, new43fit picks2; planner96353,sent96354,native96355 applies66.953ms. This is execution, not a positive objective or measured gameplay gain.
-157/160in-range attempt images exactly match source; three first-leg shutdown endpoints have the known next-tick timestamp but are reset-censored and never fitted. First-minute capturep99<=50.85ms,max108.39ms,fleetp99<=54.41ms; second-minute percentiles absent. Source/provider/middle/final audits retained under190102.
- R144's full27fit checkpoint was installed only to complete the lifetime's eleven pending neutral updates, guarded against overwriting later learning. Original pre-install state, notebook and R144 parent are sealed under190102/sealed. This was not promotion by gameplay.
- Permanent pre-goal baseline q3_goal_parent: `runs/lab/Q3-goal-control-native/20261027-171118/sealed/parent.pt`, SHAb8402a78dcebd16fedafaabfef5d6164149c54f741a9bcc23fb46d869d05986a; notebook beside it.
- Separate motion lifetime remains `runs/lab/Q3-motion-native/20261027-142927/native/learner.pt`,16581rows/16576fit/5pending,n1seed641330,cuda0/cuda1,motion steering enabled. Current goal instrument uses the retained pointer/Dyn navigator, not that motion-practice controller. Neither learned state replaces the other.

## What was learned about feedback

- R137 native goal loop had241choices/210grades:183unknown progress,25neutral,2negative on onebody,0positive. Full original native trace and exact choice→pad→outcome→update→changed choice are in `lab/cards/Q3-goal-control-native.trace.md`.
- The same grades include59worked=yes,25partly,126no. A seeded12positive-clip audit shows plausible approaches/surfacing but several loose movement goals; completion is not winning. No human audit label entered fitting.
- R152 VN: all185clear yes/no outcomes tested with leave-one-body-out ridge2/97features, context-only and five matched label shuffles, half/full chronological prefixes. Full Brier0.29775 vs context0.27702, shufflemean0.27498, constant0.21933. Full-minus-half+0.01804 CI[-0.02253,0.06463]. No diagnostic weights promoted. This rejects this estimator/data path, not every possible executability representation.
- Probe exact source copies, predictions, weights, permutations and independent reconstruction: `runs/lab/Q3-goal-completion-probe/20261027-185838/`. Overlapping training folds/shared lifetime limit its conditional uncertainty.
- R139 VN local Qwen3.8-27B-FP8:32valid own-clip judgments but invented pit/death/arrival claims. R142 VN Claude neutral endpoint check:24valid,22equal/1unknown/1last;6/8reversed pairs consistent,0objectiveevents. No probe labels fitted. All local servers stopped.
- Cached local model `/home/yezus/models/Qwen3.8-27B-FP8`,28.51GiB loaded onGPU2 with `~/venvs/vllm/bin/vllm`; VLLM_USE_FLASHINFER_SAMPLER=0 avoids missing-nvcc failure R138. Available inference/local data are not reliable rewards by themselves.

## Code and remaining limits

- `couch/agent/goals.py`: persistent contextual goal scorer with visual-context×goal-text interaction, independent alternatives,25percent randomized training choices/logged propensity, matched outcome shuffle. Exact whole-attempt START/MIDDLE/END images; no Ledger/HUD-star payment. Old navigation fitting is paused and its full state retained.
- R151 SP:55tests including25independent objective boundary/falsifier cases. New evidence-bearing objective_event with forward/unknown progress and changed exact images can train once, even for one goal; it triggers a partial background update. Identical/contradictory/death/reset/unresolved events stay excluded. Nondeath fades may offer preboundary images without scene novelty; arrival alone never pays. No actual positive objective has validated this sense.
- Providers codex|claude|local use asynchronous encoding, persist actual model/provider separately from old lineage manifest; local/Claude need no Codex meter. Explicit Codex cap amendments remain bounded by the owner ceiling.
- `scripts/goal_read.py` requires unchanged frozen state proof and reports rates/exposure/body uncertainty. Never treat zero-event bootstrap[0,0] as populationprecision. `goal_completion_probe.py` retains exact source snapshots and never promotes its diagnostic weights.
- Earlier R133/R134 motion error improved11percent vs frozen/23percent vs shuffle, with no later gain and0castle entries vs old navigator2/8; useful motion control and precise jumps remain unproved. R085 pointer improved water escape but had no reliable later gain, incomplete retention and0stars.
- Old HUD star readings are false (R038, including38consecutive false frames in current play); Ledger was telemetry-tuned. Never reuse either for reward. A different reliable consequence/representation is needed before claiming more compute improves useful goal choice; the current result is a measured null, not a closed goal gap.
