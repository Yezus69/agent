# State (core, 2026-10-27, goal choice instrument; gameplay gap open)

Read AGENTS.md and lab/QUESTION.md. No charter/question changes. Q3 remains proposed; instruments cannot pass B1. No learned policy has a recorded star.

## Current request and resources

- Owner: learn which goals help win from own play, no hand-coded routes, demonstrate gameplay gains with more compute, aim for first star.
- Owner approved absolute Codex ceiling80percent (meter63 then); latest observed66 after native goal trace. Do not raise it.
- Owner also authorized Claude or local RTX models if needed, and emphasized reuse of local experience. Cached Qwen3.8-27B-FP8 is the current local instrument; Claude CLI exists but has not been used.
- One builder plus reviewer `/root/reviewer`; reviewer runs integration/audits, no panel. No restores/placement or human gameplay data.
- Full longer learning under proposed Q3 still needs proper authorization; do not relabel a full learning programme as an instrument to bypass the question gate.

## Latest evidence and active run

- R135/R136 SP instrument:52tests pass, including selected alternative through real Body.act to actual pad, exact attempt frames, state×goal interaction, matched shuffle, duplicate/unknown censoring, frozen state, exact continuation and old navigator regressions.
- R137 PP: `runs/lab/Q3-goal-control-native/20261027-171118/`, two natural continuation legs,4min plus3.017min at fixed cap64→66, eight bodies. No live run remains from this card.
-241goalchoices,210graded,183unknown,25unchanged,2negative,0positive;27admitted,16fitted,11pending.0stars. Strict objective wording gives little useful signal.
- Four live greedy preferences changed;3executed,1explored. Independent reconstruction of all241contexts/scores/propensities and native pads. Goal rows and RNG survive restart. This is limited avoidance, not learned winning.
- All old Body/pointer weights, optimizer,70879replayrows and wordprefix unchanged. Old fitting is paused to isolate goal choice; no prior learned state discarded.
- All416in-range middle clipPNGs match exact source images. Seven reset-censored shutdown images are tagged one tick after the last observed frame; no admitted label uses them.
- One negative clip already shows a death iris10ticks before old luminance fade onset. End-reason censoring does not catch that visual lag. No positive reward was paid there.
- Source trace: `lab/cards/Q3-goal-control-native.trace.md`; independent middle/final audits and inspected `reviewer_goal_clips.png` under the native run.
- R138 BR: first local probe loaded28.51GiB of model weights but optional FlashInfer sampler failed without nvcc.0answers/updates/gameplay/Codexcalls. Failed log preserved.
- ACTIVE: `Q3-goal-local-replay`, `runs/lab/Q3-goal-local-replay/20261027-172643/`, commit0c87252. Disables optional FlashInfer sampler. Serves Qwen3.8-27B-FP8 onGPU2, reconsiders first32unknown uncensored exact own clips, no fitting. Read server.log,probe.log,probe/report.json. Stop rule32answers/failure/30min; never delete evidence.
- Probe prompt distinguishes visible enabling progress from completed objectives, uses only own paired images, brief and pre-run notebook. No routes, evaluator labels or previous grades/scores. Local model reliability is unproved; old Qwen3.6 failed several outcome tasks.

## Continuing state

- Current goal lifetime: `runs/lab/Q3-point-learn/20261027-043820/learn/learner.pt`; original run directory, n8, seed36001, device/train_device cuda:0, xp0.05,0.05, replan3, goals think. Full goal state included. Ordinary saves and notebook retained.
- Exact pre-goal pointer state sealed at `runs/lab/Q3-goal-control-native/20261027-171118/sealed/parent.pt`, SHA256 b8402a78dcebd16fedafaabfef5d6164149c54f741a9bcc23fb46d869d05986a; notebook beside it.
- Goal middle/final snapshots under171118retain whole lifetime. Final27rows/16fitted/11pending; no positive labels. Original final.pt in the live lifetime now contains its continuation; use the sealed copy for old evidence.
- Separate motion lifetime preserved: `runs/lab/Q3-motion-native/20261027-142927/native/learner.pt`, n1seed641330,cuda:0/cuda:1,16581rows/16576fitted/5pending. Its motion controller remains enabled in saved state; not used by this pointer-based goal instrument.
- All permanent baselines remain in lab/baselines.json. Never delete runs,stores,saves or checkpoints. No commits pushed; owner pushes.

## Code

- `couch/agent/goals.py`: persistent97feature contextual ridge scorer, visual context×goal-text interaction, matched shuffled outcomes,25percent randomized training choices with logged propensities. Candidate0 is the thinker's preference. Whole-attempt credit, separate completion/progress/objective_event fields.
- `Body` optional `--goal-select learn|prior|shuffled`; off preserves old navigation. New thinker prompt asks independent alternatives; selected goal runs through old learned pointer and Dyn planner. No Ledger/coin/star reader payment.
- Exact START/MIDDLE/END images under body/goal_clips; goal_choices.jsonl and goal_outcomes.jsonl retain evidence. Fades/resets censored; unknown/evidenceless/single-distinct-goal outcomes do not fit. Goals store rows,batches,sufficient statistics,weights,pending,RNG in main checkpoint.
- Old PLAY/schema/cadence hashes remain intact; goal extension has a separate prompt signature. No broad bypass of continuation checks. Saved old state must resume in its original directory.
- `--thinker-cap` explicitly amends saved cap, bounded by both given absolute ceiling and current meter+cardpoints; amendments logged. Newly added local provider uses existing `--thinker local --local-url --local-model`; real Body local-provider gameplay path still needs a native trace.
- `scripts/goal_replay.py`: local reconsideration of previouslyunknown own attempts; no telemetry. fit0 diagnostic, fit1 would append newly observed outcomes to preserved selector and emit middle/final checkpoints. Full learned state and raw model responses preserved. First exact command still running; don't call it built until complete.
- `scripts/goal_read.py`: read-only goal coverage, greedy choice contrasts, gameplay/latency via sealed evaluators. No gameplay claims from proxy grades or update counts.
- `--motion-control -1` explicitly disables restored motion steering; default0 retains saved mode as before. Goal instrument rejects active consequence/motor heads to isolate old navigator.

## Prior gameplay evidence

- R133/R134 PP motion steering: frozen8bodies×5min per parent/middle/final/action-shuffled/legacy arm, no thinker/human/model grades.
- Motion MSE parent0.045016,middle0.039301,final0.040042,shuffle0.051883. Final11percent belowparent/23percentshuffle, no7→12min improvement. Full35percent target failed.
- Gameplay not improved: all motion arms0castle/room/stars; legacy2/8castle and1/8room, bothcastle entries after death. Final6waterexits/8.965exposedmin vslegacy28/20.062min, sparse. Motion practice bypassed useful navigation.
- Frozen native capture-to-send p99<=68.95ms,max190.82ms in logged windows; receipt-to-send is a different metric. Fullrun16/24016held intervals each. No perfect-deadline claim.
- R085 PP pointer training: frozen water exits/hour parent71.08,middle115.03,final123.84,shuffled30.37; no reliable middle→final gain, retention/on-off read incomplete,0stars.
- R087 legacy broad delayed labels lack within-decision action information; R088 target/body sense invalid. Old HUD stars dangerously false: R038554risesallfalse; current zero-star play contains false6for38frames. Existing Ledger was telemetry-tuned. Never reuse those as goal rewards.
- Old Qwen3.6 local judge missed raised landings (recall0.02) and overcalled some hits; a cached/new model is not evidence of a useful sense.
- Long-term target remains120stars and generic transfer. Current deliverable must be measured gameplay improvement against frozen and shuffled controls; first star remains unmet.
