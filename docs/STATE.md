# State (branch `core`, 2026-10-27, learned motion steering; gameplay unproved)

Read `AGENTS.md`, then `lab/QUESTION.md`. History: `lab/results.jsonl`, `docs/FAILED.md`, and `runs/review_2026-10-25/`.

## Current work

- Q3 remains proposed, not ratified. Charter/question unchanged; instruments cannot pass B1. No learned policy has a recorded star or transfer pass.
- Owner requested closing the unjudged motion-learning loop: actual steering, continuing updates/state, frozen and shuffled gameplay comparison.
- Completed `Q3-motion-control-curve` at frozen7569c7f: `runs/lab/Q3-motion-control-curve/20261027-155635/`. No run remains active; all states retained.
- R133/R134 PP instrument: eight bodies×five minutes per parent/middle/final/action-shuffled/legacy arm, real time, new seeds; no human/model grades, thinker, placement or restore.
- Motion MSE parent0.0450157,middle0.0393015,final0.0400416,shuffle0.0518833. Final11.0percent lower thanparent,22.8percent thanmatchedshuffle; full35percent/continuing-gain criterion fails.
- Body-bootstrap95percent final-parent[-0.009923,-0.000630],final-shuffle[-0.015888,-0.008103],final-middle[-0.004254,+0.005547].776common complete attempts preserve the modest contrast; no further7→12minute gain established.
- GameplayUP: final6water exits/8.965exposed minutes (40.16/hour), parent5/4.797min(62.54/hour), legacy28/20.062min(83.74/hour). Sparse events do not establish useful-gameplay improvement.
- All motion arms0/8castle/room; legacy2/8castle and1/8room, bothcastle entries after a death. All arms0stars. Navigation retention is unestablished; do not promote motionpractice as task-directed play.
- Frozen motion arms averaged10Hz; native capture-to-send p99<=68.95ms,max190.82ms in logged windows (~first4of5min); receipt-to-send p99<=28.37ms,max188.66ms. Full-run16/24016held controller intervals each. Not perfect deadline compliance; R134 corrects R131/R133 labels.
- Goal repertoire sealed before training:1174one-second own-motion outcomes from R128, same seeded3-second goal schedule across motion arms. No goal grading or telemetry input.
- One builder plus one independent reviewer reconstructed every16581motion row and all445newshuffled batches; all four frozen model/score/pad/outcome/goal-bank audits pass, no evaluation writes. Contact sheets inspected.
- Shared Codex meter remained50 at previous handoff, ceiling53; this work spends0thinker points. No new thinker calls queued.

## Continuing state and controls

- Continuing lifetime: `runs/lab/Q3-motion-native/20261027-142927/native/learner.pt`; use its original run directory with `--resume 1`, n1, seed641330, cuda:0/cuda:1, real-time fleet onGPU2.
- Its model/replay/optimizer/partial batches/goal repertoire/RNG and ordinary save persist. Every leg restarts the game naturally; unfinished physical windows are censored.
- Original Q3-point lifetime remains untouched: `runs/lab/Q3-point-learn/20261027-043820/learn/body/final.pt`, SHA256 `b8402a78dcebd16fedafaabfef5d6164149c54f741a9bcc23fb46d869d05986a`.
- Permanent new baseline `q3_motion_128`: `runs/lab/Q3-motion-control-native/20261027-155037/sealed/parent.pt`, SHA256 `587942b8b7d720b3760095e71e37b9d09502d746a4f48b8060826dbb899fcc64`.
- All earlier baselines remain in `lab/baselines.json`. Current native first/second immutable snapshots and curve middle/final snapshots retain historical learned states.
- The shuffled arm starts with the same warm motion statistics and25pending rows, then receives exactly the same new observations/outcomes/32-row batches with action descriptors permuted within horizon. Only motion state differs in frozen evaluation.
- Motion mode bypasses legacy Body.decide/replan; candidate0 is the generic chunk fallback. The legacy arm is required to assess earlier navigation separately from incremental motion-learning gain.

## Motion signal and completed integration evidence

- R118/R120/R121 VN: inverse future tokens, repaired time composition and endpoint-flow probes did not generalize. R119 SP fixed duration saturation; old checkpoints keep explicit legacy semantics.
- Endpoint-flow action covariance train/held cosine0.058 versus adjacent-flow0.744; pre-action lag controls null. No action-label shift justified.
- R123 SP: compact retained ridge forward map of past motion/known pads/candidate pads→mean adjacent motion;1s held rank0.605751 vs frozen0.5, shuffled0.485203..0.525318.
- R127 SP:938freshclips/1876rows on8new natural-start bodies;1s ranks0.5→0.578933→0.592982→0.641358 at0/128/512/1536trainingclips; finalshuffles0.498108..0.531353. Prediction only, not gameplay.
- R128 SP: original native no-steering lifetime retained1181→2361rows and1152→2336fitted rows across restart; all rows independently reconstructed. Original control OFF then.
- R129 BR: enabling frozen motion observation broke two legacy token-only tests with absent thumbnails; fixed guard senses only learning or active motion-control paths.
- R130 SP:56checks/8.68s; actual Body.act decisive-button changes and injected mask failure, frozen no-fit guard, past-only causality, goal/RNG/pending-batch/disk/shuffled continuation.
- R131 SP: actual native steering plus persistent learning; all4700retained rows independently reconstructed,2361oldrows exact; fitted2336→3520→4672; partial25→18→28.
- Native1190sent choices exact; frozen4792scores and4784sent pads exact,4361firstpads differ from fallback;0frozen replay writes. All goals trace to own prior replay.
- Eight frozen bodies10Hz; native capture-to-send p99 62.70ms,max106.25ms; receipt-to-send p99 28.33ms,max78.66ms;0held controller intervals. Frozen152complete motion attempts, MSE0.04326489, between-body SD0.00862968.0castle/water exits/stars/deaths in1minute.
- R131 source/audit/inspected play: `runs/lab/Q3-motion-control-native/20261027-155037/{reviewer_review.json,reviewer_play.png,diagnostic_read.json}`.
- Important evaluator correction: old merged water helper counted restart at tick600 as an escape. Original R128 has0true exits/392exposed ticks, not91.8/hour. New reader splits ordinary restarts.
- Curve middle10623rows/10592fitted/31pending; final16581rows/16576fitted/5pending. Original2361rows exact, all earlier archive prefixes and old network states retained. Twelve additional body-minutes; two correlated horizons per observation are not independent interactions.
- Same-input executed-choice trace: `lab/cards/Q3-motion-control-curve.trace.md`. Full report, independent audits and curve image under155635. Original Q3-point checkpoint hash rechecked unchanged.
- The final motion error is1.185times an algebraic zero-flow reference on common attempts; this is not an executed no-op policy. Final motion energy increased and camera share9.93percent vsparent10.26percent, so simple quiescence/camera exploitation does not explain the small parent contrast. Goal quality remains weak.

## Implementation and boundaries

- `couch/agent/effects.py`: same measured adjacent-motion model; current visual context sensed synchronously, fitting and replay writes remain on background learner. Atomic published(weight,seen) snapshot controls/logs actual candidate choice.
- `Body.motion_decide` selects a next pad every tick, with30percent random exploration while learning and none during frozen reads. All generic action factors remain available. Replanning never credits an abandoned suffix: labels use actual native pads/durations.
- `--motion-control 1 --motion-goals <sealed npz>` enables the path. Saved enabled controller, goals, goal RNG and partial batch persist on continuation. Frozen copies get the sealed goal bank and new-seed schedule, no fitting/replay writes.
- Detailed `body/motion_choices.jsonl` and `motion_outcomes.jsonl` are the audit sources. Live7569minute summaries had0motion_choices due to a reset-counter reporting bug; corrected afterward. R132 SP:56checks pass including actual nonzero summary counts, with no extra gameplay.
- `scripts/motion_control.py` seals source/repertoire and builds matched shuffled checkpoints; `scripts/motion_control_read.py` reads sealed telemetry only after play and reports exposure/coverage/body-bootstrap comparisons.
- Motion mode draws remembered flow goals and bypasses the old navigation planner. There is no preference connecting those goals to the brief/HUD objective. No precise jump, task-directed goal learning, gameplay gain, second-game or robot-transfer claim follows. Steering remains opt-in and its continuing diagnostic state stays enabled/preserved.
- Existing token predictor and original parameters remain retained. Token-control and old geometry-motor gates remain OFF; only explicit motion-control mode steers this lifetime.

## Earlier gameplay and remaining provenance

- R085 PP: Q3-point-learn150minutes×8bodies/arm (~20body-hours), seed36001, frozen a7dfcffb19a0. R086 UP: owner stopped frozen evaluation before complete final tails and thinker-off pairs.
- Pointer-assisted frozen water exits/hour alive in water: parent71.08,middle115.03,final123.84,shuffled30.37; final-parent95percent +34.39..+70.53/hour. Middle-final -9.82..+29.12 does not establish continuing gain. Castle retention unresolved; no motor contribution/star.
- R087: broad delayed labels had no within-decision action information;344/344first10pads matched but noneall20. Corrected Q AUC0.4815 vs shuffled0.5293. Legacy losses/gates are not gameplay evidence.
- R105/R106 validated restricted retrospective visible-body/reference sensing and exact native input histories. R107 real motor fit failed all3seeds on withheld body despite low training error and changed choices; its gates remain OFF.
- R114/R120 future-token consequence learners failed held action rankings; R113/R116/R117 verified CUDA/RNG/optimizer/disk replay and native continuation. All source data/checkpoints retained; details in ledgers and BIOLOGICAL_LEARNING.md.
- Native strict protocol6 uses input-only append-only56-byte records; binary SHA256 `6675c7f61a4fe426d8201f3ccf386961e69a1d08547d84005d7e83f50bdc0b00`, source `cec38a8`. No evaluation telemetry pays learning.
- `action_intervals.jsonl` records all applied segments/timing independent of store. Missing/corrupt intervals fail closed; gaps over0.15s censor adjacent-motion windows. Old binary/manifest retained under `binaries/archive/`.
