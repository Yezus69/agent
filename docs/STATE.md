# State (branch `core`, 2026-10-27, adjacent-motion action learning)

Read `AGENTS.md`, then `lab/QUESTION.md`. History: `runs/review_2026-10-25/{REPORT,CATALOGUE}.md` and the lab ledgers.

## Current status

- Q3 remains proposed, not ratified. Instruments only; charter/question unchanged. No learned policy has a recorded star or B1/transfer pass.
- Full original lifetime checkpoint, replay, notebook and ordinary saves remain unchanged. Diagnostic heads cannot control play.
- Shared meter reached50; larger sensor collection used49→50. No new thinker calls are queued. Current ceiling remains53.

## Last gameplay evidence, retained

- R085 PP: Q3-point-learn150minutes x8 bodies/arm (~20body-hours), seed36001, frozen snapshot a7dfcffb19a0.
- R086 UP: owner stopped frozen real-time evaluation; parent/middle complete40minutes x8, final/shuffled retain39minutes x8 telemetry; thinker-off pair never started.
- Frozen water exits/hour alive in water: parent71.08, middle115.03, final123.84, shuffled30.37. Final-minus-parent body-bootstrap95% interval +34.39..+70.53/hour.
- Middle-to-final interval -9.82..+29.12 does not establish continuing gain. Castle-room retention remains unresolved.
- Frozen target yes/graded:15.2%,32.1%,39.6%,10.8%; varying grading coverage, incomplete final tails and wall-time blocks limit inference.
- This supports pointer-assisted navigation only. Command-action gate remained0, no motor contribution or star. Earlier steady capture-to-pad p99≤30.04ms; new-mode concurrent H5 remains unmeasured.
- Original continuing run: `runs/lab/Q3-point-learn/20261027-043820/learn`, full checkpoint `body/final.pt`.
- Registered parent: `runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt`; all baseline hashes/paths remain in `lab/baselines.json`.

## Repaired inputs and evidence

- R076/R077 continuation retains weights, optimizers, replay, words, RNG, gates, notebook and ordinary save in original run. Frozen `body/ckpt_*.pt` are not training resumes. No emulator restore.
- R087 found actual first10 pads matched344/344 randomized rows, none all20 scored pads. State-only loss0.5164 vs action0.5206; corrected Q AUC0.4815 vs shuffled0.5293. Median broad-label delay5.8s.
- R088 BR: old pointer/Foot target/body triplets optimistic3/12, below10/12. Existing live geometry is not validated by a confidence score.
- R091 synthetic local motor path: actual1/2/3/9-pad prefixes, interruption retained, abandoned suffix excluded, direct prediction-to-choice path. Synthetic choices0.5→1.0 vs shuffled0.5 only.
- R104 SP:53 production checks plus2 independent targeted checks. Nondefault batch/replay and exact optimizer/RNG continuation pass; defaults64/2 unchanged. No real-learning conclusion.
- Native strict source `extern/sm64-port` commit cec38a8 uses protocol6 and append-only56-byte input-only records, actual application/capture/client timestamps, frame/action sequence and raw pad.
- Binary SHA256 `6675c7f61a4fe426d8201f3ccf386961e69a1d08547d84005d7e83f50bdc0b00`; original binary+manifest retained under `binaries/archive/1d28d1d4ce3d4fe3f0330afe484e91bbd94b923335e2f65deca01bbb1f1060f3/`.
- `adapter/history.py` retains all native iterations through the observed frame, old-pad tail, intermediate pads and duration sums. Corrupt or missing histories fail closed. First/repeated observations and terminal tail are censored.
- `play.py` appends full `action_intervals.jsonl` independently of store. Fixed-duration motor windows reject mixtures/unknown intervals; the new consequence path consumes ordered variable-duration native segments.
- R094 SP:65 CPU checks,1skip; independent corruption checks cover zero/jumped/regressed sequences and changed held inputs. R092 remains BR.
- R106 SP: one natural-start native probe,193 iterations,58/58 submitted sequences,135 holds,54 complete intervals,47 mixes;21-frame observation gap retains22 segments. Independent decoder reproduces all intervals.
- Native evidence: `runs/lab/Q3-action-native/20261027-114008/native/{report,reviewer_review}.json`. No fleet H5 claim.

## Visual sense and real motor test

- Failed semantic-point/polygon and correspondence variants remain R093-R103, summarized in `docs/FAILED.md`. R103 retained10/24, below12; it remains UP.
- Fixed composite: Terra-medium own-clip visible-body box and distinctive stationary scene reference; original-resolution LK, both-direction roundtrip/coordinate/photometric veto. No telemetry or human geometry labels.
- R105 SP:192 fresh balanced full-resolution clips,50 accepted (12/14/14/10 by body); independent49/50=.98, one uncertain texture counted against precision, no absent/switched reference or invented body projection.
- Twelve identical-image controls all accepted, zero false motion. Median normal relative motion28.07px at0.3s and55.21px at1s. All accepted windows have no saved boundary flag.
- Source: `runs/lab/Q3-sense-supply/20261027-112023/{samples,sensors}`. All50 labels retained unchanged. Geometry audit resolution approximately12px; no contact/progress/online-sensor claim.
- Retrospective landmark selection sees all three images. Future geometry only labels the motor outcome, but hindsight admission/selection limits transfer to online control. Reference points are not replacement navigation goals.
- R107 Q3-motor-local at `runs/lab/Q3-motor-local/20261027-114414`: frozen61a2862;80 training rows from40 clips (bodies0..2),20 held rows from10 clips (body3);2/9 actual candidate pads after staged0.1s pad.
- Three seeds,320updates/arm,64 replay uses per admitted row. Frozen mean held error57.019px; learned56.841/57.726/59.690; shuffled56.908/61.721/57.140. No seed meets the registered improvement bar.
- Learned training error6.36/7.25/6.06px;19/20 hypothetical choices change in each seed. Neither proves useful choices; the fit does not generalize to the held body.
- Every diagnostic checkpoint preserves motor weights/optimizer/replay/RNG/budget, but sensor/control gates are saved OFF and no diagnostic checkpoint is promoted into the original lifetime.
- Original `body/final.pt` SHA256 `b8402a78dcebd16fedafaabfef5d6164149c54f741a9bcc23fb46d869d05986a` remains unchanged.
- Legacy geometry motor update/control remains OFF. New native consequence updates are traced below; their control switch stays OFF. Useful action, gameplay retention and another game remain unestablished.

## Continuous unjudged consequence learning

- Owner asked to build/test continuous own-action learning with frozen and shuffled controls and persistent learned state, without human judgement. No charter/question change or simulator switch.
- `couch/agent/continuous.py` re-encodes raw three-frame own-observation replay and trains retained Dyn encoder/initial state/action recurrence plus a residual future-token decoder. Pretrained DINO sensory features remain fixed; this is not full-history recurrence.
- Labels are actual later token maps at0.3/1s, with complete ordered applied pads and durations. No human/model judgement, semantic label, geometry target or telemetry pay. Future goal only enters retrospective action-ranking costs, not predictor inputs.
- `Body`/`drive.py --consequence 1` wire asynchronous updates, published inference snapshots, direct candidate costs and full-state continuation. Live control remains OFF; autonomous useful remembered-goal selection is not established.
- R108 CPU integration; R109/R110/R112 BR found GPU backward, nondeterminism and shared optimizer restore bugs. R113 SP:27 independent CPU/CUDA checks pass after explicit equivalent GRU gates, deterministic CUDA and owned optimizer tensors.
- R114 VN at `runs/lab/Q3-continuous-local/20261027-123656`, frozen source d355355:1536 train clips/3072rows;512 held clips/1024rows from bodies3/7;3 seeds,1536updates/arm,8replay uses/row. All18 saved-state continuation checks pass.
- Final mean feature MSE learned0.242482, frozen0.243539, shuffled0.242507. Executed-action pairwise rank learned0.50861, shuffled0.50048, frozen0.5. Correct-versus-wrong-action MSE advantage0.0718%;0/3 seeds pass registered bars. No useful control or gameplay improvement established.
- Independent reviewer traces all4096 rows to source observations/pads and confirms equal supply/update/sample indexes across arms. Only112 episode-boundary exclusions; future censoring limits inference to uninterrupted transitions. Two held bodies cannot support a general gameplay claim.
- R115 SP: `runs/lab/Q3-continuous-native/20261027-124004` ran two one-minute native legs, full learner resume and ordinary game restart; no thinker/judge, one body, control OFF.1168→2353rows,583→1175updates; all old rows exact, shared encoder/GRU/decoder updated. Independent reviewer traces all2353 rows to native actions and observations;1891 mixed-pad rows. Capture-to-send p99 51.89ms,3/1199 over100ms; no fleet H5 claim.
- R116 SP:37 independent CPU/CUDA checks pass for append-only disk replay, per-row checksums, immutable checkpoint prefixes, exact list/disk updates, corruption injection and bounded queued rows. All historical payloads remain on disk; checkpoints reference absolute archive paths. Offline R114 remains unchanged.
- R117 SP: disk-backed native repeat at `runs/lab/Q3-continuous-native/20261027-124946`, snapshot6407d61:1187→2372rows,592→1184updates, all old rows exact; independent audit of every row and new resume segment passes.1919 mixed-pad rows.188.9MB replay external; checkpoint92.64MB in both legs. Capture-to-send p99 21.32ms,3/1199 over100ms. No game-state restore, judge or thinker; control OFF. Indefinite operation, useful goals, gameplay gain and fleet H5 remain unestablished. No experiment remains running.

## Action-effect diagnosis

- R118 VN: even an inverse probe given the actual future memorizes training clips (rank0.987825) but fails withheld bodies (0.490895, before-only0.474728, shuffled0.521188). This is a probe failure, not proof that pixels contain no action information.
- R119 SP: repaired real time-composition defect. Old held-action recurrence saturates after one update (1s and3s hidden states differ2.57e-10); new learners compose the retained GRU at0.1s plus fractional steps.44 falsifier/continuation checks pass. Old checkpoints explicitly retain legacy dynamics; no silent lifetime mutation.
- R120 VN: isolated time repair with R114 supply/budget/three seeds still fails all bars: mean held MSElearn0.242884,frozen0.243539,shuffled0.242615; ranklearn0.515167,shuffled0.506047. Timing was defective but not the sole bottleneck.
- R121 VN: raw-pixel endpoint motion instead of semantic appearance also fails all inverse-probe bars: held future0.515305,before0.513263,shuffle0.505165. Future targets have nearly no incremental generalization in this setup. No diagnostic weights promoted.
- Independent audit finds endpoint-flow1s action covariance train/held cosine0.058 versus adjacent-flow0.744; stick-x0.992. Lag−2/−1/0 controls are null, response begins after action application. Endpoint correspondence was hiding measurable effects; no action-label shift is justified.
- R122 BR caught early shuffled controls drawing later training action descriptors. R123 SP after repair: compact ridge forward map of past motion/known pads/candidate pads→mean adjacent motion;1s held rank0.605751 vs frozen0.5, shuffled0.485203..0.525318. Both held bodies pass; all12 statistics/checkpoints independently reproduced. No future input or human/model/telemetry target.
- R124 BR: fresh-collection CLI rejected before any game; corrected argument only. R127 SP fresh frozen read:938clips/1876horizonrows across8new bodies,114..120clips/body,0.533body-hours collected.1s ranks0.5→0.578933→0.592982→0.641358 at0/128/512/1536 training clips; final shuffled0.498108..0.531353. All8body ranks0.609..0.701.
- Paired body-bootstrap95% final-minus-early +0.03040..+0.10057; final-minus-worstshuffle +0.08974..+0.13409. Independently reconstructed all1876rows/11256flowfields and12frozen hashes. Collection4min/body; evaluated decisions cover first~2min because legacy Body.mature delays archive writes1200ticks. Future-boundary exclusions remain.0.3s rank0.565547 misses +0.05 worst-shuffle bar.
- Fresh evidence: `runs/lab/Q3-adjacent-fresh/20261027-142347/{read/report.json,reviewer_review.json,reviewer_play.png}`; inspected curve `runs/continuous_20261027/motion_transfer.png`. This is a consequence-prediction instrument, not B1, a gameplay learning curve, a solved jump or general robotics. Training sample count excludes the broader20body-hour source collection.
- `couch/agent/effects.py` shares the exact retained linear model with the instrument. Native adjacent motion and all applied-pad durations feed it asynchronously through existing consequence integration; disk replay, statistics, weights, partial minibatch and shuffle RNG persist. Gaps over0.15s censor motion windows. Existing token learner and original lifetime retained. Motion scoring API is tested but not enabled in gameplay; goal selection/frozen real-time inference remain unestablished.
- R125 BR empty shuffle-stratum index; R126 SP after integer-index repair:50 production/regression checks, off-by-one/segmentation/gap falsifiers, retained partial-batch and disk/RNG continuation. R128 SP native Q3-motion-native142927 at050591e:1181→2361motion rows,1152→2336fitted rows. All2361rows independently match own images/applied intervals; statistics bit-exact, old replay/pending batch/weights retained.10Hz, p99 frame-to-pad21.13/21.05ms, one>100msmiss/leg; no fleetH5/gameplay claim. No experiment running.
