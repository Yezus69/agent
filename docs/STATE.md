# State (branch `core`, 2026-10-27, after visual and action-history instruments)

Read `AGENTS.md`, then `lab/QUESTION.md`. History: `runs/review_2026-10-25/{REPORT,CATALOGUE}.md` and the lab ledgers.

## Current status

- Owner requested reading BIOLOGICAL_LEARNING fully, repairing visual outcomes and complete RT action history, then testing motor improvement. The document was read completely before implementation.
- Q3 remains proposed, not ratified. Instruments only; charter/question unchanged. No learned policy has a recorded star or B1/transfer pass.
- R105 visual instrument and R106 native recording instrument passed within their stated scope. No learner fleet ran.
- R107 VN: real-label motor diagnostic failed held improvement. Independent exact rerun reproduces all six checkpoint trees; full real update/choice trace is committed. No experiment remains running.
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
- `play.py` appends full `action_intervals.jsonl` independently of store. Fixed-duration motor windows reject mixtures/unknown intervals; Body has no variable-duration consumer yet.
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
- Live motor update/control remains OFF. A reliable offline motion sense and complete RT logging do not establish fast online sensing, duration-aware learning, useful action, retention, or another game.
- Read `lab/ideas.md` at verdicts. Source committed on core; owner pushes. Existing untracked submodule build_diag content remains untouched.
