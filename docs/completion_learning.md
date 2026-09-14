# Learning from consistent completion evidence

The completion learner was receiving opposite labels for identical model inputs. On `runs/m3_fix/start0`, instance 2 starts at tick 3310, completes at 3370, and its successor is issued at 3370. The sampler used that successor's issue tick to manufacture a different-instance failure. The actor still logs the predecessor on the boundary frame, so both examples contain exactly the same before-window, after-window, contract and duration. Source labels are not model inputs; no classifier can satisfy both targets.

Three completed instances also received synthetic failures after completion: at offsets 0, 24 and 12 ticks. All four positive examples survive the correction. The older training corpus has 26 examples, including the exact contradiction; the corrected corpus has 23 and no contradictory inputs. The newer `control_validation/live_retry/start0` recording has no verified completions and provides no positive-learning measurement.

`learn/evidence.py` builds completion examples by their actual `(before, after, instance)` identity. Explicit VERIFY answers, including unknown, and code-confirmed successes take precedence over generated negatives. Conflicting authoritative answers exclude that example; they do not turn it into a synthetic failure. A recorded success censors later synthetic negatives for the same immutable instance. A conflicting VERIFY yes also censors conservatively, without supplying a positive training label.

Different-instance examples now use a complete eight-tick window actually logged under the donor instance. Both instances belong to the same training/holdout partition. A single pass over contiguous replay runs finds donor windows. Progress clips use the same stable instance partition, so repeated teacher queries cannot move a recorded clip between training and validation. This preserves the specified holdout fraction, model, losses and optimizer; it cannot undo exposure already present in an older checkpoint's weights.

All 88 eligible M3 progress clips remain available: the old partition contains 70 training and 18 held-out clips, the corrected partition 77 and 11. Five instances previously appeared in both sets; none do now. This corpus had no exact clip duplicated across the old partitions. The duplicate-query regression covers that additional failure mode separately.

## Recorded-feature learning experiment

The production assessor was fitted separately to the old and corrected M3 corpora, from identical initial weights for seeds 0, 1 and 2. Each fit used 1,000 updates, the configured batch of 16, assessor AdamW learning rate, weight decay, 1,000-step warmup and gradient clipping. Training used BF16 on an RTX 4090 and evaluation used FP32. All recorded examples were available from the beginning; this is a conditional fitting experiment, not a simulation of online sample arrival or the full multi-loss assessor stream.

Measurements below average the three seeds. Evaluation uses the same six authoritative examples: four code-confirmed successes and two VERIFY negatives. Four pre-completion negatives and one same-progress negative remain a separate check against simply predicting success everywhere.

| Updates / corpus | Authoritative cross-entropy | P(yes) on the contradicted success | Mean P(yes), four successes | Mean P(yes), five hard negatives |
| --- | ---: | ---: | ---: | ---: |
| 300 / old | 0.470959 | 0.433338 | 0.546483 | 0.079931 |
| 300 / corrected | 0.173157 | 0.892951 | 0.799845 | 0.061570 |
| 1,000 / old | 0.145493 | 0.457086 | 0.863301 | 0.000448 |
| 1,000 / corrected | 0.000093 | 0.999888 | 0.999864 | 0.000031 |

The corrected model learns the observed success without erasing the earlier failures. The old model's contradictory example remains unstable across seeds, as expected from opposing gradients. These are training-example measurements. There are no held-out positives in this recording, so this does not establish completion calibration, generalization, teacher-off readiness or improved navigation. The six fits took 104.5 seconds. Exact corpora, all checkpoints' measurements and reproduction code are in `runs/completion_validation/{corpus.py,corpus.json,experiment.py,learning.json}`.

## Policy credit at masked boundaries

Filtered behavior cloning reconstructed terminal boundaries from the compressed sequence of unmasked decisions. If every decision before a completion or death was masked, compression removed the boundary. Its earlier progress or completion could then qualify scripted actions after the terminal event for imitation, even when those later actions made no progress.

The actor loss now uses the original segment IDs already computed before mask compression. Regressions show zero imitation gradients for the unrelated successor, while preserving gradients when that successor makes its own progress. The actor, memory, planner and world-model gradient ownership checks pass. This is a demonstrated boundary defect; its frequency in live gameplay was not measured.

## Full learner integration

A full-size CUDA graph check loaded the recorded step-160 student and assessor with fresh optimizers and ran 20 ordinary updates on the supported B=12/T=48 rung. All losses and group gradient norms stayed finite, and snapshot approval reached step 20 without blocking. The labeled stream consumed 320 completion examples, including 44 code-completion positives. Peak allocated/reserved CUDA memory was 6.72/15.55 GB; median update time after the first was 0.875 seconds with concurrent test activity, not a throughput-gate measurement.

The existing PyTorch AccumulateGrad stream warning remains. Source replay, ledger and publications were read-only. No game-performance gate is declared passed. Integration code and results are `runs/completion_validation/hardware.py`, `hardware.json` and `hardware.log`.

Validation: the full suite completed with 342 passes, four teacher-server skips and one outdated imagination fixture missing the newly passed segment IDs (919.04 seconds). The fixture now includes the real input shape and terminal cuts; the failed-test rerun passed. All 27 focused evidence, stream, BC and imagination tests also passed. Ruff check, format checks and `git diff --check` passed. Logs are `runs/completion_validation/{pytest.log,pytest-rerun.log,focused.log}`.
