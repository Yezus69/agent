# Why the control bootstrap fails

Evidence from `runs/m3_fix/start0`, recorded before the anchor-gate correction. This is an experiment record, not an architecture change. The implementation specification remains `COUCH_agent_architecture.md`.

The recorded failure does not support either a misplaced action label or a small-box-only explanation. The IDM fits its training transitions but generalizes poorly. The servo receives sparse, discontinuous measurements even while the tracker reports a target as present. Increasing the strength of those measurements made prediction worse.

## Inverse dynamics

All 17,999 recorded transitions have `a_exposure[t] == a[t-1]`. The production sampler pairs `F[t-1]` and `F[t]` with `a_exposure[t]`; the actor evaluates the same pairing. The native build identified by the binary manifest reads the action before updating and rendering each frame and captures the current backbuffer before presenting it. Neither inspection found a command/frame shift.

The experiment trains the production 2304→1024 IDM on the recorded frozen features, with the configured summed cross-entropy, loss weight, AdamW learning rate, weight decay and warmup. Every fifth transition is held out, matching production. Training and evaluation use FP32. The complete recording is available from the start of this offline experiment; these are optimizer updates, not minutes of online learning.

| Updates | Training non-neutral stick accuracy | Held-out non-neutral stick accuracy |
| ---: | ---: | ---: |
| 500 | 8.0% | 5.2% |
| 1,000 | 16.8% | 6.8% |
| 2,000 | 39.2% | 8.0% |
| 4,000 | 74.0% | 8.5% |
| 6,000 | 96.8% | 8.7% |

Held-out stick cross-entropy rises from 2.78 at update 500 to 4.77 at update 6,000. Shifting the labels by −2, −1, +1 or +2 ticks does not improve accuracy: at 2,000 updates the five alignments score 7.1%, 6.4%, **8.2%**, 7.0%, 6.4%. The shifted experiment trims endpoints and draws fresh batches, so its zero-offset result differs slightly from the first experiment.

The reproducible CLI matches the original FP32 result. BF16 training with FP32 evaluation reaches 96.7% training accuracy and 8.8% held-out accuracy at 6,000 updates, so the training/evaluation precision difference does not explain the gap.

The old anchor regression explains later stagnation in the live run, but not this initial generalization failure: before its first rollback, the published model at step 160 already had 1.5% held-out stick accuracy over 404 non-neutral transitions. The isolated experiment eliminates rollback entirely.

This establishes overfitting under the current training setup. It does not establish that action information is absent from pixels. The interleaved holdout shares neighboring frames with training and is an optimistic within-recording test, not a new-run generalization test. The native movement code carries momentum and limits turning; a short transition can reflect earlier actions. The current input, exact-cell labels, collection policy and model capacity remain coupled hypotheses. Increasing updates alone is not supported by this result.

## Tracking and measured action effects

There are 11,090 active primary-target ticks after PCA and 4,436 ticks marked not lost. Of those not-lost ticks:

- 81.5% have zero connected-component area.
- 5.9% have exactly one patch of area.
- 93.1% have at most four patches of area.

This is allowed by §4.4: a local confidence between 0.5 and 0.6 preserves tracking while producing no component above the area threshold; the lost grace period also preserves low-confidence hypotheses. A target being marked not lost therefore does not guarantee a usable size measurement.

Large templates do not avoid the failure. Replaying 97 accepted primary templates for 100 ticks gives mean lost fractions of 30.3% for 1–3-patch templates, 19.4% for 4–9 patches and 41.1% for at least 10 patches. Only one of 112 post-PCA LIVE boxes contains no patch center. Widening every box is not supported by these measurements.

Replaying the specified effect-table eligibility rule yields 832 isolated, unambiguous control samples. At evaluated samples, the median prior count for the current target/control is one. About 11.5% of these samples cross between zero and nonzero area; 62.3% of the 154 samples with `abs(Δlog_area) > 0.5` touch zero area. These jumps enter the effect table as apparent action effects.

Two plausible EMA corrections were tested against the unchanged implementation. Both retain the specified decay and persistent-prior count. The first initializes a control's mean from its first sample. The second divides exponential sums by their accumulated weight. Predictions are scored before consuming each new sample; this is a sequential replay comparison, not a new policy rollout.

Replay exposes template-value changes but not a rebox that produces an identical template. The diagnostic resets on the changes it can observe; the JSON records this limitation. It reproduces the run's 15 trust resets.

| Estimator | Next-step potential MAE | Change-sign accuracy | Log-area MAE |
| --- | ---: | ---: | ---: |
| Current zero initialization | **0.02247** | **48.6%** | **0.3116** |
| Initialize from first sample | 0.02791 | 48.3% | 0.5147 |
| Normalize exponential weights | 0.02512 | 47.6% | 0.4179 |

The corrections improve early steering in a clean synthetic motion field but increase potential prediction error on the recorded data by 24.2% and 11.8%. Neither was applied. A more confident estimate of a noisy tracker measurement is not an improvement.

## Matching geometry

A paired experiment undoes whitening for template matching while retaining the same 128 PCA dimensions, tracker code and thresholds. It multiplies stored features by the inverse column norms of `W_p`; the normalized columns are orthogonal to within 1.2e-6. This is an explicit deviation from §4.4, confined to the diagnostic.

The experiment initializes each of the same 97 templates at its sent-frame box and replays 100 subsequent ticks without further teacher corrections. Temporal metrics include lost ticks and weight templates equally. Source precision is the fraction of component patches inside the teacher's box on that same frame; it is defined for 96 nonempty components in each variant. Margins exclude six full-frame boxes.

| Measurement | Specified whitened matching | Unwhitened matching |
| --- | ---: | ---: |
| Mean local confidence | 0.419 | 0.627 |
| Lost ticks | 33.2% | 9.1% |
| Zero-area ticks | 83.7% | 38.5% |
| Source inside/outside cosine margin | 0.457 | 0.636 |
| Source component precision | 54.5% | 49.5% |
| Broad-component ticks | 0.43% | 7.33% |

Source margins improve on 90 of 91 boxes with an outside region. But component precision falls, especially for the seven 1–3-patch boxes: 33.0% to 12.8%. Here “broad” means more than `max(10, 4 * source-box support)` patches, an exploratory diagnostic cutoff. An approaching target can legitimately grow; broad components do not establish leakage.

Teacher boxes are unverified labels, source agreement is not future target identity, and overlapping clips are not independent samples. These measurements support testing the matching geometry, not adopting it. No temporal identity annotations establish that the higher-confidence tracker follows the right object. The production tracker remains unchanged.

## Corrections made

`Actor.controllability` previously returned before updating the raw probability EMA whenever the IDM was unarmed. It now updates for a valid selected factor on unambiguous, non-neutral exposures. Arming still controls entry into `nocontrol`; observations before arming do not accumulate its 30-tick trigger. This restores the raw signal used by neutral injection and the vital-bar death condition in §4.6(b).

The pointing coherence gate averaged normalized patch vectors, while the tracker template averaged raw PCA features and normalized the result. Unequal patch norms could make the gate approve a template dominated by background. It now evaluates the actual template construction and uses the same half-open box boundaries. No tracking threshold, area estimator, action authority, reward or architecture default changed.

The first live validation stopped at tick 3,182 because Windows rejected `learner_stats.tmp → learner_stats.json` with `WinError 5`. A stats write used plain `Path.replace`, so a transient sharing failure killed the learner and then the run. It now uses the existing retrying atomic replacement function used by weight publishing. A regression drives the actual logging loop through a failed replacement and a successful retry, checking that readers retain the old valid JSON until the new file is published.

Regression tests exercise the pre-arming EMA and arming boundary, invalid factors, neutral/ambiguous exposures, unequal-norm foreground/background patches, and a box ending exactly on patch centers. These corrections do not establish castle entry or solve the control-learning gate.

Validation before the subsequent stats-lock correction: all 245 tests passed with llama-server available, in 998 seconds. PyTorch emitted one autograd stream-mismatch warning. Ruff check and formatting checks passed. The full test output is `runs/control_validation/pytest.log`.

After the stats-lock correction, all 15 focused runtime and regression tests passed in 192 seconds (`runs/control_validation/focused.log`). Each of the three edited production files is smaller.

## Live validation

The retry at `runs/control_validation/live_retry/start0` completed 7,200 ticks, 12 game minutes, on seed 1 with the configured SM64 adapter. Actor and teacher shared one 4090; the learner ran on the other. Both worker processes exited successfully. This is one bounded operational check, not the five-start M3 gate or a controlled comparison of policies.

- The learner reached full update 524, approved step 520, and applied 91 publishes. Swap median was 0.44 ms and p99 0.64 ms. Version 91 and the two retained blobs/sidecars exist in `pub/`.
- There were no anchor restores. No skill anchors existed, so this exercises approval before anchors exist, not the measured KL gate.
- The map ended with 10 nodes, `tau_merge = 0.733914` and `tau_loc = 0.58`. The ledger contains eight rows, with zero crossings or completions.
- At tick 2,680, raw `ctrl = 0.291` while the IDM was unarmed and `nocontrol = 0`. At tick 4,810, raw `ctrl = 0.0333` and the detector remained unarmed. The corrected path was exercised live.
- The IDM eventually armed on the stick under §4.5's two-times-chance rule. Its final held-out accuracy was 9.47% over 961 non-neutral stick transitions, far below M1's 70% gate. There were 138 `nocontrol` ticks after arming.
- Tick p50 was 20.7 ms and p99 42.7 ms, exceeding the 40 ms gate. One tick exceeded the lag threshold. Teacher JSON validity was 1.0.
- No telemetry entry, verified crossing, completion, root event or death occurred. Sampled frames at 3, 6 and 9 minutes show Mario outside; the final frame shows the pause menu outside the castle. No entry film was generated.

The final runtime correction survived this retry. The run does not establish better navigation. Scores, timing and final model metadata are in `m3_start.json`, `run.json` and `pub/sidecar-91.json`; pre-arming observations are in `runs/control_validation/retry_samples.jsonl`. The temporary teacher server was stopped after validation.

## Reproduction

From the repository root, using the configured Python environment:

```bash
python -m scripts.diagnose_idm runs/m3_fix/start0/replay --out runs/idm_diagnosis/reproduced.json
python -m scripts.diagnose_idm runs/m3_fix/start0/replay --out runs/idm_diagnosis/bf16.json --precision bf16
python -m scripts.diagnose_servo runs/m3_fix/start0/replay --out runs/servo_diagnosis/reproduced.json
python -m scripts.diagnose_tracker runs/m3_fix/start0 --out runs/tracker_diagnosis/reproduced.json
```

Original detailed results are in `runs/idm_diagnosis/learning.json`, `runs/idm_diagnosis/shift.json`, `runs/servo_diagnosis/ema.json` and `runs/tracker_diagnosis/reproduced.json`. They include per-factor results and sample counts. The diagnostics read recorded features, actions and teacher boxes; privileged game telemetry is not an input. Telemetry is used only by the existing owner-side live scorer.
