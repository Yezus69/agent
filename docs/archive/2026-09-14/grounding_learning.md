# Learning the object the teacher actually named

The grounder was trained with mismatched instructions and targets. A delayed new proposal supplied a box on its source frame, but the learner conditioned that box on the goal active on that frame. Its next three seconds of labels came from the actor's existing target tracker, which could still be following the previous goal. Accepted boxes on `keep` replies were stored in `macros` and never trained the grounder.

This correction implements the teacher-box supervision in architecture §§4.4 and 5.6. It does not change the network, optimizer, losses, tracker thresholds, rewards, or architecture defaults.

## Evidence in the recordings

The audit reads frozen features, recorded actions, immutable goals and teacher boxes. It does not use privileged game telemetry.

| Recording | Source boxes paired with goal cosine < 0.9 | Propagated labels before reply, from a different template | Ignored keep boxes |
| --- | ---: | ---: | ---: |
| `control_validation/live_retry/start0` | 3 / 5 | 30 / 30 | 28 |
| `m3_fix/start0` | 6 / 13 | 81 / 81 | 63 |

A different template establishes different tracking provenance, not necessarily a different physical object: a teacher can rebox the same castle. Source labels also included one and four frames, respectively, with no active goal at all. The original measurements and reproduction code are in `runs/grounding_validation/provenance.json` and `provenance.py`.

## Correction

`learn/grounding.py` binds every example to the proposing embedding, type, source frame and box. It initializes the existing CPU tracker from the mean of the frozen source-frame box patches and that box's center, then replays the intervening frames. The configured three-second propagation interval includes only positive, non-lost hypotheses. Missing source history, pre-PCA frames, gaps and resets stop propagation. Losing a track does not manufacture an invisible-object label.

Keep boxes resolve their text/type from the immutable instance referenced by the reply. Their source IDs occupy a separate, stable namespace derived from macro row indices. Training excludes every fifth source, including its propagated labels; validation now includes held-out keep boxes. Overlapping labels retain the latest source and its holdout ownership. Empty boxes on the feature grid provide no spatial target.

The grounder receives these label inputs directly. Contract, intent and target-node heads retain their original goal inputs, including under hindsight relabeling. Grounding no longer depends on a map snapshot or on the actor having committed the proposed goal. The actor tick and publication formats are unchanged.

## What learning improved, and what did not

A controlled replay experiment trained the production 256-wide, two-block grounder from identical initial weights for three seeds, comparing old supervision, corrected new-proposal supervision, and corrected supervision including keeps. Each fit ran 1,000 AdamW updates with the configured SEM learning rate, weight decay and warmup, using BF16 autocast and FP32 parameters on an RTX 4090.

This is a conditional supervision experiment: batches of 32 sample uniformly among unique labeled ticks from the complete recording. It does not reproduce the main learner's window sampling, recency exclusion or wall-clock rate. Every method uses the same held-out source boxes; their full propagation intervals are excluded from training. Recordings are fitted separately because their frozen PCA coordinates differ. All checkpoints at 0, 100, 300 and 1,000 updates are retained, not just the best checkpoint.

On the same four/eleven new-proposal training boxes, corrected conditioning raises mean top-patch accuracy from 50.0%/66.7% to 100%/100%. With keep boxes included, the model fits 100% of 26 training source boxes in the retry and 94.6% of 62 in M3. This establishes that the corrected targets can be learned; it does not establish useful generalization.

Held-out results at update 1,000, averaged across three seeds:

| Recording / method | Held-out boxes | Top patch inside box | Mean 3×3 IoU | Probability mass inside box |
| --- | ---: | ---: | ---: | ---: |
| Retry / old | 7 | 14.3% | 0.0835 | 0.0975 |
| Retry / corrected proposals | 7 | 0% | 0 | 0.00036 |
| Retry / corrected + keeps | 7 | 0% | 0 | 0.00482 |
| M3 / old | 14 | 31.0% | 0.0736 | 0.2177 |
| M3 / corrected proposals | 14 | 28.6% | 0.0585 | 0.2298 |
| M3 / corrected + keeps | 14 | 31.0% | 0.0893 | 0.2504 |

The retry overfits strongly. Corrected combined supervision initially reaches 33.3% held-out top-patch accuracy at update 100, then falls to zero. M3's small IoU/mass gains do not establish a general improvement. The boxes are teacher labels, the holdouts are tiny and from the same recording, and temporal target identity is unannotated. Grounder generalization and navigation remain open; no eligibility or gameplay gate is declared passed.

The next research decision is how to generalize from sparse, noisy, temporally correlated box supervision. These results do not support simply increasing the number of gradient updates. The present change removes incorrect conditioning and recovers discarded supervision without changing the specified model to fit this experiment.

Detailed results, all seeds and the exact reproduction script are `runs/grounding_validation/learning.json`, `summary.json` and `experiment.py`. The 18 fits took 265.5 seconds. Run the experiment from the repository root with `python -m runs.grounding_validation.experiment`.

## Validation

Regressions cover delayed teacher replies, distinct active/proposed goals and targets, source-frame reconstruction, burn-in, lost tracks, resets, overlap ownership, keep-source stability, held-out keep validation, and actual learner gradients. With fixed teacher labels, changing the active goal, recurrent state or ledger leaves grounding gradients identical. The small two-object learning regression holds pixels fixed and learns two different requested targets; the old identical active-goal input cannot distinguish them.

The full-size integration check loaded the published step-160 student and assessor from `m3_fix/start0`, with fresh optimizers, and ran 20 ordinary updates on the supported B=12/T=48 rung. The real CUDA graph path consumed 1,607 grounding labels: 47 exact source labels and 1,560 propagated labels, including 1,114 from keep replies. Every embedding/type matched its owning source and all held-out source IDs were excluded. Eighteen supervised batches produced finite, nonzero grounding gradients; two unlabeled batches correctly produced zero loss. Approval reached step 20, unblocked, with imagination still closed.

Peak allocated/reserved memory was 6.72/15.55 GB on the learner's RTX 4090. Median update time after the first was 0.921 seconds, with concurrent test activity, so this is a capacity/integration check rather than the 3 updates/s gate. The source recording, ledger and publications were read-only; no game ran. The exact script and measurements are `runs/grounding_validation/hardware.py`, `hardware.json` and `hardware.log`.

The full repository suite passed 332 tests with four teacher-server skips in 912.64 seconds (`pytest.log` and `pytest.xml` in the measurement directory). The final grounding suite, including the subsequently added two-object learning regression, passed all 13 tests. The existing CUDA AccumulateGrad stream warning remains; the actual graph/eager parameter-gradient comparison passes. Ruff check, format checks and `git diff --check` passed.
