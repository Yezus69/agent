# Learning from predicted action consequences

The learner now implements architecture §9.4's gated imagination for the existing discrete action factors. Previously
`w_im` was initialized to zero and never changed, and no imagined actor or critic loss existed. Architecture defaults and
network parameter shapes are unchanged.

Every 500 updates, 64 windows from the existing replay holdout test three separate claims: predicted features beat copying
the initial frame, the predictions depend on the actual actions, and reward/completion predictions beat constant baselines.
Each window supplies one posterior origin after burn-in and up to 12 prior steps. Action sequences are shuffled between
distinct temporal windows, preserving joint controls and their ordering within a sequence. Real and shuffled branches use
identical latent noise. Ambiguous exposures and goal/physical boundaries stop scoring. Both event heads are evaluated on
prior states, under the origin's goal, with targets recomputed under one frozen assessor version.

The constant event baselines use the held-out empirical Bernoulli rate and two-hot marginal. These are the best constant
predictors for those observations; no target enters training. Absent event variation cannot establish a relative improvement,
so it closes the gate. The maximum feature horizon remains reported even when another condition keeps `w_im=0`. Gate results
are applied before the anchor check, so the approved snapshot and its existing sidecar carry the matching horizon and weight.

When the gate opens, every eligible main-window state starts an imagined branch. Nocontrol/lag, real terminals, invalid
hindsight suffixes, and the extra bootstrap endpoint are excluded. Memory, plan and flags stay fixed at their origin values.
World-model rollout and target construction run without gradients. REINFORCE trains the actor and goal encoder; two-hot
value regression trains only the critics. Pause masks, return normalization, min-twin EMA bootstrap, and hindsight's half
critic weight are preserved. Loss weights contain the preceding product of physical/goal continuations and discount, so a
completion is paid once in expectation and later states contribute zero after certain termination.

Reward timing follows the existing supervision and the literal §9.4 equations: `R_L`, `D_goal` and `C_phys` are evaluated at
the current imagined state, then the action advances the RSSM. `R_L` was trained on outgoing shaping, while the event heads
describe the current observation. Moving all heads to the next state would silently shift that reward target. This change
preserves the convention; it does not resolve that modeling limitation or add action inputs to the reward head.

## A measured imitation error

Filtered BC previously compared every potential in a sampled window with its first potential. A goal switch could therefore
manufacture progress. A completion also enabled imitation throughout the window, including other goals. Eligibility now
uses each contiguous goal/terminal segment's own starting potential and completion evidence, with invalid hindsight suffixes
excluded. The potential threshold and override mask are unchanged.

Production sampling and label computation, bootstrap weight 1, seed 1287, 256 windows per recording, T=64 and the 120-second
holdout gave these counts before the correction:

| Recording | BC-eligible scripted ticks | Ticks with unrelated eligibility | Missed qualifying ticks |
| --- | ---: | ---: | ---: |
| `control_validation/live_retry/start0` | 1,396 | 48 (3.44%) | 0 |
| `m3_fix/start0` | 923 | 48 (5.20%) | 38 |

In retry ticks 3328–3391, the two goals improved by 0.00000218 and 0.196924, both below the required 0.2. Their different
starting potentials produced a window-wide gain of 0.348820, authorizing imitation on 48 ticks. Regression tests check the
actual BC gradients, including same-id terminals, masked terminal runs, repeat IDs, goal switches and valid endpoint progress.

## What the recorded model actually knows

The published step-160 model from `m3_fix/start0` was evaluated with its matching replay/PCA coordinate system. The feature
condition alone selected H=12: error 0.9751 versus copy error 1.4040. But at the required four-step action test, error with
real actions was 0.97954 versus 0.98035 with shuffled actions: **ratio 0.99917**, against the required **<0.8**. The event sample
had no completion or reward variation, so those baselines also supplied no passing evidence. Imagination correctly stayed
closed. Better-than-copy prediction alone would have authorized training on a model whose predictions barely distinguish
the tested actions.

This identifies an action-use failure on this holdout, not a proof that pixels lack action information. Improving dynamics
under the permitted inputs/losses remains an open learning problem. No castle-entry improvement is claimed.

## Hardware and validation

An offline test on one RTX 4090 loaded those published weights with fresh optimizer state, ran 20 ordinary full updates,
then forced imagination only for five H=4 and five H=12 hardware measurements. No game ran, and no weights, events or samples
were published into the source run. All 30 forward/backward updates had finite losses. The ordinary phase approved step 20
with `w_im=0`. The B=12/T=48 configuration is the existing supported rung.

| Phase | Eligible imagined starts/update | Peak allocated / reserved GB | Full-update median, first update omitted |
| --- | ---: | ---: | ---: |
| Ordinary, 20 updates | 0 | 6.71 / 15.53 | 1.391 s |
| Forced H=4, 5 updates | 460–525 | 6.08 / 14.68 | 1.149 s |
| Forced H=12, 5 updates | 507–536 | 7.00 / 15.16 | 1.321 s |

The timings include replay and auxiliary streams, with initialization/anchor effects and concurrent test activity. They
establish that the full backward path fits this rung; they do not establish 3 updates/s or a speedup. After the 20 ordinary
updates, a different sampled holdout still rejected imagination (action ratio 0.99901). That is not a controlled learning curve.

Controlled tests additionally show action-consequence learning, independent rejection of action-blind or bad-event models,
matched-noise comparisons, exact terminal returns, gradient ownership, hindsight weighting, seed eligibility, and gate-before-
approval ordering. The existing location holdout reuses posterior reconstruction and no longer computes an unused decoder.
Measurement outputs and reproduction code are in `runs/imagination_validation/hardware.json`, `hardware.log` and `hardware.py`.

The final repository run passed **293 tests**, with four teacher-server skips, in 873.98 seconds. It used the configured
Windows Python with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`; logs and JUnit results are `pytest.log` and `pytest.xml` in the
same measurement directory. The existing CUDA autograd stream warning remains; the graph/eager parameter-gradient comparison
passes. Ruff check and formatting checks pass across `couch/` and `scripts/`. The modified trainer is one line smaller.
