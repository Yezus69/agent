---
id: Q3-visual-credit
question: Q3
kind: instrument
author: codex
charter: 36824df8b90e
hypothesis: Removing action history from the future target lets the continuing complete squirrel learner improve predictions of observed consequences under executed pads beyond matched shuffled-action updates, while preserving its existing actor and critic update path.
falsifier: A nonfinite or disconnected update, an action-masked visual rank above chance, or no improvement beyond the frozen parent and auxiliary-action-shuffled arm on held-body factual-versus-swapped future prediction; predictive gains alone cannot establish better gameplay.
primary: Held-body factual-versus-swapped future visual error rank at 0.8 and 2 seconds, observation-only targets, exact same real SM64 windows before and after; diagnostic only.
base_rate_source: R177
base_rate: 0
effect: Legacy command accuracy remains 0.727 at 0.8 seconds with future frames clamped on 384 real windows, versus chance 0.2; its posterior target changes when only target-side pads change. Require factual future rank to increase by at least 0.03 beyond both frozen and shuffled at both horizons, and factual error to fall without a worse factual-to-shuffled error ratio.
exposure_body_hours_per_arm: 0
p_success: 0.35
codex_budget_pct: 0
max_hours: 0.3
stop: At 200 complete updates or 240 training seconds per arm, whichever comes first; stop immediately for nonfinite values, runtime failure or a constraint breach. No extended training from a falling loss. No rung claim.
arms:
  - name: visual
    what: R177 continuing model and optimizers, independent raw visual target and shared rollout randomness; all existing learner components update on real own replay.
  - name: legacy
    what: Identical initial state, own replay draws and budget, with the old posterior-target auxiliary loss.
  - name: control
    what: Identical visual arm except the auxiliary future action sequence is shuffled across samples before predicting the actual future; other targets remain identical.
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177 parent scored on the same held-body windows before any update; immutable.
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  ~/venvs/gpu/bin/python scripts/squirrel_signal.py --run ../visual --ckpt "$P" --labels "$L" --mode visual --device cuda:0 --updates 200 --max-seconds 240 > ../visual.log 2>&1 &
  p1=$!
  ~/venvs/gpu/bin/python scripts/squirrel_signal.py --run ../legacy --ckpt "$P" --labels "$L" --mode legacy --device cuda:1 --updates 200 --max-seconds 240 > ../legacy.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_signal.py --run ../control --ckpt "$P" --labels "$L" --mode visual_shuffled --device cuda:2 --updates 200 --max-seconds 240 > ../control.log 2>&1 &
  p3=$!
  wait "$p1"
  wait "$p2"
  wait "$p3"
---

This is an instrument inside proposed Q3, not its learning primary. The complete existing recurrent learner updates its world
model, actor, critic and ensemble from retained own play. There is no new game, telemetry target, object annotation, teacher
demonstration or restore. The parent was previously trained on these stores; this is a diagnostic of continuation, not a claim
of unseen-experience generalization. Held bodies separate this continuation's samples only.

The materially different target is the frozen observed feature tensor itself. The former posterior target included the same
future actions the classifier had to identify. The new loss combines open-loop factual prediction with candidate ranking and
uses shared stochastic samples across alternatives. The action-masked inference falsifier gave exactly 0.2 on real clips in
runs/reviewer_20261028/visual_patch_inference.json. Predictable behavior remains a possible observational confound.

The first actual update records its real source row, preceding and executed-next pads, observed rewards, discounted targets,
gradient norms and the actor distribution before and after. Every arm retains its parent lineage and optimizer. No baseline
or existing learned state is overwritten. Legacy score is explicitly marked as containing actions in surgery output.

Before attributing a gameplay improvement, frozen new-seed real-time play must compare the actual weights and expose the
existing requested-versus-executed action-history defect. This card cannot establish the missing within-course reward,
object interaction, thinker integration, transfer, or a star. A failed prediction gate stops this candidate here.
