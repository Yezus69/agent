---
id: Q3-experience-actuation
question: Q3
kind: instrument
author: codex
charter: 36824df8b90e
hypothesis: Preserving goal identity and learning hold-versus-change timing from successful own action sequences supplies reliable prerequisite feedback without discarding the parent's action persistence.
falsifier: Fewer than six unique causally valid positives across two bodies in five game-minutes, fewer than80percent visually correct inspected positives, any accepted pre-credit initiating interaction or positive identical control, incorrect old-weight/optimizer migration, wrong executed-previous-pad provenance, a same-goal rewording resetting its reference, missing source-row updates, or disconnected subsequent reactive control.
primary: Unique visible prerequisite completions per all windows and per body-minute, causal/label coverage, before-after per-action likelihood and actual subsequent pads, correct held-action sampling in imagination and execution. Core-loop instrument only.
base_rate_source: R188
base_rate: 0.25
effect: At least six unique clean successes in20body-minutes from two bodies, retaining the same supply gate. R188 had5/372windows,171graded,201ungraded; it establishes an update path but not a better player.
exposure_body_hours_per_arm: 0.333333
p_success: 0.35
codex_budget_pct: 4
max_hours: 0.25
stop: Exactly3000ticks per body at10Hz then bounded grading/save; earlier only broken instrument, constraint breach or absolute Codex meter11(lastobserved7). Max2pendinggrades/body; archive/count ungraded windows. No failed-supply extension.
arms:
  - name: learn
    what: Continue R1881192updates,149own rows and persistent notebook. Preserve all old model/optimizer coordinates and append only one learned hold-logit row initialized to the R177parent holdprior0.75. Same live and imagined sampling semantics; exact actual-action mixture likelihood.
  - name: control
    what: Continue matched outcome-shuffled twin with identical migration, examples, batches and update counts; no control-arm training play.
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177 base/worldmodel immutable. Appended birth comparator retains zero pad residual and exactly the parent holdprior; old weights and newly created rows are recorded separately by migration review.
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt
  E=/home/yezus/agent/runs/lab/Q3-experience-continuous/20261028-223631/learn/experience.pt
  ~/venvs/gpu/bin/python scripts/experience.py --run ../learn --ckpt "$P" --experience "$E" --device cuda:0 --learn-device cuda:1 --search-device cuda:2 --gpus 2 --envs 4 --minutes 5 --seed 651032 --cap 11 --programs 1 --trial-ticks 30 > ../learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/ladder.py ../learn --out ../gameplay.json > ../gameplay.log
  ~/venvs/gpu/bin/python scripts/squirrel_sheet.py ../learn --out ../gameplay.jpg
---

R188 closes the core feedback-to-motor path on actual SM64. Five own visible outcomes are causally inside their action
windows; every new row appears in all eight attributed batches. Firstpositive231 improves mean prefix logp0.221 and changes
39/360subsequent actual pads under the exact same images/features/goals/clocks/noise. Directed control96.73percent. This is
not a gameplay improvement claim, and the six-success gate failed. All state is retained; R187 remains quarantined.

The previous goal-conditioned head preserved parent pad logits but omitted its action-hold process. R188 neural pad repeats
were65.78percent; this is a measured statistic, not an estimate that95percent changed. The missing hold capability changes
behavior even at zero residual. The new extra output chooses hold versus a fresh pad, initialized from the saved parent's
stick parameter. Exact likelihood of an executed repeated pad includes BOTH ways to produce it: hold and fresh pi(previous).
Hold/release timing can therefore learn from own successful sequences rather than remaining fixed. Live and imagined rollouts
use the same draw with independent hold noise. Actual previouspad is captured before fallback act() mutates agent.prev.

Migration copies every old network coordinate and Adam moment, appending only a zero moment row and the parent holdprior.
Legacy replay's unknown firstprevious is excluded from hold learning while retaining its fresh-pad likelihood; later previous
pads are actual preceding actions. New rows record every previouspad, including overlap boundaries. No old row is relabeled.
The thinker's explicit retain_goal choice carries the exact committed condition/reference across a paraphrase; the algorithm
supplies no game-specific target or condition. Retain must be false when no current goal exists.

The fixed-reference causal judge, continued same-goal2s prefixes, original clocks, duplicate censoring and grading cap remain.
Earlier same-goal references never move to create repeated relative effects. All base/worldmodel parameters stay frozen.
This remains a paced lock-step instrument, not H5 evidence. Fast attainment/termination and useful objective chaining remain
unestablished; a local water exit is never silently promoted into star progress. If the supply gate passes, the next separate
card reads frozen learned/birth/shuffled motor policies with thinker programs off, plus final programs on, on new bodies.
Prior: R185 repaired held action semantics in Squirrel imagination but did not improve gameplay; the current core extension
must preserve those semantics and learn their timing. No continuation-only, OCR or novelty experiment is added.
