---
id: Q3-experience-anchor
question: Q3
kind: instrument
author: codex
charter: 36824df8b90e
hypothesis: Judging each observation against the same pre-action reference preserves observable effects and supplies enough useful prerequisite feedback to teach shared action sequences before any star.
falsifier: Fewer than six admitted positives across two bodies in five game-minutes, fewer than80percent visually correct inspected positives, any positive identical-frame control, action/frame/anchor misalignment, no successful-prefix motor update reaching subsequent reactive pads, or a frozen parent change.
primary: Visible precommitted prerequisite completions per complete attempt and per body-minute, with unknown/already-satisfied/interrupted coverage and actual observation-to-successful-prefix-to-deployed-pad trace. Core-loop instrument only.
base_rate_source: R186
base_rate: 0.0327868852
effect: Six admitted local successes across two bodies instead of R186 two in61attempts. Same gate, changed observation semantics. No learning-speed or star claim from this supply test.
exposure_body_hours_per_arm: 0.333333
p_success: 0.35
codex_budget_pct: 2
max_hours: 0.2
stop: Exactly3000ticks per body at10Hz then bounded pending grading/save. Earlier only broken instrument, constraint breach or absolute Codex meter6 (last observed4). Do not extend a failed supply test.
arms:
  - name: learn
    what: Continue R186 shared motor/outcome networks, optimizer,35own rows, goal embeddings and notebook. R177 base actor/world model stays frozen. Four natural power-on bodies; two directed thinker experiments and four policy futures.
  - name: control
    what: Continue matched outcome-shuffled twin on identical own experience and update count; it never provides training play.
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177 fixed base plus preserved immutable appended birth network. Programs-off frozen reads only after supply gate passes.
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt
  E=/home/yezus/agent/runs/lab/Q3-experience-loop/20261028-215237/learn/experience.pt
  ~/venvs/gpu/bin/python scripts/experience.py --run ../learn --ckpt "$P" --experience "$E" --device cuda:0 --learn-device cuda:1 --search-device cuda:2 --gpus 2 --envs 4 --minutes 5 --seed 651030 --cap 6 --programs 1 --trial-ticks 30 > ../learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/ladder.py ../learn --out ../gameplay.json > ../gameplay.log
  ~/venvs/gpu/bin/python scripts/squirrel_sheet.py ../learn --out ../gameplay.jpg
---

R186 supplied2correct successes/61attempts and280updates. The complete motor path is now measured on real SM64: all61
actual sequences match archive;19neural trials reconstruct from saved model, actual observation and retained noise.
Both accepted outcomes were visually correct and changed later goal-conditioned actions. The six-success gate failed.

The reviewer also identified a specific feedback starvation: asking whether a meter refills in a reversed movie correctly
answers no, although the forward attempt succeeds. Exact whole-array equality additionally discards a good success when
judges disagree about an unrelated occluded frame. Those are neither human relabels nor permission to pay ambiguous events.
This revision always keeps the exact pre-action image as a fixed reference. Each later image is judged relative to that same
reference, independently of display order. The second call permutes observation presentation only. After alignment by retained
indices, disagreement becomes unknown at that observation. Initialfalse and two consecutive jointlytrue observations are
required; only all jointlyfalse observations yield a negative. Either interruption excludes the whole attempt.

Precommitted conditions are observable states or effects relative to the initial image. No game or object name appears in
algorithmic rewards. The first four NEW attempts have identical-image controls, including after checkpoint continuation.
No R186 labels are changed. Positive sequences teach the original ordered motor prefix through first jointtrue; the whole
actual sequence trains Q. Thinker usefulness and next-enabled evidence remain separate hypotheses in persistent memory.

This still has two measured limitations: delayed thinker plans can become stale during play, and imagined30step policy
sequences in R186 differ from actual reactive execution on25–30steps. The Q loss cannot certify useful search. This card
measures the feedback and shared motor path; only new-body frozen programs-off gameplay can establish learned execution.
No world-model claim, H5 claim or architecture switch follows from a supply pass. Review: runs/reviewer_20261029/experience/.
