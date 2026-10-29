---
id: Q3-drives-audit
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: A place sense pooled across the screen's width and trained with reafference positives (frames on either side of the agent's own still or camera-only presses are one place), with an efference gate on pays (no pay within 2 s of the agent's own camera press, and only after the stick was pushed on at least half of those 2 s; the views are still recorded as seen), makes the never-seen frontier drive pay new places instead of new camera views on R177's recorded practice, which R182's ungated drive did not.
falsifier: On the second half of R177's replay (first half primes the lineage memory; evaluator telemetry only), the v2_gated arm fails any of five rules declared now. Camera - its share of pays with an own camera press in the 50 ticks before exceeds 1.25 times that share of ticks. Water - its share of pays in water exceeds the share of ticks in water. New - the share of its pays within 3 s after the evaluator's first entry by any body into a 400-unit cell exceeds the base rate of such ticks by less than 0.15. Frontier - its pays per tick in the painting room, Bob-omb Battlefield and the lawn are under 3 times those on the castle grounds. Invariance - more than 25 percent of still windows that contain an own camera press map their two ends further apart than the radius.
primary: The five rule numbers for v2_gated in audit.jsonl (phases audit and invariance), beside the same numbers for old_ungated (R182's drive) and old_gated (the gate alone).
base_rate_source: R181
base_rate: 0
effect: R181 - the old place sense's ungated pays failed the camera rule (0.284 of pays after a camera press vs 0.209 of ticks) and the water rule (0.27 vs 0.22).
exposure_body_hours_per_arm: 0
p_success: 0.45
codex_budget_pct: 0
max_hours: 0.75
stop: The cap; earlier for a crash.
arms:
  - name: learn
    what: v2 place sense pretrained 3000 updates on half the 13 clean stores and half R176's practice replay (not the audited one), gated frontier drive
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177's recorded practice by this lineage replayed; nothing acts or learns in the game; the old place sense (Q3-place-audit3) read ungated and gated beside it
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn
  O=/home/yezus/agent/runs/lab/Q3-squirrel-practice4/20261028-143348/learn/learner_replay.npz
  ~/venvs/gpu/bin/python scripts/drives_audit.py --run .. --labels $L --replay $P/learner_replay.npz --telem-run $P --own $O --old-place /home/yezus/agent/runs/lab/Q3-place-audit3/20261028-193505/place.pt --updates 3000 --device cuda:0
---

**Why.** R182: the never-seen place drive was farmed by the camera within five live minutes, because a new camera angle on a
known place looks like a new place to a view-based sense. Animals solve this with the efference copy: a change of view that
the animal made itself with its own eyes or head is not a change in the world (von Holst and Mittelstaedt 1950). Two general
repairs, no game knowledge: the agent knows its own pad, so (1) frames on either side of its own still or camera-only presses
are trained as the same place, and the encoder pools across the width so a yaw turn changes it less; (2) a new view seen
within 2 s of its own camera press is stored as seen but never paid, so turning the camera can never pay. This audit decides
whether the live frontier card uses them. The rules and the first-half priming are declared before scoring.
