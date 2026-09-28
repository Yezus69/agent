# D5 result (2026-09-28 11:45 CDT): gated distillation on b2 + b3 planner windows. Offline only

Verdict: all pre-registered offline bars passed. D5 imitates the FM3 planner far better than D4 on held-out b3 play (NLL 1.13 vs 1.83) and is
unchanged on b2 (0.906 vs 0.901). Goal-free output is exactly r5a's (max diff 0.0). One caveat the NLL hides: on held-out b3 the argmax stick
of D5 points toward the goal less often than D4's (0.377 vs 0.446; the FM3 planner itself 0.480). Nothing here shows that D5 reaches goals or
lands acts better online; that is the main session's online test.

Model: runs/s3/d5/policy.pt (Policy.load; gate: base = r5a frozen, branch = grown r5a trained here). Trained by
`scripts/hindsight.py distill --cache "runs/b2/cache,runs/s3/cache/b3_*.npz" --held p2_e2,b3_e2 --steps 2000` (D4's settings: batch 48,
lr 3e-4, beta 1.0, free 0.5, seed 0). Train goal windows 200,539 (b2 p1+p2 minus held, b3 envs 0-19), held-out 22,894 (b2 p2_e20..23, b3 envs
20-23). Best held-out step 1,750 (logs: runs/s3/d5/distill.log, policy.jsonl). b4-b7 are not in D5: their acts near goals include deliberate
exploration (--explore-act), not the planner's choice (pre-registered; the landed-windows-only variant was not run).

## Held-out action NLL and argmax stick toward the goal (runs/s3/d5/eval.py, the same 2,048 windows per set for both networks)

| held-out set | net | NLL real goal | NLL decoy goal | gap | toward real | toward decoy | planner's own toward |
|---|---|---|---|---|---|---|---|
| b2 (fm2 planner) | D4 | 0.901 | 1.297 | 0.396 | 0.472 | 0.402 | 0.461 |
| b2 (fm2 planner) | D5 | 0.906 | 1.303 | 0.397 | 0.458 | 0.402 | 0.461 |
| b3 (FM3 planner, ground points, Sight) | D4 | 1.827 | 2.156 | 0.329 | 0.446 | 0.329 | 0.480 |
| b3 (FM3 planner, ground points, Sight) | D5 | 1.129 | 1.539 | 0.410 | 0.377 | 0.309 | 0.480 |

Combined held-out set during training (512 windows, the checkpoint rule): real 0.997, decoy 1.393, toward 0.393 vs 0.327.

Pre-registered checks:
- b3-held real NLL below D4's: 1.129 vs 1.827. PASS.
- b3-held real-decoy gap at least D4's: 0.410 vs 0.329. PASS.
- b2-held within 0.05 nats of D4: 0.906 vs 0.901. PASS.
- Property: max |output - r5a output| (stick logits, button logits, value) = 0.0 on 20,480 held-out goal-free ticks and 0.0 on goal-free ticks
  inside goal windows (1,723 on b2, 2,349 on b3), re-checked on the saved file. PASS.

## Reading
- The FM3 planner's behaviour was new to D4 (NLL 1.83 on b3 vs 0.90 on b2). D5 learns it (1.13) without losing b2.
- The goal still carries information in D5 (real-decoy gap 0.41 nats on b3).
- Toward is lower. The FM3 planner picks 4-s programs by predicted outcome under the camera: walk-then-turn, walk then act, and walking to a
  Sight goal's ground point rather than the act point the network is shown. Its most likely stick is therefore less often screen-aligned with
  the goal. D5 copies that; D4 carries fm2's more direct stick. Which one arrives more often online is open. Recommended online test: D5 vs D4
  vs D5 with decoy goals on the D4 protocol (seed 13300, 24 x 4,500 ticks, drills, telemetry arrival), plus the Sight-goal post episodes.

## Incident
My waiter script was launched twice, so two identical distillation processes ran for the first ~2 minutes (the extra one was found at ~19 GB RAM
each and killed by PID). Training is deterministic: the duplicated step-250 rows in policy.jsonl are identical. The saved file comes from the
surviving process (best step 1,750), and the property was re-checked on it.

Files: runs/s3/d5/PREREG.md, run.sh, eval.py, eval.json, eval.log, distill.log, policy.jsonl, policy.pt.
