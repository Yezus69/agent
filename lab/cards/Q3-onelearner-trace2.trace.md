# Trace: Q3-onelearner-trace2, one example end to end (10-29 23:51 - 10-30 00:07)

Run: runs/lab/Q3-onelearner-trace2/20261029-235105/learn (the exact learn command of Q3-onelearner, 14 live minutes, ratio 16,
sense smoothed 0.9 and paid in steps of 0.5; bootstrap chunks 0-2 of runs/lab/Q3-onelearner-boot). Exit 0.

1. **Captured frames and the judged pair.** Live round 0, pair r000_01 (judge.jsonl; sheet judge_sheets/r000_01.jpg, looked at):
   A = body 22 at tick 3010 (castle lobby by a star door), B = body 31 at tick 4310, the moment paid most in its second (+1.71).
2. **Thinker's answer.** gpt-6.1-terra, the Step 1 prompt: "B" - "Mario is inside the course in B, while in A he is still in the
   castle." The evaluator's telemetry (evaluation only) puts B on the castle grounds (level 16, (82, 339, 4206)) and A in the
   painting-room zone: the answer is wrong. Label y = 0.0 (B more), kept into judged/c0003.npz.
3. **Progress label to sense update.** p(B) - p(A) on the pair's 32-tick windows: +0.42 at ps0.pt (78,333 updates), +0.55 at
   ckpt_u79463, +1.15 at ckpt_u80654, +2.86 at learner.pt (81,590): the sense followed the (wrong) label. Sense held-out accuracy on
   Terra's bootstrap pairs 0.86 throughout (learn.jsonl ps_val_acc).
4. **Written reward.** Body 31 rows 318104, 318107, 318113 (= tick 4310 + 313803): +0.532, +0.537, +0.637 (sum 1.71, the paid
   value of the moment); 608 progress writes per minute in the whole fleet (52,000 before the fix, R223).
5. **Critic target.** Exact returns G at those rows: -0.076, -0.610, -1.814 - the later writes of the same life (the sense
   lowered its value again; the life ended at the 6-minute restart with +0.67 kept, no death, no forfeit) outweigh the paid step.
6. **Actor update and changed choice.** trace.json: body 23, +0.516 written at row 313824 (tick 21); the policy at the state 10
   ticks earlier before (78,333 updates) and after (78,554): stick distribution moved by total variation 0.069, value 0.18 -> 0.00,
   progress 0.72 -> 0.12.

**What the trace changed before the launch.** Of the 32 live-judged pairs, the moments the policy was paid most for were on the
castle grounds 14 times, and Terra preferred such a grounds moment over a castle or painting-room moment 3 times in 6 (random pairs:
about 3 percent): the round selects exactly the views that fool both the sense and the judge. Adding one generic sentence to the
prompt ("Use everything the screens show to tell where Mario is, including what the HUD displays.") on the same sheet images: the
live pairs with different stages 13/20 -> 15/20 (all three grounds-as-course errors fixed, one left), the dev set hub 46 -> 48 of
48, same-progress 46 -> 48 of 48, course 47 -> 47 of 48 (runs/lab/Q3-terra-judge/hud). The live judge uses it from the launch on.
