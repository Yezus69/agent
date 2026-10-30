# Trace: Q3-review, one live review end to end (10-30)

Run: runs/lab/Q3-review-trace/20261030-082055/rev (card Q3-review-trace, R234: the rev arm's exact command for 10 live minutes).

1. **A life ends.** Body 28's first life after power-on ended at tick 1610 by a sensed death (lives.jsonl); the judge's ring noticed
   the life id change at its next frame and queued (body 28, life 1, born 0, end 1610).
2. **Chosen and shown.** Round 0 took it among the lives whose smoothed sense peaked highest (peak 0.296); 96 of its 1-per-second
   frames, evenly spaced, went on 8 sheets of 4 x 3 (judge_sheets/v000_00_b28_0..7.jpg, sheet 1 looked at: lawn, trees, the castle
   wall, the bridge with Lakitu, in order).
3. **Terra's ratings** (judge.jsonl, s2.jsonl; 22 s, no tool items): the lawn 0.0-0.6; walking to the castle 0.3, 0.8, 1.2, 1.7, 2.7,
   then 3.5 on the bridge; wandering back over the lawn 0.0-1.4; 4.0 at the end before the death.
4. **Labels.** 64 pairs of its frames at least 5 s apart, each stored with both frames' 32-tick observation windows from the replay
   (rows = tick + 473,955) in round 0's chunk in judged/. With the 5-point equal band this trace used, all 64 were "equal": the whole
   life's ratings span 0-4. That band was taken from R233's cross-life tolerance and is wrong inside one life, where ratings do not
   drift: on dev (fine wording, pairs with a known order) a difference of 0.5-1 orders frames right 0.979, 1-2 0.998, above 2 1.000,
   at most 0.5 only 0.616. Q3-review uses a band of 1.0, so the grounds-to-castle steps (0-10 on Terra's scale) become ordered labels.
5. **Sense and learner.** The judged pool grew 4,856 -> 5,836 pairs in 9 minutes (17 reviews, 1,088 pairs); the sense trains one
   Bradley-Terry step per 4 learner updates on samples from the whole pool; learner updates 113,788 -> 115,669.
