# Next session brief (written 10-30 11:20 at the owner's question "what would you do next")

**Goal (unchanged):** one general agent that learns any video game from screen, pad and a text brief, from its own experience,
learns new skills efficiently and in the end surpasses humans. SM64 is the test bed.

## Where things stand (docs/STATE.md has the detail)

- The system: R177's world model + actor (couch/agent/squirrel.py), one reward - the change of a 20-s median of a progress sense
  (R232), the sense trained on gpt-6.1-terra's reviews of whole lives of the agent's own play (R233, R237): one call per life that
  just ended, 96 frames in time order, Terra's own milestones, reviewer instructions, high effort, finer wording; 64 same-life
  pairs per review as labels (1-point equal band). A death costs 1.0.
- R237 SP: from R232's state, 60 min - frozen course entries before a first death, last four reads, 130/192 (26, 31, 33, 40 of 48)
  vs 78/192 with the old pairwise judge; training course entries per block 18 -> 44. One seed per arm.
- The open bottleneck: inside the course every life stalls by the barred gate (closest approach to the summit median about 8,900;
  top tenth climbs about 300 units; closest to the Chain Chomp's post 597 once, otherwise 1,122). No star yet.
- Best state: runs/lab/Q3-review2/20261030-095014/rev/learner.pt (+ learner_replay.npz, judged/); milestones
  runs/lab/Q3-terra-review/dev/rubric/rubric.json. The exact command is in lab/cards/Q3-review2.md (rev arm).

## Recommended order (owner decides)

1. **Ratify Q4** - drafted in lab/proposals/2026-10-30-Q4-draft.md (primary: bodies climbing above y 1,600 in the course before a
   first death, R237's last read 0 of 48; no-regression lines on course entries and castle reach against q4_parent, the baseline
   registered from R237's final checkpoint). When the owner says "ratify Q4": copy the draft to lab/QUESTION.md with status open,
   then run, as a plain command of its own, `python scripts/lab.py decide --ratify Q4 --who owner --quote "<his words>"`. Then C0
   (the evaluator's depth measure, four frozen reads of q4_parent, a 10-minute trace) and C1 as the draft says.
2. **A 3-hour learning card** from R237's rev state: learn (reviews) on cuda:0, control (--judged-shuffle 1, labels permuted inside
   each review chunk) on cuda:1, frozen copy = R237's final checkpoint (add it to lab/baselines.json), watcher on cuda:2. Primary:
   in-course depth (scripts/keeps.py --depth 1: closest summit approach and climb per course visit, by hour); beside it frozen
   course entries (no-regression line: R237's last four 130/192). Read hourly; stop only for a broken instrument or the Codex cap.
3. **If depth stalls while course entries saturate:** judge-side, not learner-side - review the course part of lives more densely
   (frames from the course entry to the end of the life), so the labels resolve the trench, the ramp and the climb.
4. **Then the second game (B4):** the same code on ViZDoom (couch/adapter/doom.py) with a Doom brief, Terra writing its own
   milestones and reviewing whole lives. This is the real test of "any game" for the review recipe.

## Rules learned today (keep)

- Test the thinker with whole lives in time order before any negative (R228 was a harness failure; memory note
  feedback-test-s2-with-full-context-2026-10-03). Check reasoning tokens, image tokens and the system prompt.
- Labels only from pairs inside one review: ratings drift between reviews (R233's failed cross-life in-course bar).
- Never store full observation windows per pair: 24 anchor frames per review, pool capped (R235's OOM).
- Never pay a life's best-ever level (R230: pays each zone's view spread); pay the change of a robust level (R232).
- The Codex app-server answers about one review at a time per process: shard offline review jobs across processes.
- Charter traps: the guard blocks inline Python that names lab files in the same command; card values must not contain ": ".
