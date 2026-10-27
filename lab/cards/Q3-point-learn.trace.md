# Trace for Q3-point-learn: one Terra answer walked end to end (D026)

PENDING. Written from the Q3-point-trace instrument run after looking at its data, not before. Until then this file cites no run
log, so `scripts/lab.py launch Q3-point-learn` refuses it (protocol 3).

To fill from that run's `trace.json` (scripts/pointtrace.py), `bench.json` (scripts/steerbench.py), `window_learn.json` and
`window_twin.json` (scripts/bodywindow.py), `curves.json` (scripts/bodyread.py) and `sheets_learn/` (scripts/pointsheet.py):

1. **Answer.** The ask tick, Terra's 2-3 things ({name, x, y} in NOW-frame pixels) and the step targets; the share of answers
   naming 2-3 things and of steps with a target, per arm.
2. **Stored labels.** One per thing on the ask tick's tokens; the stored frame's sha1 against the store's tok.bin row at that tick.
3. **Update.** Pointer steps and losses; the arm head's estimate for the walked thing on its ask frame before training and at stop.
4. **Later frames.** The estimate and confidence on the step's later ticks (steer.jsonl).
5. **Steer target.** The smoothed target in the same rows; jumps held and taken.
6. **Planner goal.** The steered decision's goal and its re-plans 3, 6 and 9 ticks later (steered.jsonl).
7. **Sent pads.** trace.bin against the decision's and each re-plan's logged pads; bodywindow's link for open-loop and
   closed-loop decisions in both arms.
8. **Grade.** The step's grade on the next ask.
9. **H5.** observe+act p50/p99 per re-plan period with 8 bodies all steering; the period the learning card uses (3 unless its
   p99 plus learn4's 22 ms frame-to-pad p99 reaches 50 ms) and both arms' frame-to-pad p99.
10. **Price.** The meter rise over the run, projected to the learning card's 150 minutes and 16 bodies.
