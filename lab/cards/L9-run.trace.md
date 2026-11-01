# L9-run trace: one frontier payment walked end to end

Source: L8-run (R313), the same code path and flags as L9-run's arm (L9-run resumes L8-run's end state instead of q4_pay_learn, with
--repay 0, --ps-pre 0 and L8-run's rubrics and judged pairs carried over - all standard resume paths); files under
runs/lab/L8-run/20261101-041921/front (trace.json, trace.jpg, pays.jsonl, telem/).

1. **Observation.** Body 21 at tick 10,253 (about 7 live minutes in). Evaluation-only telemetry puts Mario at (1759, 1070, 1682) on the
   Chain Chomp's plateau, 1,518 units from the post.
2. **Executed pads.** The stored pads before the payment are mostly stick directions 22, 23 and 20 (up-right and right at full tilt), with
   C-up pressed on the pad stored with the paid row (4 + C-up), held by the 0.75 hold.
3. **Outcome, sensed by the agent.** The progress sense's 20-s median level reached 2.955 against the bar 2.441 (the 75th percentile of the
   last session peaks, re-read on the current sense): 0.514 above it.
4. **Stored row.** Progress.step wrote +0.5143 to replay row 776,726 (slot 17,351, body 21, not a death); pays.jsonl holds the same row.
5. **Update.** The row's window is replayed uniformly and through --focus-front; self-imitation weighs its fresh presses by
   clip(G - V_slow, 0, 2); replay imitation (0.2) re-fits all fresh decisions to their stored pads on the current world-model state.
6. **Changed choice.** 222 learner updates after the payment (182,684 to 182,906) the actor at the state 1 s before it chose stick 23 and
   20 less (0.237 to 0.219, 0.197 to 0.176) and A more (+0.040), B (+0.021) and C-right (+0.012): total variation 0.075, value +0.007; the
   progress sense there read 3.45 then 3.52.

L8-run's hour around this example: frontier reach per course life 0.13, 0.20, 0.24, 0.28, 0.28, 0.32 by 10-minute window (R313).
