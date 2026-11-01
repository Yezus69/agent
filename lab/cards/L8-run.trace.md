# L8-run trace: one frontier payment walked end to end

Source: L7-trace2, the same code path as L8-run's arm at 15 minutes (L8-run sets both bars' percentiles to 50 where L7-trace2 had 75 for the progress bar and 90 for Terra's; constants, not code) (runs/lab/L7-trace2/20261101-014132/front: trace.json,
trace.jpg, pays.jsonl, telem/).

1. **Observation.** Body 0, ticks 16,500-16,666 (about 10.7 live minutes in). The frames (trace.jpg, looked at) show Mario on the grass
   right in front of the barred gate - the white bars of the Chain Chomp's enclosure, behind which Terra's notebook puts the star;
   evaluation-only telemetry puts him at (1835, 768, 762), on the Chomp's plateau, 1,954 units from the post.
2. **Executed pads.** The 200 stored pads before the payment are stick directions 22, 23, 17, 15, 20, 24 (the up-right and right
   fan at half and full tilt) with A pressed for a few ticks (4+A, 20+A); camera buttons never. The 0.75 hold repeats each choice for
   several ticks.
3. **Outcome, sensed by the agent.** The progress sense's 20-s median level rose to 3.075. The bar - the 75th percentile of the last
   session peaks of all 32 bodies, re-read on the current sense from their stored states - stood at 2.575, so the level beat what the
   agent's sessions usually reach by 0.500 >= theta 0.5.
4. **Stored row.** Progress.step wrote +0.5003 to replay row 783,139 (slot 23,764, body 0), not a death, first flag false; pays.jsonl
   holds the same tick, body, row, level and bar. Exact returns of the earlier rows of that life were raised by 0.5003 x 0.997^k.
5. **Update.** Batches sampled this row both uniformly and through --focus-front (windows centred on positive progress payments, up to
   60 s back). Self-imitation weighs each fresh press of those windows by clip(G - V_slow, 0, 2); the trust region (KL of weight 1.0 to
   the slow actor, rate 0.9999) holds the common behaviour.
6. **Changed choice.** 220 learner updates after the payment (183,856 to 184,076) the actor at the state 1 s before it (tick 16,656)
   chose stick 23 with 0.413 instead of 0.428 and stick 22, 24 and the outer fan slightly more (total variation 0.016), A at 0.097
   instead of 0.103; its value rose 0.002 and the progress sense there read 3.02 (it was 3.44 under the older weights).

What this shows and does not: the path from a frontier payment to a change of the actor at that state is live and small. The change is
smaller than R261's 0.17 because the trust region holds the actor (L7-trace without it drifted within minutes, R309). Whether such
changes add up to more lives reaching the frontier is L8-run's question.
