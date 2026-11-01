# Trace for L6-run: one real example end to end (L6-trace, R305)

Source: runs/lab/L6-trace/20261101-000628 (the exact commands of L6-run for 15 live minutes; full arm unless named).

1. **Observation and pads.** Body 28, tick 216: the player's state (h, z) at tick 206 is the "before" state of trace.json; its
   executed pads up to the event end `[13,1,0,...]` twice (stick cell 13 with A), then `[22,0,...]` three times; the prev-action
   field of the stored row is `[22,0,0,0,0,0,0,0]` - the pad the hold gate kept.
2. **Outcome.** The 20-s median of the smoothed progress sense passed the session record: a progress payment of 0.514 written into
   replay row 766,689 (slot 7,314, not a life start). Exact returns of the earlier rows of that life were raised by it.
3. **Stored row, new columns.** Every row of the new play carries the player's memory: 56 percent of the 900,000-row replay after 15
   minutes (the rest are the parent's old rows). Body 21's hit at tick 471 (1 unit, pain.jsonl) sits in row 766,944 with pain column
   -0.125 and a stored state; its scalar senses read health 4/8 two ticks before and 3/8 five ticks after, lives 4. Body 14's death
   (fade ticks 1,043-1,049) is booked with -1.0 at the fade's first dark frame and not at its end.
4. **Sampled target.** Training windows are 80 rows: 16 of burn-in from the stored state without gradient, 64 trained. In minutes
   10-14, 22-47 percent of a batch's windows started from a stored state (rising with replay turnover; 66 percent in the end
   surgery's batch). From those rows the world model is asked to rebuild the scalars, predict the pain column, the death flag and
   the discounted pain-plus-death over the next 3 s, and - every 4th update - to order Terra's same-life pairs through the progress
   sense with gradient into the state.
5. **Update.** End surgery (mirror cos 0.99986 world model, 0.999997 actor, 0.999995 critic): the progress sense's term is 19 percent
   of the world model's step; the actor's step is self-imitation 66, 3-s credit 28, imagination 5.5 percent.
6. **Changed choice.** 271 updates after the payment, the actor's stick distribution at body 28's tick-206 state moved by total
   variation 0.110; its buttons by -0.015 (A), -0.009 (B), +0.018 (Z), +0.010 (C left); the critic's value of that state 1.916 ->
   1.877.

What the senses read on held-out rows (AUC of calm rows over rows 0.5-2.5 s before the event; 0.5 = blind): before a hit, pain head
0.84 (plain arm untrained 0.52), danger 0.86; before a death, danger 0.997 and the death head 0.86. Imagination from the top tenth of
progress states: path change +0.02 sense units in 15 steps (plain -2.12, R248 -1.99).
