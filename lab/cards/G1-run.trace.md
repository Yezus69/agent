# G1-run trace: one thinker-paid choice walked end to end

Source: G0-trace5 (the exact G1-run command at 15 live minutes, both arms; R340), files under runs/lab/G0-trace5/20261102-081355/learn
(judge.jsonl, s2.jsonl, learner_replay.npz, ckpt_u0.pt, resid.pt, surgery_learn.json). Read with the scratchpad walk script (the
same rows_batch as scripts/grow_surgery.py); telemetry not used.

1. **Observation.** Body 23, replay row 8,117: the frozen DINOv3 frames at t, t-1, t-2, t-4 and the last two pads, plus the habit's own
   action scores stored on the row (the habit is L9's 120-minute checkpoint with its scalar senses).
2. **Executed pad.** Stick 15 with no buttons, a fresh decision (not a hold). The habit gave it probability 0.027; the played policy
   (correction still zero then) gave the same: the stored played log-probability -3.676 equals the habit's -3.676.
3. **Outcome, judged by the thinker.** Terra reviewed the life (v003_18_b23) and rated frame 58, tick 8,133, "Grass beside white slope",
   39.0; above its bar (the median of recent life peaks) that is a record, and relabel wrote +0.267 on row 8,133, 16 ticks (1.6 s)
   after the decision. The life was then judged (its pay final), so its rows became trainable.
4. **Stored row.** The exact return at row 8,117 is 1.158 (the record and the life's later records, discounted at 0.997 per tick).
5. **Update.** The learner drew the row among judged fresh rows. Its advantage comes from the value head trained on the other half of
   the bodies (body 23 is odd, so the even head): V -0.003 at the start, advantage 1.161; with the advantage scale floor 0.5 the
   weight is e^2.32 = 10, centred within the batch, against KL 0.5 to the habit.
6. **Changed choice.** After 6,484 updates the correction raised the executed stick at that state from 0.027 to 0.434 (log-probability
   -3.676 to -0.906); the other head now expects 0.770 there (advantage 0.388). This is the largest change among the decisions before
   paid rows; on all 297 paid record rows in the ring the executed pads gained +0.024 nats 3 ticks before, +0.043 at 10 and +0.055 at
   30, against -0.0007 on random rows (KL 0.0018) and -0.0018 in the thinker-off control (KL 0.0009).

What the five traces fixed on the way here (each found by the trace's own control or surgery): sparse random draws (R336), the
correction copying its own drift and a row filter that dropped camera presses (R337), memorizing sampled pads (R338), and a value
head memorizing each row's return so advantages vanished (R339).
