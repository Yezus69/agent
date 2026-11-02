# G2-run trace: one frontier-paid choice walked end to end on the long run's command

Source: G0-trace7 (R343), the long run's exact command at 12 live minutes - both arms continued from G0-trace6's own corrections, the
learn arm from its saved reserve, thinker notebook and saves, death cost 0.1. Files under runs/lab/G0-trace7/20261102-100056/learn
(judge.jsonl, s2.jsonl, learner_replay.npz, ckpt_u9936.pt = the correction it started from, resid.pt = its end). Read with the
scratchpad walk script (grow_surgery's rows_batch); telemetry not used.

1. **Observation.** Body 7, replay row 12,875: frozen DINOv3 frames at t, t-1, t-2, t-4, the last two pads, and the habit's own action
   scores stored on the row (L9's 120-minute checkpoint, now with its progress inputs from its own sense).
2. **Executed pad.** Stick 20 with A, B and C-up, a fresh decision. The habit gave this pad log-probability -6.75; the played policy
   (correction plus the training-only exploration boost on A and Z, the thinker's named buttons) -5.73, stored on the row.
3. **Outcome, judged by the thinker.** Terra's review v004_00_b7 rated frame 42, tick 12,879, "Grassy field below Chain Chomp", 37.0,
   above its bar (the median of recent reviewed lives' peaks, 34-37 in this run); relabel wrote +0.40 on row 12,879, 4 ticks after the
   decision, and the life was then judged.
4. **Stored row.** The exact return at row 12,875 is 1.82 (this record and the life's later ones, discounted 0.997 per tick).
5. **Update.** Drawn among judged fresh rows; its advantage comes from the value head trained on the other half of the bodies: 0.20 at
   the start, advantage 1.62, weight e^(1.62/0.5) capped at 20, centred on the ordinary rows of its batch, KL 0.5 to the habit.
6. **Changed choice.** From ckpt_u9936 to the end (15,390 updates) the executed stick there went 0.18 -> 0.92 and A 0.03 -> 0.90 - the
   largest change among decisions before paid rows; over the 338 paid record rows the executed pads gained +0.17/+0.26/+0.04 nats at
   3/10/30 ticks, against +0.005 on random rows and +0.0008 in the thinker-off control (R343).

Found while walking this example and fixed before the long run: in a run's first reviews the thinker's bar (the median of reviewed
lives' peaks) is set by the short lives that end first, so it fell to 6.33 and one review (v002_01_b1) paid 5.87 for the walk from the
course start (ratings 15 to 36). The bar now starts from the previous run's last 64 reviewed lives (--bar-from) and pays nothing
before 24 reviewed lives in a fresh run (--bar-need), with a test.
