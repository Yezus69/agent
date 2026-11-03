# O7-learn trace: one practice try paid by the agent's own progress sense, walked end to end on v6

Source: O7-trace (R370), the learning card's command for 20 live minutes on the v6 code (c8d736e9; the event sense's weight was
cut from 0.5 to 0.1 after it, from R370's surgery), files under runs/lab/O7-trace/20261103-071659/learn: learner_replay.npz (each
row stores how its pad was chosen: mode 3 = a practice try), ckpt_u54779.pt = the start (O6-trace2's end), net.pt = the end after
6,769 updates, telem (evaluation only, used here only to say where the example happened). Read with a scratchpad walk script
(forward passes only).

1. **Observation.** Body 12, replay row 11,973: the frozen DINOv3 tokens of its frame, the pad before and its sensed scalars, read
   through the 25.6-s memory of the 300 rows before. The body was practising at a frontier spot 1,953 u from the Chain Chomp's post.
2. **Chosen and executed pad.** A practice try (the row's mode is 3): the move chosen at the spot by PUCT, its presses fixed and its
   stick re-planned by the search: stick forward (cell 22), A held (a jump), camera buttons; the search's stored choice put 0.83 on
   its top stick cell, and the stored lesson presses the practised buttons.
3. **Outcome.** 1.5 s later (row 11,988) the median of the body's own smoothed progress sense rose by a step: the agent paid itself
   +0.5 there (Terra rated a nearby frame of that life 39.5 of 100; Terra paid nothing).
4. **Stored row.** The pay was written to the row it happened at and the exact return flowed back to the earlier rows of the life
   (the decision's G = 0.48); the life was judged when it ended, so its rows trained the value and the policy at once.
5. **Update.** Drawn in 384-row windows; the cross-fitted advantage of the executed pad was positive, so the outcome term pushed it
   up, and the practice lesson pushed the practised presses.
6. **Changed choice.** Start to end: log-probability of the executed pad -7.91 -> -4.54.

Aggregate (start vs end, the same forward passes, 600 decisions per group): practice tries made within 3 s before own pay (101 of
them within 1,000 u of the post) +0.217 nats; practice tries not before pay +0.077; returns before pay +0.042; random decisions
+0.085. Surgery (R370): credit before own pay +0.140 nats at 3 ticks against +0.029 at random; value correlation 0.35 -> 0.96;
progress sense rank within lives 0.29 -> 0.60.

Not yet traced: the event sense at weight 0.1 (R370 found it pulling the shared trunk 2-4x harder than any other loss at 0.5) -
the learning run's first window reads its pull.
