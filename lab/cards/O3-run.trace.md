# O3-run trace: one Terra-paid decision walked end to end on the long run's exact code

Source: O2-trace's fourth launch (R356), the long run's command for 20 live minutes (keep-min 10, its own seeds), both arms, with
surgery, on the reviewed code 20ef4011 (deaths reach the death and pay heads; an as-expected decision pushes nothing). Files under
runs/lab/O2-trace/20261102-154437/learn (judge.jsonl, learner_replay.npz, ckpt_u51942.pt = the start = baseline one_o1_s, net.pt =
the end after 5,234 updates). Read with a scratchpad walk script (forward passes only); telemetry not used.

The example is the largest change among the first fresh decision before each of the 199 rows Terra paid - picked to show the path,
not to size an effect. The aggregate is below it.

1. **Observation.** Body 8, replay row 5,907: the frozen DINOv3 tokens of its frame, the pad before it and its sensed scalars, read
   by the network through the 25.6-s memory of the 300 rows before (the same computation as the player's cached step).
2. **Chosen and executed pad.** A search body: 64 candidates from the policy, imagined 3 s ahead. Here the imagined scores spread
   past the planner's floor and the search was sharp: its stored choice distribution gave stick cell 20 weight 0.90, and it played
   stick 20 with C-down, held for 0.3 s.
3. **Outcome.** The life (born at tick 0, ended at tick 8,019) was reviewed, then zoomed (z004_b8, 67 of 67 frames rated); Terra's
   relabel replaced 0.53 units of coarse pay by 0.80 in 7 records above its bar (peak 39.7, bar 35.3), one of them +0.10 at row
   5,910, 3 ticks after the decision. With the life's later records the decision's exact return is G = 0.70.
4. **Stored row.** The relabel wrote the pay into the replay, the returns flowed back to earlier rows, and the life was judged, so
   its rows joined the actor's and critic's training; Terra's ratings were written beside them for the progress sense.
5. **Update.** Drawn in 384-row windows; its advantage came from the value head that never trained on body 8's parity: 0.70 at the
   start (the critic did not expect this pay), so its exp-advantage weight minus one, after the batch's median advantage was
   removed, pushed the executed pad up; the KL to the stored choice distribution pulled the policy toward the search's choice.
6. **Changed choice.** Start to end: log-probability of the executed pad -5.81 -> -1.19, stick 20 0.22 -> 0.73; the advantage fell to
   -0.11 because the critic learned that the state pays.

Aggregate (199 decisions before paid rows, 400 random fresh decisions): the change in log-probability of the executed pad
correlates 0.31 with its advantage at the start; before pay +0.27 nats against +0.02 at random; top fifth of advantages +0.42,
bottom fifth +0.04. Surgery (surgery_learn.json): before pay at 3/10/30 ticks +0.32/+0.32/+0.21 nats against +0.01 at random -
R354 on the old outcome term read -0.17/-0.19/-0.19 against -0.02. The death head now learns: gradient pull 0.0003 real and 0.004
imagined (R354: 0.0 and 0.0), weight change 0.118 (0.057), death AUC 3 s ahead 1.0 on 5 deaths.

Fixed before this trace and verified by it: deaths sensed on dark frames were masked out of every head; the outcome term's zero
point floated with the batch's largest surprises and pushed as-expected decisions down (typical push 0.43-0.52 before, 0.02-0.06
now). Not changed: search's imagined score spread mostly sits under its 0.05 floor (0.002-0.011 per minute), so the search half
mostly follows its own policy.
