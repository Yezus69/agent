# O3-run trace: one Terra-paid decision walked end to end on the long run's exact code

Source: O2-trace's third launch (R354), the long run's command for 20 live minutes (keep-min 10, its own seeds), both arms, with
surgery; files under runs/lab/O2-trace/20261102-144816/learn (judge.jsonl, learner_replay.npz, ckpt_u51942.pt = the start =
baseline one_o1_s, net.pt = the end after 5,230 updates). Read with the scratchpad walk and credit-split scripts (forward passes
only); telemetry not used.

The example is the largest change among the first fresh decision before each of the 345 rows Terra paid - picked to show the path,
not to size an effect. The aggregate is below it.

1. **Observation.** Body 21, replay row 6,591: the frozen DINOv3 tokens of its frame, the pad before it and its sensed scalars,
   read by the network through the 25.6-s memory of the 300 rows before (the same computation as the player's cached step).
2. **Chosen and executed pad.** A search body: 64 candidates from the policy, half with Terra's suggested buttons, imagined 3 s
   ahead; it played stick cell 15 with Z, held for 0.3 s. The stored choice distribution gave stick 15 weight 0.39.
3. **Outcome.** Terra reviewed the life, zoomed in on its best stretch (review z003_b21) and paid a progress record of +0.11 at row
   6,594, 3 ticks after the decision; the life's later records and named events make the decision's exact return G = 1.51.
4. **Stored row.** The relabel wrote the pay into the replay, the returns flowed back to earlier rows, and the life was judged, so
   its rows joined the actor's and critic's training; Terra's 96 frame ratings of the life were written beside them (413 rated
   rows in that body's ring), which train the progress sense.
5. **Update.** Drawn in a 384-row window; its advantage came from the value head that never trained on body 21's parity: 1.51 at
   the start (the critic did not expect this pay), so its centred exp-advantage weight pushed the executed pad up; the KL to the
   stored choice distribution pulled the policy toward the search's choice.
6. **Changed choice.** Start to end: log-probability of the executed pad -5.39 -> -1.92, stick 15 0.27 -> 0.81; the advantage fell
   to 0.14 because the critic learned that the state pays.

Aggregate over 820 sampled decisions (R354): the change in log-probability of the executed pad correlates 0.31 with its advantage
(0.36 search, 0.22 policy); top fifth of advantages +0.46 nats, bottom fifth -0.76. Decisions just before Terra's pay mostly have
advantages near zero (0.003-0.10) because the critic already expects that pay; there the explorative pads were not adopted.

Fixed before this trace and verified by it: Terra's button boost no longer leaks into the policy (A presses 0.12-0.18 vs 0.52
before), the planner follows its own policy when imagined differences are under 0.05 pay units, zoom bounds, the surgery part list.
