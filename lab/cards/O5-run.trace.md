# O5-run trace: one Terra-pressed move at the frontier walked end to end on the complete system (v4)

Source: O5-trace3 (R366), the long run's command for 20 live minutes on the v4 code (e0783578; dc12eeb3 adds only the wider
practice region), files under runs/lab/O5-trace3/20261103-003945/learn: learner_replay.npz (each row records how its pad was chosen),
ckpt_u33595.pt = the start (O5-trace2's end), net.pt = the end after 7,319 updates, judge.jsonl, telem (evaluation only, used here
only to say where the example happened). Read with a scratchpad walk script (forward passes only).

1. **Observation.** Body 4, replay row 5,595: the frozen DINOv3 tokens of its frame, the pad before and its sensed scalars, read
   through the 25.6-s memory of the 300 rows before. The body was holding a frontier spot (its progress sense had reached the
   level of the memory moment it was sent to), 945 u from the Chain Chomp's post.
2. **Chosen and executed pad.** A practice decision on which Terra's hands fired (the row's mode is 3): Terra's latest reviews
   named A, so the pad pressed A with the search's stick (cell 22), held 0.3 s. The search's own stored choice for this state put
   0.94 on its top stick cell; the stored lesson stays the search's, so Terra's press reaches the policy only through its outcome.
3. **Outcome.** 2.7 s later (row 5,622) Terra's review of the life paid a progress record of 0.13 above its bar; Terra rated the
   frames around it 41.5 then 42.5. The life was judged, so its rows trained the actor and critic; the decision's exact return
   G = 0.48.
4. **Stored row.** The relabel wrote the pay, returns flowed back to earlier rows, Terra's ratings were written beside the rows for
   the progress sense, and the rated frames entered the frontier memory with Terra's own scale.
5. **Update.** Drawn in 384-row windows; the cross-fitted advantage of the executed pad was positive, so the outcome term pushed it
   up; the goal heads trained on the same window by hindsight (frames reached later in the life as goals).
6. **Changed choice.** Start to end: log-probability of the executed pad -3.14 -> -2.62.

Aggregate (start vs end, the same forward passes): Terra-pressed decisions before Terra's pay (within 3 s, n 63, 18 of them within
1,000 u of the post) +0.098 nats; Terra-pressed decisions not before pay (n 600) -0.006; search decisions before pay (n 299) +0.225;
random fresh decisions (n 202) +0.025. Surgery (R366): credit before Terra's pay +0.19 nats at 3 and 30 ticks against +0.01 at
random; value correlation 0.14 -> 0.96; progress sense rank within lives 0.30 -> 0.53; 5.1-s executed-vs-shuffled AUC 0.80 -> 0.86.

Fixed before this trace and verified by the traces: the frontier memory's refresh read slots it did not hold (R362); the memory was
ranked by an unanchored progress sense and practice waited for an exact view (R364, R365); a shadowed name crashed the log (R366's
first launch). Not yet traced: dc12eeb3 (a held spot counts while progress stays at the frontier level) - the long run's first
window checks it (time within 300 u of the post at or above O5-trace3's 0.365%).
