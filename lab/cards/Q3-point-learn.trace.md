# Trace for Q3-point-learn: one Terra answer walked end to end (D026)

Instrument run: `runs/lab/Q3-point-trace/20261026-211826/` (card Q3-point-trace at e81a006: the exact command, 2 bodies per arm,
10 minutes, at most 2 Terra calls in flight, `--steer-force 1`). Files: `learn/body/{answers,things,steer,steered,steps,learn}.jsonl`,
`learn/trace.bin`, `learn/store/`, `learn/body/final.pt`, `trace.json` (scripts/pointtrace.py), `bench.json` (scripts/steerbench.py),
`window_learn.json` and `window_twin.json` (scripts/bodywindow.py), `curves.json` (scripts/bodyread.py) and
`sheets_learn/{steer,things}_sheet.jpg` (scripts/pointsheet.py). No traceback in any log; 0 failed Terra calls, no 429.

## The walked answer (learn arm, body 0, answer 1)

1. **Answer.** Asked at tick 150, landed at tick 187 (3.69 s). Terra named 2 things on the NOW frame: "sandy path" (260, 70) and
   "green slope" (64, 120), in pixels of the 320x240 frame. Step 1 was "Follow the sandy path away from the green wall toward the
   open grounds", 15 s, target "sandy path".
2. **Stored labels.** Two rows on frame 0 at tick 150, with x and y as Terra wrote them, body 0, not held out. The stored
   frame's sha1 `a1171bed61e7` equals the store's `tok.bin` row at tick 150. All 87 of learn's and 84 of the twin's stored
   answers match their ask tick's store row.
3. **Update.** The first pointer update came after 16 training labels; by stop there were 51 updates on 207 labels (the replay
   ratio's limit). This walked step ran before the first update. On its ask frame, the initial head put "sandy path" at
   (168, 120), 105 px off, with confidence 0.03. The final head put it at (67, 135), 203 px off, with confidence 0.32: it moved
   to another named thing (the "green slope" side), not to the path.
4. **Later frames.** `steer.jsonl` rows at ticks 190-245 (4.0-9.5 s after the ask): estimates jump around the screen (for
   example (24, 104), then (40, 88), then (120, 56)) with confidence 0.02-0.03. That is an untrained head, forced to steer.
5. **Steer target.** Same rows. A jump above 48 px is held one tick: at tick 190 the target stays at (88, 16) while the estimate
   is (24, 104). At tick 200 a repeated estimate is taken, so the target becomes (120, 56). Across the arm, 1,109 jumps were held
   and 530 taken, on 5,678 target ticks.
6. **Planner goal.** The greedy decision at tick 190 (no experiment, pick 0, closed loop) planned to the goal (88.0, 15.8), the
   smoothed target at that tick. It re-planned at ticks 193, 196 and 199 to the then-current targets (24, 104), (38, 72) and
   (39, 72). Across both arms, every steered decision's goal equals the steer row's target at its tick (631 of 631 in learn, 517
   of 517 in the twin).
7. **Sent pads.** `trace.bin` at ticks 191-193 equals the decision's first 3 logged pads, and each re-plan's sent pads equal its
   planned pads. bodywindow agrees: learn 486 of 486 open-loop decisions sent the candidate's first 10 pads and 468 of 468
   closed-loop decisions their first 3; the twin 564 of 564 and 395 of 395; the stored executed pads equal the sent ones in all
   954 and 959 decisions.
8. **Grade.** The step ran ticks 187-337 and ended by time. Terra graded it on the ask at tick 390: "yes", at_s 15, did "Moved
   across the sandy grounds, bringing the castle into view". The label is y 1.0 at tick 240.

## What the 10 minutes measured (4 bodies, 0.67 body-hours)

- **Things.** All answers named 2 or 3 things: learn 54 and 33, twin 51 and 33. 64% of learn's planned steps had a target (116 of
  181), and 45% of the twin's (89 of 198).
- **Sheets.** `things_sheet.jpg` was looked at: Terra's circles sit on the named objects (the castle front door, red carpet, star
  door, sandy shore, Lakitu, the red staircase), so the coordinates are pixels, not 0-1000, and not swapped. `steer_sheet.jpg`
  (learn's filmed bodies, 10-26 s after the ask) shows the pointer finding salient named things without reading the words. "star-
  marked door" and "sandy bank" land on the door and the sand; "checkered floor" (three times) and "wooden door" land on the red
  staircase, and "open water" lands on the HUD. Many later frames no longer show the target: "moat opening" and "grassy slope"
  at 21-26 s are under water.
- **Pointer learns where, not yet what.** At stop learn's live loss is 5.13, against 5.58 for its label-shuffled copy and 5.14
  for its phrase-shuffled copy. The twin's three heads sit at 5.61-5.62 (no learning on shuffled points, as designed).
  - Scored offline on the twin's 201 Terra things (other bodies' frames, true points, never trained on), learn's final heads hit
    within 32 px:
    - live 0.204;
    - label-shuffled 0.104;
    - phrase-shuffled 0.229;
    - initial 0.055;
    - the any-other-point prior 0.062.
  - Permuting the phrases leaves live at 0.209. So at 207 labels the gain over the label-shuffled copy is 0.10, below the gate's
    0.15, and the words are not read. R072 reached 0.42 at 258 labels trained to convergence and 0.62 at 2,586. The learning
    card gets about 60 training labels a minute, which is R072's count by about minute 45.
- **Steering (forced).** It steered on 53% of learn's ticks and 42% of the twin's, every target tick. 94% of steered ticks sent a
  pad from a plan at most 2 ticks old (`steer_exec`). learn made 1,594 re-plans in the minute rows (1,780 logged). Experiments ran
  at 4.5% of decisions (`--xp 0.05`). Done share on graded steps with a target was 0.113 in learn (53 steps) and 0.171 in the twin
  (35). With an untrained pointer forced on, these numbers are not evidence about steering.
- **H5.** `bench.json` times observe+act with 8 bodies all steering, no experiments (every decision closed loop), and the pointer
  training beside it on the same GPU (750 updates during the bench). By re-plan period:

  | Period | p50 (ms) | p99 (ms) | max (ms) |
  |---|---|---|---|
  | 1 | 21.8 | 25.1 | 27.1 |
  | 2 | 21.5 | 24.8 | 26.0 |
  | 3 | 21.3 | 24.4 | 25.7 |
  | 5 | 18.7 | 24.8 | 25.2 |

  - Period 3's p99 is under the card's 28 ms bar, so the learning card keeps `--replan 3` (the default).
  - Live, with 2 bodies per process, frame-to-pad p50 was 10.5-12.3 ms and the per-minute p99 at most 16.9 ms. The single worst
    ticks were 169.8 ms (learn) and 168.4 ms (twin), both in minute 1 at start-up (one miss each); the twin also hit 82 ms in
    minute 2.
  - The learning card's first window at 8 bodies is the real H5 check. Learn4 itself logged a per-minute p99 above 50 ms in 11
    minutes (minutes 64-89, max 72.5 ms, `runs/lab/Q3-body-learn4/20261026-181654/learn.log`), so nothing CPU-heavy should run
    beside it.
- **Terra.** 173 calls in 10 minutes, latency p50 4.4 s and p90 5.6-5.7 s, answer age at the body p50 4.4 s. Tokens per call
  were 12.1k (output 208), against learn4's 12.4k (output 176).
- **Price.** The meter read 22 at launch and 22 at the last read (21:28, 1-point resolution), so under one point for 4 bodies in
  10 minutes, inside the card's 3. Per call the price matches learn4, which used about 4.6 points an hour for 16 bodies. The
  learning card's 150 minutes is therefore about 12 points, under its cap of the meter + 20.
- **No telemetry in the agent.** couch/agent/body.py and point.py read frames, store tokens, the screen HUD reader and Terra only.
  The moat and room numbers in `curves.json` are the evaluator's.

## Open for the learning card's first window

- Will the pointer read the words? The phrase-shuffled diagnostic at the 5-minute checks answers this. Terra sometimes names
  regions ("checkered floor", "open water") as targets, and a region's centre is a weak goal.
- What happens when the target has left the screen? Learn's threshold is calibrated on ask frames, where the thing is visible.
  On later frames only the confidence guards against steering to an absent target. Read `steer_exec_share` beside the done share
  on target steps, and look at a pointsheet.
