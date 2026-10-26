# Trace for Q2-C1-learn: one goal decision of couch.agent.climb, end to end, on the exact command

Source: Q2-C1-trace (R048), Q2-C1-learn's training command run for 20 wall-minutes (`--minutes 20` is the only difference),
both arms side by side, after the latency fix (12bc74a) and the own-sense game-over restart (7563bfb). Files:
`runs/lab/Q2-C1-trace/20261026-012759/{trace.json,equiv_learn.json,equiv_control.json,learn/plans.jsonl,learn/climb/replay.npz,learn/climb/tokens.bin,learn/store,learn.log,control.log}`.
Parent `runs/lab/Q2-C0f-trace/20261025-232251/parent.pt` (baseline `q2_parent_sol`).

1. **Observation.** Learn arm, body 8 (trained, not held out), tick 478. The decision's three token frames (replay record 146 in
   `climb/tokens.bin`) are byte for byte the store's rows 476-478 (sha1 30f02c4c..., 69c7a5bb..., 18d47c16...).
2. **Goal.** The goal head scores the parent's log-probabilities plus beta (1.934) times Q through the parent's group rule. Q was
   zero, so it chose goal 300 (the left screen edge), the parent's own choice, greedy (propensity 0.906 = 0.9 + 0.1/16).
3. **Chunk and pads.** The planner steers toward the edge over Dyn's imagined chunks with the chunk head's bonus in its cost; the
   executed pads are the store's `pad` column, rows 478-488.
4. **Fade.** Rows 488-494 are luminance-dark (store meter = 255); light returns at 494.
5. **Lives window.** Reference = the mode of the last 10 valid lives readings before 488 (all 4, fresh lives head); the window
   494-554 reads 4 throughout: not a death, not a game over (`gameover` false), not unread.
6. **Pay.** The arrival scene (mean tokens, rows 499-519) lies 0.319 from every scene visited this life, above c = 0.1252: a paid
   arrival. Chunks at ticks 466, 467 and 468 (their 2-s horizons cover 488) become chunk-head positives.
7. **Stored row.** `climb/replay.npz` row 146: g 300, A 1.0, died false, next 153 (tick 508), trunc false, settled true (A0 1.0,
   died0 false, the own outcome kept beside any borrowed one). These columns and token records 146 and 153 are all the Q update
   reads.
8. **Target.** A + exp(-dt / 64.4 s) Q_target(s_153, g_153), dt = 3.0 s: 1.0 while the target net was zero, 1.012 at 1,000 steps.
9. **Update.** Q(s_146, 300) went 0.0 -> 0.06 (10 steps) -> 0.99 (100 steps) in `learn/plans.jsonl` probe rows; argmax 300.
10. **Changed choice.** The update reinforced the parent's choice here; across the run, 8-13 percent of decisions differed from
    the parent's goal, exploration included.
11. **Restarts and START.** Scheduled restarts every 30 game-minutes (3 per shard), truncating the decision in flight; no game
    over occurred in 15 body-h per arm, so the game-over restart ran only in unit tests (`couch/tests/test_adapter_sm64.py`,
    `couch/tests/test_climb.py`); the chunks pressed START 0 times.
12. **No telemetry in the loop.** No `--oracle`, so `Route.oracle` stays None. Online fades equal `scripts/senses.py own()` on the
    same store for 16/16 bodies in each arm (182 and 206 fades).
