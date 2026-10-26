# Trace for Q2-C1-learn: one goal decision of couch.agent.climb, end to end

Source: Q2-C0f-trace (R046), the exact learner and parent C1 trains, in lock-step with restarts every 30 game-minutes and the
fresh lives head live. Files: `runs/lab/Q2-C0f-trace/20261025-232251/{trace.json,equiv.json,learn/plans.jsonl,learn/climb/replay.npz,learn/climb/tokens.bin,learn/store}`,
parent `runs/lab/Q2-C0f-trace/20261025-232251/parent.pt` (baseline `q2_parent_sol`). Code since then: 12bc74a moved disk writes
off the loop and lets the chunk head reuse the planner's GRU states (same values, tested); the learner stops its run once its
last checkpoint is saved.

1. **Observation.** Body 0, tick 383. The decision's three token frames (replay record 106 in `climb/tokens.bin`) are byte for
   byte the store's rows 381-383 (sha1 aac4422f..., 52480c60..., 65455071...).
2. **Goal.** The goal head scores the parent's log-probabilities plus beta (1.934) times Q, through the parent's group rule. Q was
   still near zero, so it chose goal 87 (row 4, column 7), the parent's own choice, greedy (propensity 0.906 = 0.9 + 0.1/16 with
   87 in the parent's top 16).
3. **Chunk and pads.** The planner steers to the goal with Dyn's imagined chunks, the chunk head's bonus inside its cost; the
   executed pads are the store's `pad` column, rows 383-479.
4. **Fade.** Rows 479-485 are luminance-dark (the store's meter = 255); light returns at 485.
5. **Lives window.** The reference is the mode of the last 10 valid lives readings before 479 (all 4); the window 485-545 reads
   4 throughout (fresh lives head): not a death. Not unread.
6. **Pay.** The arrival scene (mean tokens, rows 490-510) lies 0.244 from every scene visited this life, above c = 0.1252, so
   the arrival is paid. Chunks at ticks 457, 458 and 459 (their 2-s horizons cover 479) become chunk-head positives.
7. **Stored row.** `climb/replay.npz` row 106: g 87, A 1.0, died false, next 142 (tick 503), trunc false, settled true. These
   seven columns and the two token records are all the Q update reads (`scripts/trace_climb.py`, `update_reads`).
8. **Target.** A + exp(-dt / 64.4 s) Q_target(s_142, g_142), dt = 12.0 s: 1.0 while the target net was zero, 1.008-1.024 later.
9. **Update.** Q(s_106, 87) rose 0.04 -> 0.25 -> 0.98 by 100 steps (logged probe rows in `learn/plans.jsonl`), argmax 87.
10. **Changed choice.** Here the update reinforced the parent's choice (rank 0, unchanged). Across that run, greedy decisions
    differing from the parent's goal were 0.6-1.2 percent by quarter (R046), and every exploration draw differs by design.
11. **No telemetry in the loop.** The command passes no `--oracle`, so `Route.oracle` stays None; the learner's inputs are the
    token frames, the HUD's luminance flag and lives column, and its own replay. Online fades equal `scripts/senses.py own()` on
    the same store for 16 of 16 bodies (151 fades, `equiv.json`).
