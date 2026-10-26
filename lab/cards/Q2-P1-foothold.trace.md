# Trace for Q2-P1-foothold: one forced chunk, from the store to a changed ranking

Source: Q2-P1-foothold-trace (R051 at b742604, after the review's fixes; R050 at 8cee7ee walked the same chunk with identical numbers),
the exact command on `Q2-C1-trace/20261026-012759/learn`, bodies 0-7, 300 updates per arm.
Log and outputs: `runs/lab/Q2-P1-foothold-trace/20261026-053857/{stdout.log,foothold.json,foothold.md,sheet.jpg}`. Models from
`runs/lab/Q2-C0f-trace/20261025-232251/parent.pt` (baseline `q2_parent_sol`, sha256 e07d5249...).

1. **Observation.** Body 0, tick 2014 of the store. Dyn's state h0 is computed from the store's token rows 2012-2014, the foot
   column at those ticks and the executed pads of ticks 2012-2013 (`Dyn.init`, as `motor.Study` does). The foot head reads the foot at
   (208.0, 159.3) px, visible, P(standing) 0.997.
2. **Executed pads.** The store's `pad` column, ticks 2014-2033: stick cell 5 for the first five ticks, A pressed on 4 ticks. They
   are a whole random idle chunk: trace.bin `src` is 3 on ticks 2013-2032 (it describes the pad sent one tick later), and the pads
   equal the reproduced `Chunks` stream (seed 35001) at positions 2013-2032, block offset 13. No dark tick or flag in the chunk.
3. **Draws at the same state.** A new generator segment starts at the chunk's first tick, so the 63 draws are fresh segments from a
   segment start, truncated at the same 400-tick block end (`draws`, pre 0). Rows inside a segment share the segment's remaining
   ticks with all 63 draws; rows with no random pad in the 26 ticks before draw at the same block offset.
4. **Outcome (own senses).** `motor.Labels` with k = 40 carries a 300-point grid from frame 2014 with Flow; at k = 10 the foot head
   says the foot stands (P 0.993) at (221.3, 158.3) px in frame 2024. Carried back, that foothold is (118.3, 168.5) px in frame
   2014, displacement (-89.7, 9.3) px from the starting foot. This window has positives at k 10-16 and 24-29; no fade or death cut it.
5. **Stored row.** Pair 0, window 0: the stored chunk equals the store's pads 2014-2033, the 3x3 goal patch equals the store's
   tokens of tick 2014 at the goal cell (sha1 204ec1bdc43e), h0 sha1 82046319bba5. Frozen Dyn's planner cost (`Planner.dist`) ranks
   the executed chunk 3rd of 64 for this goal.
6. **Update.** The first InfoNCE batch (256 pairs, executed chunk at index 0 against 63 fresh draws each) contained this pair: its
   cross-entropy 4.098 in the batch, batch loss 4.158.
7. **Changed ranking.** Before training the critic ranked the executed chunk 6th of 64 (AUC 0.921); after the one update 2nd (AUC
   0.984, CE 4.139 -> 4.099); after 300 updates 1st (CE 0.0).
8. **Controls on the same rows.** The twin trains on a fixed matched draw in place of each executed chunk; the shift arm on the
   same body's next non-overlapping executed chunk with that chunk's own draws. Both share the extraction, the split and the
   evaluation candidates with the critic.
9. **No telemetry.** The script reads the store's tok, foot, pad, meter (fades), flag (resets, cuts, own-sensed deaths) and thumb
   columns and trace.bin's src; never `telem/` or any RAM value.
10. **What the trace also showed.** The training loss fell to 0.07 within 100 updates on 100 training rows (memorisation), so the
    card validates every 50 updates and keeps the best validation state. R051's sheet, one row per chunk cluster, reads true on 7
    of 10 rows; 3 cannot be judged from the thumbnails after large camera changes, and none is clearly wrong.
