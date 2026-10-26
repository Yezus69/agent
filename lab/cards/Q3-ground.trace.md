# Trace for Q3-ground: one thinker point, from the frame to a changed prediction

Source: Q3-ground-trace at a540469, the exact Q3-ground command with `--trace 1` (fold 0 = held-out body indices 0 and 4, seed 0,
200 updates, no cross-thinker split, no 768-d arm). Log and outputs:
`runs/lab/Q3-ground-trace/20261026-182749/{ground.log,ground_stdout.log,ground.json,sheet.jpg,pairs_sheet.jpg}`. Exit 0.

1. **Data.** 3,448 thinker points with their ask tick inside the store, 0 dropped: Sol 1,254 (C0-a windows a 608, b 646),
   Terra 2,194 (body-trace 136 + 127, body-learn 95 + 80, body-learn2 842 + 914). 2,109 distinct phrases.
2. **The walked point.** Sol, Q3-C0a-base window a, body 2, answer did 14, asked at tick 347: kind point (305, 106) px on the
   320 x 240 frame, target "path toward castle entrance bridge" (canonical form). Body 2 is in fold 0's training set.
3. **Frame.** The ask's NOW frame is the frame at tick 347: the tile Sol's answer left (`two/tiles/14.jpg`, left half = the
   frame sent to Sol, with its red circle masked out) differs from the filmed frame at tick 347 by MSE 37.4 and from ticks
   344-346 and 348-350 by 2,056-3,804. All 12 tiles checked in window a match their own tick (best offset 0 on 12 of 12).
4. **Tokens.** Store row 347 has tick 347 (`tick.bin`), and the head's input row is that store row (sha1 264f200e09d8 for both).
   Re-encoding the filmed frame through DINOv3 ViT-B/16 and the n5 PCA gives tokens 9.47 int8 units (mean absolute difference)
   from store row 347 against 14.49 and 16.40 from rows 348 and 346; the same holds for ticks 346 and 348 (diagonal 9.74, 9.32
   vs 14.96-18.96). The match is not exact (about 4 percent of values equal) because the film is JPEG q80 and the whitened
   PCA amplifies its noise; so the 768-d check compares DINOv3 768-d with PCA-64 re-encoded from the same JPEGs, beside the
   store tokens.
5. **Phrase.** EmbeddingGemma-2 (`couch.agent.words`, same prompt and pooling as the body), 256-d, norm 1.0, first values
   -0.0154, 0.0042, -0.0272, -0.0151.
6. **Head before training.** Uniform over the 300 patches: probability 0.0033 at the labelled cell 139 (row 6, column 19 =
   (305-8)/16 rounded, (106-8)/16 rounded), loss 5.704 (ln 300), argmax cell 123, point (56.2, 104.0), 248.8 px from Sol's.
7. **Update.** The first batch of 64 held this point (centre tick, no jitter) at index 0: batch loss 5.706. After that one
   AdamW step the point's loss went 5.704 -> 5.701 (probability at the labelled cell 0.0033 to four places, argmax unchanged).
8. **Changed prediction.** After 200 updates: loss 4.257, probability at the labelled cell 0.0103, argmax cell 136 (row 6,
   column 16), point (263.1, 103.1), 42.0 px from Sol's (248.8 before): on the same row as the bridge path, 2.6 cells left.
9. **Controls ran on the same fold** (instrument numbers, not a result): held-out hit@10% head 0.589, phrase-shuffled 0.588,
   head with test phrases swapped 0.589, mean heatmap 0.108; at 200 updates the head does not use the phrase. Later frames:
   202 pairs in all (41 exact phrase), 53 in fold 0, none 2-10 s apart (asks are at least 12 s apart; p50 15.7 s); STALE 0.17,
   FLOW 0.02 (Flow's visibility fell below 0.5 on 98 percent of 12-30 s carries). Terra against Sol on the same 48 frames:
   hit@10% 0.646, median 17.5 px.
10. **Sheets.** `sheet.jpg` draws Sol's/Terra's point (red), the head's (cyan) and the shuffled head's (orange) on the exact
    filmed frames; the cyan and orange marks sit on top of each other on nearly every tile, as the numbers say.
    `pairs_sheet.jpg` draws the earlier frame and the later frame with STALE (magenta), FLOW (orange) and the head (cyan).
11. **No telemetry.** The script reads the answers, the store's `tok`, `tick`, `pad` and `flag` columns, the filmed episodes and
    the tiles; never `telem/` or a RAM value.
