# Trace: Q3-terra-history, one real pair end to end (10-30)

Run: runs/lab/Q3-terra-history/trace/ (pair 0 of the scored pairs.json, asked once more in the scored run; same code path).
Command: `scripts/terra_pairs.py ask --runs <capture a,b> --out runs/lab/Q3-terra-history/trace --pairs runs/lab/Q3-terra-history/pairs.json --offsets 30,20,10,2,1,0 --star "BIG BOB-OMB ON THE SUMMIT" --limit 1`.

1. **Moments (evaluation picks them, the judge never sees telemetry).** Pair 0, lobby:
   - low: capture arm b, body 26, tick 32030, castle level 6, position (-1629, 0, -836): the lobby side, x above -2900.
   - high: capture arm b, body 0, tick 22250, castle level 6, x below -3400: the room with the Bob-omb painting.
2. **History.** Each row holds the same body's captured frames at 30, 20, 10, 2, 1 s before the moment and the moment
   (scripts/terra_pairs.py Pool.moment with offsets); a frame from before the moment's life began (game restart every 3600 ticks or
   a death by the evaluator's health rule, scripts/terra_pairs.py cuts) would be black. Neither moment here is within 30 s of a
   life start, so no frame is black.
3. **Sheet** runs/lab/Q3-terra-history/trace/sheets/000_lh.jpg, looked at: row A (lobby) walks a brick corridor with red carpet
   to a wooden door on a checkered floor; row B walks from a grey stone hall through a wooden double door and a sky-mural corridor
   into the room with the Bob-omb painting, Mario on the red carpet below the painting in the framed moment. 2334x590, colours right.
4. **Prompt** runs/lab/Q3-terra-history/trace/prompt.txt: the Step 1 prompt with the history sentence in place of the 2 s sentence.
5. **Answers** (answers.jsonl): order lh "B" - "Mario is in the room with the Bob-omb Battlefield painting, closer to entering the
   course than in A"; order hl "A" - "Mario is beside the Bob-omb Battlefield painting in A, while in B he is still in a castle
   corridor". 4.9 s and 5.4 s per call; the weekly meter read 32 percent before and after.
6. **Score.** Truth is the painting-room moment (B in lh, A in hl): both right, and the two orders agree.
