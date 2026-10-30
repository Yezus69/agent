# Trace: Q3-terra-review, one whole life end to end (10-30)

Run: runs/lab/Q3-terra-review/dev/trace (dev life 0: capture arm b, body 21, from tick 14400, 360 s; same code path as the test).
Command: `scripts/terra_review.py ask --runs <capture a,b> --out runs/lab/Q3-terra-review/dev/trace --lives runs/lab/Q3-terra-review/dev/lives.json --limit 1 --effort high`.

1. **Frames.** 48 of the life's 360 one-per-second captured frames, evenly spaced in time, on 4 sheets of 4 x 3 tiles at 384 x 288,
   each tile labelled "#n t=Ns" (sheets/000_r1_b21_14400_{0..3}.jpg, looked at: grounds, the bridge, Lakitu's text, the castle door,
   the lobby door, the room with the Bob-omb painting, a sign corridor, the sky-mural staircase - clear and in order).
2. **Prompt.** The brief, the star name, "this life's frames in time order", and for every frame a place in its own words and a
   progress rating 0-100 toward the star, on a scale kept the same across recordings; reviewer base instructions replace the Codex
   coding-agent prompt.
3. **Answer** (answers.jsonl; 12 s, 15,645 input tokens, 946 output, 118 reasoning). Grounds 0-4, castle entrance 5, painting room
   10, back on the lobby stairs 7, painting room 10, on the painting platform 12, star-select screen 15, course 18.
4. **Score against telemetry (evaluation only).** The painting-room frames outrank the lobby frames of the same life, and the walk
   back to the lobby stairs is rated lower than the room on both sides of it.
