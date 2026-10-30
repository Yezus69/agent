# Trace: Q3-terra-judge, one real pair end to end (10-29 21:40)

Run: runs/lab/Q3-terra-judge/trace/ (pairs built with seed 7 from the frames Q3-capture had written by 21:39, so this pair is not
in the scored set; same code path as the scored run). Command:
`scripts/terra_pairs.py ask --runs <capture a,b> --out runs/lab/Q3-terra-judge/trace --star "BIG BOB-OMB ON THE SUMMIT" --limit 1`.

1. **Frames (evaluation picks them, the judge never sees telemetry).** Pair 0, hub, grounds < castle:
   - low: capture arm a, body 24, tick 1560, castle grounds (level 16), position (4423, -1005, 1818): underwater in the moat.
   - high: capture arm b, body 16, tick 860, castle (level 6), x -882: inside the castle at a wooden double door on red carpet.
2. **Sheet.** runs/lab/Q3-terra-judge/trace/sheets/000_lh.jpg (looked at): A left = the moat frame (Mario swimming, air meter
   showing, fish), B right = the castle frame; 000_hl.jpg has them swapped. Colours right (red cap, blue overalls).
3. **Prompt.** runs/lab/Q3-terra-judge/trace/prompt.txt: the 1,615-word brief, the star name as the agent's own select-screen
   frame shows it (capture arm b, body 10, tick 6690: "BIG BOB-OMB ON THE SUMMIT" under "COURSE 1 BOB-OMB BATTLEFIELD"), the
   question, the JSON answer form.
4. **Answers** (s2.jsonl, answers.jsonl): order lh "B" - "Both moments show zero stars, but Mario is inside the castle in B,
   closer to entering the course for Big Bob-omb's star."; order hl "A" - the same reason for A. 5.1 s each, about 12.8k input
   tokens and 150-180 output tokens per call; the weekly meter read 29 percent before and after.
5. **Score.** Truth is the castle frame (B in lh, A in hl): both answers right, and the two orders agree (B in lh is A in hl).
