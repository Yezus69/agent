# Climb route-marker labels on the agent's own frames (2026-09-28)

Frames: 2,000 in-course frames (the agent's HUD reader `runs/t1/hud/reader.pt`, coin counter shown; no telemetry) from runs/d1/e4/off, runs/s3/dev1..dev4 (decision JPEGs) and runs/b2/p1 (decision JPEGs + every 5th film frame). Pool 88,994 in-course frames, one pick per (episode, tick//50) bucket. Strata by an own-pixel cue (sky-blue fraction >= 0.03): 1,200 "sky" of 2,914 sky buckets, 800 "nosky" of 12,067 (`strata.json`). Frames in `frames/` (original JPEG bytes, 320x240; not committed).
Luna (gpt-6-luna, effort low): one call per frame (`ask.py` ASK/SCHEMA, box per marker in the 640x480 upscale, what it is and is NOT), then every non-null box checked by a second call: clean frame + copy with a thin magenta ring at the box's bottom centre (director.py `ringed`, V1c style wording). 2,549 calls, 0 failures, p50 5.3 s, weekly meter 2% before and after. A 48-frame pilot on the reach-sheet frames (`pilot/`) led to a rewording of the bridge and track descriptions before the main run.

| marker | asked | proposed | verified | eye check, 24 kept (all 19 for iron_ball) | eye check, 24 rejected |
|---|---|---|---|---|---|
| bridge | 2000 | 101 (96 sky, 5 nosky) | 26 (22, 4) | 0 wrong / 24 | rejection wrong on 16, uncertain 1 |
| fenced_track | 2000 | 354 (342, 12) | 88 (86, 2) | 22 wrong, 1 uncertain, 1 plausible | rejection wrong on 0, uncertain 1 |
| iron_ball | 2000 | 94 (68, 26) | 19 (17, 2) | 14 wrong, 3 uncertain, 1 plausible, 1 right | rejection wrong on 0 |

Details per sheet image in `eyecheck.json`; sheets `sheet_<marker>_{kept,rejected}.png` (green box = kept, red = rejected, magenta ring = the checked bottom-centre point) with `sheet_*.json` (Luna's evidence and the checker's reason).

What the labels are:
- bridge: every kept label is the same object, the wooden plank bridge/ramp over the brown pit beside the grey stone block, seen from the start path or the pit. Precision on the sample 24/24. Recall of the check is poor: on 16 of 24 rejected boxes the bridge is real, but the bottom-centre ring falls on the ground at the ramp's near end and the checker answers "the ring is on the ground in front of the bridge". Whether this plank bridge is Luna's marker (1) ("far side of the Chomp's grass, toward the mountain") is not established; it is one consistent landmark next to the pit.
- fenced_track: NOT usable. 22 of 24 kept labels are the cobbled start path across flat grass seen from the spawn (often with the Bob-omb Buddy text box up), which the prompt lists as NOT the track; both calls agree on it, so the second call does not remove this error (correlated, not random). The real mountain track is at most a handful of frames in the agent's play.
- iron_ball: NOT usable. Kept: water bombs (translucent grey spheres), the Chain Chomp's chain links, Bob-ombs in the pit, the elevator wheel; one clear iron ball on the fenced cobbled track. The rejected sample holds no real iron ball.

Conclusion: the two-call check that gave 0.92 precision for the Chomp post does not transfer to these markers. It keeps correlated errors (start path, chain links, water bombs) and throws away most true bridges because the ring sits at the box's bottom centre, off an extended sloped object. The agent's own frames rarely show the track or the balls, which fits the reach sheet: it seldom gets past the pit and the Chomp area.

Files: `labels.jsonl` (one row per asked frame: name, run, src, kind d=decision/f=film, index, tick, sky, stratum; per marker box in 320x240 native pixels or null, `_evidence`, `_checked`, `_verified`, `_why`), `counts.json`, `strata.json`, `asks.jsonl`, `checks.jsonl`, `s2.jsonl`; scripts `pool.py` (HUD filter + cue), `pick.py 2000 0.03 0.6`, `ask.py 2000`, `build.py`.
