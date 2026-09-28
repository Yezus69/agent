# Mountain Sight head on the agent's own frames (2026-09-28)

Bottom line: FAILED. Do not use `sight_explore.json` as a north-explore goal. The big mountain is basically absent from the agent's 2,000 own in-course frames. Its summit projects inside the frame in 15 of 1,938 BoB frames, and there it sits behind the pit walls or the fence. Wherever the summit's azimuth falls inside the frame, the summit is above the top edge (projected v -60/-36/-8 px at the 10/50/90th percentiles; the camera looks down). So Luna's "big central mountain" boxes are other objects: distant pale-green hills on the horizon above the far walls and the bridge, plus the small dark-green cone in the east of the level. They point 40-85 degrees away from the summit. The head learned exactly that: a "distant hill above the far wall" detector whose fires point further from the mountain than the camera heading alone. The strict FOOT head could not be trained: 3 verified feet, and all 3 are wrong (2 on the small cone, 1 off BoB).

## Labels (Luna gpt-6-luna, effort low; `ask.py`)
- Frames: the 2,000 frames in `runs/s3/climb/frames` (list in `runs/s3/climb/labels.jsonl`).
- Ask: one call per frame. It returns a mountain box and a foot box (either may be null) plus evidence. NOT list: nearby ledge, pit walls, the level's edge hills, castle hills, tree, stone block, the white walls and gate of the Chomp's area, floating island, sky.
- Check: one independent call per non-null mountain box. It sees the clean 640x480 frame plus a copy with the FULL mountain box drawn in magenta and the foot box in yellow. It answers mountain yes/no and foot yes/no. A 30-frame pilot (`pilot/`) and a look at the first 24 proposals showed Luna boxing the small dark-green cone. So before any check ran, I added to the check prompt an explicit exclusion of "the SMALL dark-green pointed hill".
- 2,382 calls, 0 failures, p50 5.2 s, weekly meter 2% before and after.

| | count |
|---|---|
| asked | 2,000 |
| mountain proposed / foot proposed | 382 / 105 |
| mountain verified (check yes) | 67 |
| foot verified (mountain and foot yes) | 3 |
| mountain rejected | 315 |
| mountain null (negatives) | 1,618 |

Eye check:
- Kept feet, all 3 (`sheet_kept.png`): 3 wrong. Two are the small cone (in one, Mario is climbing it). One is another course (sea, stone floor).
- Kept mountains, 24 of 64 (`sheet_nofoot.png`): about 20 are distant pale-green hills or ridges on the horizon above the pit rim, the bridge or the white wall. About 3 are the pit rim with the stone block or a top-of-frame strip. None is recognisably the central mountain.
- Rejected, 24 (`sheet_rejected.png`):
  - 6 small cone, 2 cone plus slope
  - 5 spawn background
  - 3 stone block or pit rim
  - 3 white wall or gate
  - 5 pale horizon hills of the same kind that other checks accepted, so the checker is inconsistent on those

  No rejection is clearly the central mountain.

Telemetry check of the labels (evaluation only; `labdir.py` -> `label_directions.json`). This is the ray through the box centre versus the azimuth from Mario to King Bob-omb (1636, 4242, -5567):
- Verified mountain boxes (64 on BoB with trace): signed error -47 / -40 / +63 / +79 / +84 deg at the 10/25/50/75/90th percentiles. 2% are within 30 deg. There are two clusters: from the pit the boxes point about 80 deg east, and from the Chomp field about 45 deg west of the summit.
- Rejected boxes: 9% within 30 deg.

Summit visibility (`inview.py` -> `summit_in_view.json`, `summit_in_view.png`): the summit is in frame in 15 of 1,938 BoB frames, and every one of those shows walls, fence or sky at that spot.

## Head (`train.py 3000 mountain 1`)
- Target: there are too few feet, so the verified MOUNTAIN box is used instead. Base = the bottom centre of the visible mountain box, which is the horizon line where it disappears.
- Negatives: mountain-null frames plus the rejected frames, as explicit cone and edge-hill negatives, plus the 1,330 climb non-course hard negatives.
- Held-out split by episode (crc32(src) % 5 == 0, plus d1e4off envs 0-7): 432 frames. Train has 55 positives and 1,513 negatives. The head fit keeps patch tokens on the CPU (GPU budget); the loss and Head are those of `spot.fit`.

| held-out (12 pos / 420 neg) | AP | thr (F1-best) | recall | precision | false fires, pit-looking | false fires, other | base err px median/p90 |
|---|---|---|---|---|---|---|---|
| mountain head | 0.13 (base rate 0.028) | 0.30 | 6/12 | 6/51 | 11/176 | 34/244 | 12.8 / 29.3 |
| shuffled-label control | 0.03 | 0.05 | 0/12 | 0/17 | 10/176 | 7/244 | - |

The head fires on 29 of 84 held-out rejected frames and on 35 of 1,330 hard negatives (training set). It even fits its own training set poorly (train AP 0.31).

## r5a films (runs/d1/e4/off envs 0-7, 48,003 film frames; `films.py`, `analyze.py`)
Fire rates at thr 0.30:
- 21.6 per 1,000 frames overall: 38.6 in course (reader) and 6.1 out of course.
- 11.4 per 1,000 held for 3 or more film frames.
- Fires in 22 of 24 episodes, 1,006 on BoB.

Angle error, evaluation only (the ray through the base pixel versus Mario -> King azimuth):

| | n | abs err p25/50/75/90 (deg) | within 30 | within 60 |
|---|---|---|---|---|
| head fires (base ray) | 1,006 | 46 / 53 / 63 / 73 | 2.8% | 66% |
| camera heading, same frames | 1,006 | 34 / 48 / 61 / 74 | 17.6% | 74% |
| camera heading, all BoB frames | 23,457 | 22 / 50 / 67 / 81 | 30% | 66% |
| shuffled head, matched course fire rate | 886 | 38 / 67 / 108 / 153 | 15% | 42% |

Histogram of absolute error in 10-deg bins: 2, 22, 4, 74, 327, 236, 208, 76, 13, 1, 17, 23, 3. The mass sits at 40-70 deg.

Where the fires are:
- The base rays meet at (444, 690, 5445), the pit's far rim (500 of 1,006 rays), and at (-2454, 973, -1720) (212 of the remaining 506).
- Mario's top cells are the Chomp field (-1000, 1000), the spawn (-6000, 6000) and the bridge approach (-4000..-2000, 5000).

Fire sheet (`fires_mountain.png/json`, 32 random fires): the base sits on the horizon above the far wall, the bridge or the pit rim in about 28. 2 are off BoB (castle interior, water). The rest are unclear. None is on a visible mountain.

## Reading
- The head cannot send the agent north past the Chomp. It points 40-70 deg off, and a camera heading alone beats it.
- The blocker is the same one the climb labels hit. The agent's own frames do not contain the mountain: the camera looks down, and the pit walls and the Chomp's walls hide the lower slopes.
- A text-grounded VLM label cannot fix that. Asked for "the big mountain", two independent Luna calls agree on the most mountain-like shape in view, so the errors are correlated.
- What would work: frames from positions where the mountain is actually in view (camera pitched up, or standing on the Chomp field's north edge), or a direction goal that does not need to see the mountain. Examples: "go through the gap north of the Chomp", or a Luna pointer asked for "the way up" on the live frame.

Files:
- Head and spec: `mountain.pt` (thr 0.30, report inside), `shuffled.pt`, `sight_explore.json` (written as requested, thr 0.30; not recommended).
- Reports: `train_report.json`, `films_report.json`, `label_directions.json`, `summit_in_view.json`.
- Labels: `labels.jsonl`, `asks.jsonl`, `checks.jsonl`, `s2.jsonl`.
- Sheets: `sheet_{kept,nofoot,rejected}.png/json`, `fires_mountain.png/json`, `summit_in_view.png`.
- Scripts: `ask.py`, `train.py [steps] [foot|mountain] [rejected-as-neg 0|1]`, `films.py`, `analyze.py`, `sheets.py`, `labdir.py`, `inview.py`.
- Not committed: `films_d1e4off.npz` (per-frame p/base/height, 9 MB), `train_scores.npz`.
