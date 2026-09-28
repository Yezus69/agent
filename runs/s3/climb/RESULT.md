# Audit of the climb pipeline (2026-09-28, second pass; `audit/`)

Verdict: with the fix below, `sight_climb.json` is safe for a dev run and useful for one step of the climb. It gives Mario a go-goal at the near end of the plank bridge at the north-west tip of the Chomp plateau, which is Luna's marker (1). In the r5a films that goal fires in 11 of the 15 episodes that reach the plateau. It will not carry Mario across the bridge by itself (see limits). The spec as first committed (`bridge.pt`, thr 0.15) had its threshold picked on the test set, and its head was trained with real bridges as negatives. Both are fixed in `bridge_v3.pt`, and the spec now points to it (the old spec is in `audit/sight_climb_v2.json`).

## What the earlier reports (below) got wrong
1. **The bridge head finds two bridges, and one of them is the climb bridge.** Telemetry (evaluation only) splits held fires (held for at least 2 film frames) into two bridges. Bridge A is on the south path: goal floor y about 256, cells x -2500..-1000, z 5500. Bridge B is at the plateau's north-west tip: plateau floor y 768, cells x -3000..-1500, z 0..1500. Mario's positions show a raised crossing there, from (-1750, 768, 1500) to (-3250, 768, 0) and on to y 960. An earlier probe (memory, 2026-09-25) found the walkable route to the mountain in the same place: the dirt ledge from the north-west plateau tip, which reached y 2,324. 14 of the 26 kept labels are bridge B (Chomp power meter, grey plateau wall, and the Chomp itself in two), not "one object seen from the start path or the pit" (`audit/lab_bridge_kept.png`). The report's second ray cluster, "(-1931, 722, 1397), 2,250 units west of the post", is this bridge. In the six runs, 212 of 264 BoB episodes reach the plateau (all of them by the elevator), but only 10 reach the far end of bridge B. This bridge is exactly the step the agent is missing (`audit/arrive.py`, `audit/nw.py`, `audit/bobmap2.png`).
2. **The hard negatives held real bridges.** `mine.py` takes frames that the HUD reader calls not in course. 21 of the 600 bridge hard negatives are in BoB, and about 19 of them show a bridge with the HUD on screen (`audit/hard_bridge_in_bob.png`). With flips, that is as many bridge frames as the 18 training positives. For comparison, 220 of the 268 fenced_track hard negatives are in BoB (the spawn dialog).
3. **The threshold was tuned on the test set.** `train.py` picks thr as the best F1 on the held-out rows. Grouped 5-fold CV over the training episodes picks 0.30 for the same head (OOF AP 0.49), and at 0.30 held-out recall is 3/8, not 6/8 (`audit/cv_bridge.json`).
4. **Luna's null labels miss most bridges.** All 7 held-out "false fires" at 0.15 show a real bridge (`audit/lab_bridge_held_topneg.png`). So every held-out precision above understates the real precision, and F1-picked thresholds come out too high.
5. **Minor overlaps.** 168 of the 600 hard negatives come from held-split episodes. They are not-in-course frames, so no labelled test frame was trained on, but the episodes overlap. The v1-to-v2 change (adding hard negatives) was decided from castle fires on the test films.

What is clean: no telemetry reaches training. `pool`, `pick`, `ask`, `mine` and `train` use frames, the HUD reader and Luna's text only, and Luna's prompt has no state in it. The labelled split has no episode overlap (197 train, 69 held-out episodes). The hard-negative files map back to their episodes exactly (mean pixel difference 0.7 after JPEG re-encoding).

## Fix: `bridge_v3.pt`
Same labels, same split and the same Spot fit as before; mu and sd are computed in chunks, so the peak is 2.6 GB. The hard negatives are re-mined with the agent's own senses only: the reader must call the frame not in course, and every decision frame within ±5; the reader's scene must not be course; and held-split episodes are excluded. Of the 600 picked, telemetry puts 0 in BoB; 407 are used. The threshold comes from grouped 5-fold CV on the training episodes: 0.40. The held-out set was scored once. Scripts: `audit/clean.py`, `audit/train_v3.py`, `audit/films_v3.py`.

| | v2 `bridge.pt` | v3 `bridge_v3.pt` |
|---|---|---|
| held-out AP (8 positives, noisy negatives) | 0.41 | 0.59 |
| threshold | 0.15, picked on held-out (CV: 0.30) | 0.40, picked by CV |
| held-out recall at that threshold | 6/8 (3/8 at the CV threshold) | 6/8 |
| held-out labelled false fires, pit / other | 2/177, 5/227 | 2/177, 2/227 |
| p on the held-out bridge-B positives it finds | 0.18, 0.17 | 0.50, 0.56 |
| r5a films: fires per 1,000, in course / not | 31.0 / 4.7 | 21.2 / 3.2 |
| held film fires outside BoB (telemetry) | 15 | 0 |
| 48 random film fires not shown before, by eye | about 41 bridges; 6 wrong (2 pit walls, 1 fade, 1 grey wall, 2 outside BoB) | 47 bridges, 1 unclear |
| film episodes reaching the plateau with a held bridge-B fire | 12/15 | 11/15 |

Both heads miss the same 2 held-out positives: bridge B as a small box at the end of the fenced plateau path (`audit/held_pos_v3.png`).

## Safety of the spec (telemetry, evaluation only)
The goal's world point is where the camera ray through the goal pixel meets a floor map built from Mario's positions, so it is approximate.
- With Mario at plateau height, v3 at=0 goals land on plateau-height floor 154/162 times and on low floor 4/162. In those 4, Mario is already on bridge B and the base sits behind him at the deck's edge (`audit/v3_plateau_goal_low.png`, `audit/v3_plateau_fires.png`).
- From low ground (v2), 90 of 125 fires come from the spawn-side approach to bridge A, which the agent already crosses in 217 of 264 episodes. 30 come from the pit or from under bridge A. Those goals are wasted, not falls.
- No goal sends Mario into the pit as a destination.

## Limits for the dev run
- at=0 targets the near end. Once Mario stands on the bridge, the base is at or behind his feet, so the goal either pulls him back or is reached on the spot. The spec will not drive the crossing. With at 0.5 or 1.0, the floor-map estimate puts 159 of 162 plateau-height goals ahead of Mario on plateau-height floor and none on low floor. That is untested in play, and it is the variant to A/B next (`audit/behind_v3.json`, `audit/atzone_v3.json`).
- A go-goal on a fixed landmark repeats: it is reached, rests 10 ticks, and fires again. In a frozen collection run this only wastes goals. With a learner on the drill reward, it becomes a reward farm at the near end.
- Sight takes one list, so this spec replaces `runs/s3/sight_chomp.json`. Merge the two if the post and star goals should stay in the same run; list order is priority.
- fenced_track is worse than reported. In a fresh sample of kept labels, 15/24 are the spawn dialog and 6/24 the Chomp plateau's fenced cobbled path, the pen-fence confusion the prompt warns about. 15/16 fresh film fires are the spawn dialog. iron_ball fires on Bob-ombs, the chain and the elevator wheel; 3 of 16 fresh fires may be real balls on a dirt track. Neither head belongs in a spec.

Not committed because of size: `audit/films_v3.npz`, `audit/hard_v3/` and the feature caches (deleted).

---

# Climb Spot heads on the climb labels (2026-09-28)

Bottom line: only the bridge head is usable. It finds the wooden plank bridge over the brown pit on the approach from the spawn. It does not find a bridge between the Chomp and the mountain. The fenced_track head is the spawn view: the stone path with the Bob-omb Buddy text box. The iron_ball head fires on Bob-ombs, the Chomp's chain links and the elevator wheel. Neither of those two teaches anything about climbing. The spec `sight_climb.json` therefore holds the bridge only: go at 0, k=3, thr 0.15. I left fenced_track out on purpose. With priority over the bridge, it would send the agent back to the spawn path at every course entry. Its head is kept in `fenced_track.pt`.

## Setup
- Heads: `couch/agent/spot.py` fit on DINOv3 patch tokens (Eyes 320x240), 3,000 steps, horizontal-flip augmentation. Script: `train.py [steps] [hard.json]`.
- Positives: the verified boxes. Negatives: frames where this marker is null. Frames Luna proposed but the check rejected are left out of both, because two thirds of the rejected bridges are real.
- Held-out split, by episode: crc32(src) % 5 == 0, plus every labelled frame from runs/d1/e4/off envs 0-7, so the film test episodes are never trained on. That gives 432 of 2,000 frames and 69 of 266 episodes. Held-out positives are few: bridge 8, fenced_track 17, iron_ball 5. Every held-out number below is correspondingly noisy.
- Pit split of negatives: a regex over Luna's three evidence strings (pit, elevator, brown wall, walled, enclos...). No telemetry. 930 of 2,000 frames count as pit-looking.
- v1 had no hard negatives. On the r5a films it fired on the castle interior: the red-carpet stairs with railings, 44 fires per 1,000 non-course frames and 1,049 fires off BoB (`v1/`). Held-out pit false fires were already low: 1/177. So the final v2 adds reader-non-course hard negatives (`mine.py`): non-course frames (HUD reader) from the training runs where the v1 head reached p >= thr/2, capped at 600 per head (bridge 600, fenced_track 268, iron_ball 462). I did not add pit hard negatives, since the held-out pit false-fire rate stayed below 1.2%.

## Held-out results (v2, final; thr = best F1 on held-out)
| head | train pos/neg (+hard) | AP | thr | recall | precision | false fires, pit-looking negatives | false fires, other negatives | base error px, all positives (argmax) median/p90 | base error px, fired positives |
|---|---|---|---|---|---|---|---|---|---|
| bridge | 18/1495 (+600) | 0.41 | 0.15 | 6/8 | 0.46 | 2/177 | 5/227 | 15.8 / 34.8 | 14.0 / 18.2 |
| fenced_track | 71/1298 (+268) | 0.92 | 0.35 | 15/17 | 0.83 | 1/181 | 2/167 | 8.7 / 69.6 | 8.6 / 16.4 |
| iron_ball | 14/1497 (+462) | 0.43 | 0.35 | 2/5 | 0.40 | 2/176 | 1/233 | 6.9 / 56.1 | 48.1 / 80.1 |

v1 without hard negatives: bridge AP 0.49 at thr 0.35 with recall 4/8; fenced_track 0.91; iron_ball 0.35. Recall and false fires at other thresholds are in `thr.json`; there, "12/N" means at least 12. fenced_track's high AP only says it re-finds its labels, and those labels are the spawn path.

## r5a films (runs/d1/e4/off, envs 0-7, 24 episodes, 48,003 film frames at every 2nd tick; `films.py`, `analyze.py`)
| head | fires per 1,000 frames, all | in-course (reader) | not in course | held >= 2 film frames | episodes with a fire |
|---|---|---|---|---|---|
| bridge v2 | 17.2 | 31.0 | 4.7 | 13.7 | 23/24 |
| fenced_track v2 | 19.8 | 30.7 | 9.8 | 16.5 | 20/24 |
| iron_ball v2 | 8.5 | 17.4 | 0.5 | 4.6 | 18/24 |
| bridge v1 (thr 0.35) | 32.2 | 18.8 | 44.4 (castle stairs) | 24.6 | 24/24 |

What I saw on the 32-fire sheets (`fires_<marker>.png` + `.json`; v1 sheets in `v1/`):
- bridge v2: about 21 of 32 show the plank bridge over the pit with the base point on or at the bridge. About 5 are wrong: 2 fade-to-white frames, 2 close-ups of the pit wall at p 0.20-0.23, and 1 on the Chomp's chain. The rest are unclear, mostly a base point at the frame edge. Every v2 fire is in BoB. In v1, 13 of 32 fires were the castle staircase.
- fenced_track v2: 30 of 32 are the spawn view with the Bob-omb Buddy dialog and the grey stone mound. 1 is the stone path. 1 (v1 sheet) is the fenced cobbled path at the bridge. None is the mountain track.
- iron_ball v2: Bob-ombs in the pit 12, Chomp chain links 8, elevator wheel 5. 3 are dark spheres beside a fenced dirt path that might be real iron balls (unclear). The rest are unclear.

## Where the heads fire (telemetry, evaluation only: eval_trace at the film tick)
Baseline, where the agent is in BoB (23,457 frames): Mario's y is 0 / 54 / 768 / 1,513 at the 10/50/90/99th percentiles. The most visited 1,000-unit cells are (1000,4000), the elevator pit, with 4,836 frames, then (-8000,4000) 3,182 and (-4000,3000) 2,298. The HUD reader's course flag agrees with telemetry on 22,412 frames; 439 reader-course frames are not BoB (other courses).

The "object" point is the least-squares meeting point of the camera rays through the head's base pixel (RANSAC, 300-unit tolerance, 2 clusters). It is approximate, because the baselines are short.
- bridge (796 fires on BoB, 31 off): Mario's y is 35 / 416 / 1,000 (10/50/90). The top Mario cells are (-2000,1000), (-2000,5000), (-3000,5000), (-4000,5000), (-1000,1000) and (-1000,5000). The rays meet at (-983, 255, 5666), 483 of 796 rays, which is the pit bridge on the south path between the spawn (-6558, 0, 6464) and the elevator (1612, 300, 4611). A second cluster at (-1931, 722, 1397), 229 of the remaining 313 rays, sits at Chomp-field height, about 2,250 units west of the post. Neither point lies between the Chomp and the mountain (King at (1636, 4242, -5567)). So this is the approach bridge, not Luna's marker (1).
- fenced_track (923 on BoB): 776 fires (84%) have Mario in the spawn cells (-7000..-6000, 6000) with median y 0. The rays meet at (-4541, 47, 5931), 801 of 923: the stone path ahead of the spawn. This is not the mountain track.
- iron_ball (409 on BoB): Mario's cells are scattered and y is 0 / 289 / 1,062. The rays form no dominant cluster (82 of 409 near (-2573, 25, 1761), 50 of 327 near (83, 530, 893)). No single object.

## Reading for the climb (the owner's goal is all stars)
The agent's own frames hold one usable route marker, the approach bridge, and nothing from the mountain. The fenced track and the iron balls cannot be learned from frames the agent never sees: the r5a films never show the mountain track. Two things decide whether a head helps the climb: play that reaches the Chomp's far side and the mountain base, and labels taken on those frames. The label step also needs the ring at the box centre, or a drawn box, instead of the bottom centre. An iron-ball head should come from frames where Luna agrees on "dark sphere rolling on the mountain track", checked by eye. A Bob-omb or chain detector is not one. As a goal, bridge thr 0.15 is F1-best on only 8 held-out positives. Its wrong fires on the sheet sit at p <= 0.23, so raise it to 0.25 if pit-wall goals show up; held-out recall then drops to 3/8.

Files: `bridge.pt`, `fenced_track.pt`, `iron_ball.pt` (with `thr` and `report`), `sight_climb.json`, `train_report.json`, `films_report.json`, `thr.json`, `fires_*.png/json`, `v1/`. Scripts: `train.py`, `mine.py`, `films.py`, `analyze.py`, `thr.py`. Not committed: `films_d1e4off.npz` (per-frame p, base and height for all 48,003 film frames, 12 MB), `hard/`, `hard.json`, `hard_found.json`.

---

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
