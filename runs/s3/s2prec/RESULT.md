# S2 precision frame set (E4 Director asks, labels checked by eye)

`runs/s3/s2prec/frames.npz` (165 MB, savez_compressed): 1140 Director asks from runs/d1/e4/{on,on2,on_decoy,on_decoy2}, envs 0-7, ticks that have a film frame (even ticks only; 1205 odd-tick asks skipped). All frames are in course level 9.
Fields: `frames` uint8 (1140,240,320,3) (the film frame at the ask tick); arm env ep tick secs; `answer` (Luna's JSON); `point` (x,y in 320x240, NaN = null);
x y z dist (horizontal distance to the post), level, cam focus; `pu pv` (base projection), `tu tv` (+150 top), `tv205` (+205 = real top: Mario stands on the post at y 973), zc;
`in_view` `vis_orig` `true_orig` (original criterion); `geo_visible` `wood` `post_visible` `true` (revised criterion).

## Episode index bug in protoeval (and in the 24/211 number)
"Episode increments when the env's tick goes down" is wrong whenever an episode has no asks or the next episode's first ask comes at a larger tick (env 0: no asks in episode 0, so all its asks were put in episode 0 and read from the wrong film and trace). 1138 of 7654 rows (15%) got the wrong episode.
Fix (`episodes.py`): the fleet is lock-step, so an ask's arrival step = start of episode k + tick + secs*6.8. The episode for each row is chosen to minimise the total variation of that clock along director.jsonl order. Checks: 0 per-env order violations, no back-step > 89 steps, and 117/117 S2 goals in drill.jsonl (which logs its own ep) matched.

## Labels checked by eye (sheets/*.png; zoomed crops in sheets/zoom_*.png)
Original criterion (in view, level 9, zc > 50; true = within 30 px of the base horizontally, from top-30 to base+20; no occlusion): **25 of 59 wrong (42%)**.
- true (all 11): 1 wrong. #959: the point is on the Chomp's body, 21 px right of a post the Chomp hides.
- false (24 random): 0 wrong.
- visible with Luna null (24 random; only 5 frames meet d<1500 and y>600, so the set is d<3000): **24 wrong**. In 19 the post is behind the pit/plateau cliff or a rock slope. In 5 it is behind the Chomp.

Revised criterion (no Luna):
- `geo_visible`: at least one of the points base+40/110/190 is in frame and a ray from the camera reaches it over a terrain heightfield (`terrain.py`). The heightfield is the maximum grounded Mario y per 50-unit cell from 13k telemetry traces; gaps are dilated and enclosed unvisited regions are filled as solid.
- `post_visible` = `geo_visible` and `wood` >= 0.3. `wood` is the fraction of wood-coloured pixels in a strip at the projected post. On the checked frames it was 0.58-1.00 where the post is visible and 0.00-0.07 where the Chomp covers it.
- `true` = `geo_visible` and the point lies in a box scaled to the projected post height s: |dx| <= max(8, 0.35s), from top - max(10, 0.5s) to base + max(6, 0.2s).

Re-check: **0 of 65 wrong**.
- true 10/10 right.
- false 24/24 right.
- every geo-visible frame with a null answer, 7/7 right: 6 Chomp-covered (not visible), 1 a real miss (#742, post and red coin clearly visible, Luna said null).
- 24 frames visible under the original criterion but occluded under the revised one, 24/24 really occluded. In 3 of them only the red coin above the post shows over the plateau edge.
- Borderline: #1086. The point is at the base of a post the Chomp mostly hides, and it is counted as true.

## Counts (revised)
- Frame set: 105 points, 10 true.
- `post_visible`: 11 frames. Luna points on 10 of them (9 true, and #752 aimed away from a post at the frame edge) and says null on 1.
- Near the post (d<1500, y>600): 12 points, 8 true. No visible-null frames there.
- Telemetry-only over all 7654 asks (24 envs, odd ticks too, corrected episodes, no wood test): 733 points, 115 true (15.7%). Near the post: 111 points, 102 true (92%).

Rebuild: `terrain.py sheets/heightfield.png` (writes heightfield.npy, ~100 s), then `build.py`, then `sheets.py frames.npz sheets`.
