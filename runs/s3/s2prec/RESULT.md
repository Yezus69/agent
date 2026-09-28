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

# Precision variants (2026-09-28)

## Pre-registration (written before any variant result beyond the first 33 V0 frames)
Eval set `evalset.npz` (255 frames, built by `run.py`): P = 8 frame-set positives (post_visible, d < 1500); X = 32 extra positives from the E4 films (on, on2, on_decoy, on_decoy2, off; envs 0-7; same revised label, `ext.py`, at most 2 per episode 80 ticks apart; all 40 positives checked by eye on `sheets/eval_pos_*.png`: post visible in 40/40, #5 cut by the left edge, #26 small behind the fence); H = all 95 frames where E4's Luna gave a false point; R = 120 random frames with the post not geo-visible and no E4 point (60 in the pit y < 500, 60 elsewhere). Same task text (runs/d1/task_chomp.txt), 8 concurrent calls, gpt-6-luna.
Expected / kill (checked at 150 calls):
- V0 (ASK/SCHEMA, effort low): H false rate 30-60 % (E4 picked them, Luna repeats systematic errors), R 2-8 %, recall 80-100 %, p50 ~6 s.
- V1 (V0 + full-frame ring check): H false < 15 %, recall >= 70 %, p50 ~12 s. Kill if recall < 60 %.
- V2 (effort medium): small precision gain, p50 x2. Kill if H false >= V0 and recall not higher.
- V3 (3x bicubic): about V0. Kill as V2.
- V4 (task-blind inventory of the frame, then a text-only pick against the task; nothing task-specific in code): attacks the root cause seen in E4's answers (primed by the task, Luna "sees" a Chain Chomp next to the elevator pole in the pit). Expect H false < 10 %, recall 60-85 %, p50 ~12 s. Kill if recall < 50 % or H false >= V0.
Added during the run (V1b's wording was fixed before it ran, but this note about it was written after its result; V1c and V0&V0b were written before theirs):
- V1 was killed by its rule at 144 frames (recall 5/27). Its reasons show why: the strict wording ("context really visible, not assumed") makes Luna demand a visible chain, and it does not read SM64's chain (a row of black balls) as a chain. V1b = the same full-frame ring check, reworded: no if it is a different object or if the named neighbour is nowhere in the frame; a hidden connection is fine when the neighbour is visible beside it.
- V1c = V1b with two images (clean frame + a copy with a thinner, wider ring, r 30 px at 640x480, 2 px), because the V1b ring (r 18, 3 px) crosses a small post and Luna then calls it "a small dark area" (misses #12, #13, #19, #21, #30, #39). Expect recall >= 80 % with H false <= 10 %, R <= 1 %. Kill if recall <= V1b.
- V0&V0b = two independent V0 calls on the same frame, point kept only if both points are within 15 px (latency = the slower call). V0 re-run gave 10 % false points on random negatives on which E4's Luna had said null, so most false points are not tied to the frame; expect R false 1-3 %, H 20-30 %, recall ~85 %.
- V4b (V4 inventory + a pick that must also cite the listed context object) was written (`pick.py`) but not run: V4's two sequential calls cost p50 16 s, and the call budget went to V1c instead.

## Results (1,452 Luna calls; gpt-6-luna, effort low unless stated, 8 concurrent)
All 255 frames (V2, V3, V4 stopped at 150 by plan: V2 and V3 were no better than V0, V4 was too slow). V1b2 = the V1b check on V0b's points (a replicate of V1b). "est. precision at E4 mix" = rec*11 / (rec*11 + fH*95 + fR*1034), which re-weights the strata to the 1,140 E4 asks (11 with the post visible, 95 E4 false points, 1,034 other). Latency is per frame; for V1* it adds the check only when the first call gave a point.

| variant | frames | precision (true/points) | recall P+X | recall P (frame set) | false on hard neg | false on random neg | est. precision at E4 mix | latency p50 / p90 s |
|---|---|---|---|---|---|---|---|---|
| V0 | 255 | 37/95 = 0.39 | 37/40 = 0.93 | 7/8 | 45/95 = 0.47 | 12/120 = 0.100 (6/60 pit, 6/60 else) | 0.06 | 6.1 / 13.7 |
| V0b | 255 | 36/82 = 0.44 | 36/40 = 0.90 | 7/8 | 43/95 = 0.45 | 3/120 = 0.025 (1/60 pit, 2/60 else) | 0.13 | 13.6 / 18.5 |
| V1 | 144 | 5/5 = 1.00 | 5/27 = 0.19 | 1/5 | 0/56 = 0.00 | 0/61 = 0.000 (0/32 pit, 0/29 else) | 1.00 | 9.8 / 17.8 |
| V1b | 255 | 27/33 = 0.82 | 27/40 = 0.68 | 6/8 | 6/95 = 0.06 | 0/120 = 0.000 (0/60 pit, 0/60 else) | 0.55 | 8.0 / 23.0 |
| V1b2 | 255 | 23/26 = 0.88 | 23/40 = 0.57 | 5/8 | 3/95 = 0.03 | 0/120 = 0.000 (0/60 pit, 0/60 else) | 0.68 | 15.1 / 27.9 |
| V1c | 255 | 34/37 = 0.92 | 34/40 = 0.85 | 6/8 | 2/95 = 0.02 | 1/120 = 0.008 (0/60 pit, 1/60 else) | 0.47 | 8.0 / 23.6 |
| V2 | 150 | 26/64 = 0.41 | 26/28 = 0.93 | 4/5 | 28/56 = 0.50 | 9/66 = 0.136 (2/36 pit, 7/30 else) | 0.05 | 17.5 / 31.1 |
| V3 | 150 | 25/60 = 0.42 | 25/28 = 0.89 | 4/5 | 27/56 = 0.48 | 6/66 = 0.091 (3/36 pit, 3/30 else) | 0.07 | 6.8 / 14.2 |
| V4 | 150 | 20/31 = 0.65 | 20/28 = 0.71 | 3/5 | 8/56 = 0.14 | 3/66 = 0.045 (0/36 pit, 3/30 else) | 0.11 | 15.7 / 23.9 |
| V0&V0b | 255 | 28/52 = 0.54 | 28/40 = 0.70 | 7/8 | 22/95 = 0.23 | 2/120 = 0.017 (1/60 pit, 1/60 else) | 0.16 | 14.0 / 20.7 |
| V1b&V0b | 255 | 22/24 = 0.92 | 22/40 = 0.55 | 6/8 | 2/95 = 0.02 | 0/120 = 0.000 (0/60 pit, 0/60 else) | 0.75 | 15.2 / 25.3 |

The same frames for every variant (the first 150 of the shared order):

| variant | frames | precision (true/points) | recall P+X | recall P (frame set) | false on hard neg | false on random neg | est. precision at E4 mix | latency p50 / p90 s |
|---|---|---|---|---|---|---|---|---|
| V0 | 150 | 25/61 = 0.41 | 25/28 = 0.89 | 4/5 | 28/56 = 0.50 | 7/66 = 0.106 (2/36 pit, 5/30 else) | 0.06 | 6.2 / 13.4 |
| V0b | 150 | 25/58 = 0.43 | 25/28 = 0.89 | 4/5 | 30/56 = 0.54 | 3/66 = 0.045 (1/36 pit, 2/30 else) | 0.09 | 13.4 / 18.2 |
| V1 | 144 | 5/5 = 1.00 | 5/27 = 0.19 | 1/5 | 0/56 = 0.00 | 0/61 = 0.000 (0/32 pit, 0/29 else) | 1.00 | 9.8 / 17.8 |
| V1b | 150 | 19/21 = 0.90 | 19/28 = 0.68 | 4/5 | 2/56 = 0.04 | 0/66 = 0.000 (0/36 pit, 0/30 else) | 0.69 | 8.6 / 22.4 |
| V1c | 150 | 23/25 = 0.92 | 23/28 = 0.82 | 3/5 | 1/56 = 0.02 | 1/66 = 0.015 (0/36 pit, 1/30 else) | 0.34 | 9.9 / 23.5 |
| V2 | 150 | 26/64 = 0.41 | 26/28 = 0.93 | 4/5 | 28/56 = 0.50 | 9/66 = 0.136 (2/36 pit, 7/30 else) | 0.05 | 17.5 / 31.1 |
| V3 | 150 | 25/60 = 0.42 | 25/28 = 0.89 | 4/5 | 27/56 = 0.48 | 6/66 = 0.091 (3/36 pit, 3/30 else) | 0.07 | 6.8 / 14.2 |
| V4 | 150 | 20/31 = 0.65 | 20/28 = 0.71 | 3/5 | 8/56 = 0.14 | 3/66 = 0.045 (0/36 pit, 3/30 else) | 0.11 | 15.7 / 23.9 |

What the numbers say
- Resolution and effort do nothing. V3 (3x bicubic) and V2 (effort medium) match V0 on every rate, and V2 is 2.5-3x slower.
- Most false points do not belong to the frame. On random negatives where E4's Luna said null, V0 now points 10 % of the time and V0b 2.5 %. Same settings, different hour (pooled 15/240 = 6 %, 95 % CI 4-10 %). On E4's hard negatives about half repeat (47 %, 45 %). Latency also moves with the hour: V0 p50 6.1 s, V0b 13.6 s, same config. Other agents share the Luna account, so compare latencies only within about 2x.
- Two V0 calls that must agree (V0&V0b) halve the hard-negative false rate and cost a quarter of the recall. Not worth it.
- A second independent call that sees the whole frame removes almost all false points. The wording decides the recall:
  - V1 (strict: context "really visible, not assumed"): recall 19 %, killed. Luna asks to see the chain and does not read SM64's row of black balls as one.
  - V1b (no if it is a different object or the named neighbour is nowhere in the frame): recall 68 %, replicate 57 %. The ring (r 18, 3 px) crosses a small post, and Luna then calls it "a small dark area".
  - V1c (V1b wording, clean frame + a copy with a thin wide ring): recall 85 %, hard-negative false 2 %, random 1/120. Paired on the same 37 true V0 points, V1c passes 34 and V1b 27 (9 pass only with V1c, 2 only with V1b). On the 58 false V0 points, V1c passes 3 and V1b 6.
- V4 (my idea: list the frame's objects without the task, then a text-only pick against the task) stops the hallucinated context: 0/36 pit frames false. But the text pick takes any "wooden post" when no Chomp is listed and rejects real posts over details, so recall is 71 %, and two sequential calls cost p50 16 s. V1c beats it on every measure. The stricter pick (`pick.py`, V4b) was not run.

## Recommendation: V1c
Keep the live Director call as it is (ASK/SCHEMA, effort low, 2x nearest). When it returns a point, make one more independent call with two images, the clean 2x frame and a copy with a thin magenta ring (r 30 px at 640x480, 2 px) at the point, using `CHECK3` in `run.py`. Accept the point only on yes. This is the director.py `verify` path with its crop CHECK replaced by `CHECK3` and the two full frames. Nothing in it is specific to a star; the task text supplies the object and its neighbour.
Expected, from this set:
- Precision on this eval mix 0.92 (34/37, 95 % CI 0.79-0.97).
- Recall on visible-post frames within 1,500 units 0.85 (34/40, CI 0.71-0.93).
- False points: 2 % of frames where E4 pointed wrongly (CI 0.6-7 %) and 1/120 random frames (CI 0.1-4.6 %). The model estimate is about 0.3 %: V0's 6 % false rate times the check's 3/57 pass rate on false points.
- At the E4 frame mix, where about 1 % of asks show the post, estimated precision is 0.5-0.6 (0.16 at the top of the random-rate CI), against 0.06 for V0 today.
- Latency: null answers unchanged (p50 6-8 s at 8 concurrent). Point answers wait for the check too: check p50 12.8 s and p90 15.4 s, so the total is p50 19.7 s and p90 32 s. Under E4's 24-env load, where the first call alone took p50 12 s, expect roughly 25-30 s for an approved point.
- Because an approved point is 20-30 s old, run the check on the newest frame, with the point carried forward by the sight tracker, rather than on the frame that was asked about. Not measured here.

Remaining false points (`sheets/V1c_false.png`): all 3 are the checkered elevator's pole in the pit, seen from the pit edge while a Bob-omb stands on the grass above. The check reads the Bob-omb as "the chained black ball visible beside it" (#94, #95, #252). V1b's extra ones (`sheets/V1b_false.png`) are the same pole plus a close Bob-omb (#76) and a point on Mario beside a Chomp-hidden post (#88).
Misses (`sheets/V1c_miss.png`):
- #5 and #24: V0 said null because the post was hidden or at the frame edge.
- #6: V0's point landed on Mario standing in front of the post.
- #10: close-up post with the Chomp off screen; the neighbour rule rejects it by design.
- #14: the check still asks for a visible chain.
- #26: V0's point was on the fence.
Caveat: every positive is one object in one course. The check's wording is general, but its recall on other targets is unmeasured.

Files: `ext.py` (extra positives), `run.py` (eval set and variants V0-V4, V1b, V1b2, V1c), `score.py` (tables; `@150` = common subset; `A&B` = agreement), `sheetv.py` (false/miss sheets), `pick.py` (V4b, not run). Raw answers are in `out/<variant>.jsonl` and Luna logs in `out/<variant>_s2.jsonl`.
