# State (core, 2026-11-05 07:40): four stars overnight (R402-R405, instrument cards); audit clean - no restores, no placement, telemetry out of the loop; O12-frozen running (3 frozen networks, no LLM, real time, new saves), read about 09:20

- **Distance to the bar:** 1 of 120 stars - 'Behind Chain Chomp's Gate', taken four times by different bodies (each its own save):
  body 9 in O11-3 at 01:13 (R402), body 12 in O11-4 at about 02:47 (R403), body 20 in O11-5 at about 04:40 (R404),
  body 14 in O11-6 at about 06:25 (147 s after its release).
- **R400 (O11-1, v11.6):** 39 pounds (5.6 per 30 min, 13 in the sixth window), 3 releases (bodies 3, 8, 21), 10 lives with
  2+ pounds, win-stay 120 wins / 90 repeats; after release the closest approach to the star 1,223 u - Terra's picks for
  collecting the star took post frames (pool mixing, live-look place reorder), fixed in v11.10-v11.11.
- **R401 (O11-2, v11.11 + v11.8):** 27 pounds (v11.8's survival-weighted approach cut them early; reverted), one confirmed
  release; body 14 went for the star, 236 s within 600 u, 13.5 s within 200 u, closest 101 u, never touched it; Terra's picks
  for the milestone kept choosing frames 1,440-2,263 u from it; its ratings were flat across the post-release area.
- **R402 (O11-3, v11.14, SP):** the first star (body 9, 86 s after its confirmed release); 40 pounds, 5 releases; the other
  four releases were never confirmed (release clips dropped from the check queue or never checked), so those bodies were
  never moved on to the star and three ended in restarts 546-1,025 u from it.
- **R403 (O11-4, v11.15, PP):** the second star (body 12, own save, never moved on), 50 pounds (7.1 per 30 min), 4 releases,
  the other three released bodies 124-370 u from the star then died; falsified on Codex (8 points against 6).
- **R404 (O11-5, v11.16, PP):** the third star (body 20, the full chain; its touch left the first won spot for collecting the
  star); 40 pounds, 2 releases; falsified on Codex (7 points against 6, with checks at 20 a minute).
- **R405 (O11-6, v11.16, SP):** the fourth star, body 14, 147 s after its release, led by the won spot from body 20's touch;
  Codex 2 points. Chain O11-1..6 (20:54-06:52): pounds 39/27/40/50/40/18, releases 3/1/5/4/2/2, stars 0/0/1/1/1/1;
  stars per release 0/4 then 4/13; Codex weekly meter 34 -> 64.
- **Running:** O12-frozen (07:34, R406 traced it; listed by D054 but already meets H7): the final, first-star and start-of-night networks, 32 bodies each, frozen, Terra off, no memory from training, new saves, 100 real-time minutes; primary = lives reaching the post top per body-hour, final vs start.
- **Audit 11-05 (telemetry for evaluation only, 6 runs, 16,900 lives):** all 5,520 restarts are power-ons that began on the castle
  grounds; every death in the course went back to the castle (5 sensed deaths were not deaths); all 14,445 course entries came
  through the painting, 14,424 at the course start 8,192 u from the post (21 restarted before Mario appeared). Star lives: body 9
  from a power-on (course at 86 s, post 167 s, star 272 s); bodies 12, 20, 14 after deaths (castle -> course, post at 34-56 s).
  Unlike one player at a TV: 32 consoles and saves, one network; training ran lock-step at about 1.8x; Terra's step list for the
  star comes from what the language model knows of SM64 (a prior, H2) - no evidence for a game an LLM does not know.
- **Not yet shown:** these are instrument cards, so no rung passes - B5 needs a pre-registered frozen read of the final
  network, paced in real time (H5), against a frozen earlier network; B1 (Q4) still needs its frozen-copy curve.
  2-hour instrument cards chained from each other's state toward 10 hours (charter: instrument cards <= 2 h); each read and
  recorded before the next; v11.7 (event-lifted checks) waits for O11-2.
- **R399 (O10-trace18, v11.1):** 9 pounds in 40 min, one two-pound life; within-300-u course time 4.5-5.3% (R398 3.2-4.0%),
  grounds 0.18-0.22 (0.26-0.35); deaths unchanged; the per-body ladder never acted (bodies die about 25 s after a first
  pound, confirmation takes 20-40 s); the star's first picks were by the post (fixed v11.3/v11.5); own move 0 pays in 839.
- **Odds of a star by 08:00 as built: about 40-50%** (basis: about 1 release an hour; P(star | release) unmeasured - both
  releases failed for reasons v10.4/v11 remove; the pound rate fell within R398 because of the proven-move defect). Not
  above 50% until a release ends at the star or the pound rate doubles. Several stars: most likely the same star by
  several bodies (each body has its own save); a second, different star needs per-holding milestone votes (not built).

## What R398 showed (O10-trace17, v10.3, 92 body-hours; telemetry for evaluation only)

- 9 pounds (5, 2, 2 per 30 min), one three-pound life; all 9 pounds inside checked clips; Terra confirmed the release.
- After the release body 4 came within 492 u of the star in 2 minutes; its progress sense fell to 0.9 in the changed world
  and the lost restart ended the life at 6.4 minutes (R397's body 8 kept old goals and wandered 38 minutes).
- The proven move for the first stake pound was 'A then A' (no Z), set in O10-trace14 from the try running when Terra's
  frame showed the stake sunk 1-3 s after the pound; 46% of tries since then used it.
- The death head separates a death within 6 s in the Chomp's zone at AUC 0.992, but a death near the frontier cost 0.2
  in search against a critic of -0.22 on the post top, so dying and living cost the planner the same.
- On the post top: stick still 89%, p(Z after A) 0.14; the world model imagines the same reward for every move (0.12-0.13).
- 1,587 visits within 300 u of the post, median 2 s; 78% of 1,831 deaths in the Chomp's reach; grounds share 0.26-0.35,
  half of it in the moat; credit before confirmed steps +2.55 vs random +0.17.

## v10.4 + v11.1 (521749ad, f1d08575, 30cb1c91; 104 + 28 tests)

- Per-body steps: a confirmed ladder step moves that body to the plan's next milestone for the rest of its life (never
  backwards). A body ahead takes goals only for that milestone (Terra-picked spots, else spots at the place Terra names,
  else where its last step was made), is never restarted as lost, holds its shard's scheduled restart, gets its presses
  near the target checked first and a live look from Terra every 60 s (rated frames; Terra's chosen frames become goals).
- Terra names the places of the milestones after the current one (text only) and picks spots at them first, every 120 s;
  a pick for one milestone never relabels another's spot.
- Practice: the policy's own move competes with Terra's moves on outcomes; still moves hold the stick from their start;
  no proven move. Search and dreams price an imagined death at 1.0 everywhere (the pay keeps 0.2 near the frontier, R385).
- A quarter of each batch comes from the top tenth of Terra-rated moments, drawn e times as often per 5 rating points.
- Lost restarts after 90 s; star touches labelled as current-star steps; ms per tick by loop part in the log.

## Still open (measured)

- The Chain Chomp: 78% of deaths; whether the 1.0 price in search cuts them is O10-trace18's read.
- Throughput: the play loop runs on one core at about 53 ms a tick; search is about 11 ms a call, bound by launches.
- Checks: about 30 a minute, mostly red-coin clips (431 other steps, 7 ladder steps, 1,135 dropped in R398).

## The owner's direction (11-05: H7, D054)

- One complete system learning together in the run, only DINOv3 frozen, Terra inside; no staged builds; code not documents;
  first-star odds over 50% before a long run; judge by gameplay; no brittle per-scene logic. 11-04 night: full autonomy,
  solve every problem in the way of several stars in 10 hours, think as an expert; spend Codex only where it buys gameplay.
- 11-05 rule H7 (D054): the trained agent plays every star without any LLM; Terra teaches in training, its calls must fall.
  Next build after O12-frozen: step sense, next-goal head and own step reward in the weights; LLM calls per body-hour reported.
