# State (core, 2026-11-09 09:20): target switched to Big Bob-omb on the Summit (owner override D061). No body has ever been above ~1,600 after landing (summit 4,193); exploration is capped by the frozen policy (O80). Running: O83-climb (to 10:36); next O85-learn (rarity-of-place pay)

## The owner's binding direction (11-07 / 11-08, his words in the transcript)

- No LLM, no judge, no teacher, no cheating (H1-H7): "figure out how to make our agent improve without the help of a judge or
  teacher". Coins are not progress: "a star does". He wants several stars and a breakthrough, not essays or idle compute.
- "Same code will have to get all stars and beat the game sm64. It will have to play bloodborne and beat it." So no
  hand-written behaviour for one kind of goal. "No game change, sm64 is the game you need to figure out."
- 11-09 (D061, his words): "get Big Bob-omb on the Summit star without cheating ... a star does measure progress"; "i want over
  50% odds of summit star, we are after beating the whole fucking game ... real results, real hard work". Odds given: about 1
  percent this week (basis below); he wants work, not answers - report results first, failures in one line.
- Q4 (Terra-paid, opened 10-30) is outdated; every card since O50 ran under it as an instrument. A new protected question needs
  his ratification (none proposed that he accepted).

## Where the system stands (sources)

- **Distance to the bar:** 1 of 120 stars ('Behind Chain Chomp's Gate'); no second kind of star ever; no rung passed.
- **Learns from its own HUD, no teacher:** the closed-form actor-critic (scripts/one.py Writer, 11-07) on own coin and star
  counts, death cost 0: frozen copies +26 / +39 percent coins in lock-step (R473/R474), +18.5 in real time (R476). Pounds and
  stars unchanged (R472, R474). Coins flatten near 30 per body-h.
- **Stars:** without help about 1 per 100 body-h; Chomp releases about 3 per 50 body-h; after a release the star is ON SCREEN
  but bodies keep pounding the stump and take it 6-22 min later or never (R477).
- **One-shot star memory works as a sense:** the DINOv3 768-number patch that vanished when the HUD star count rose
  (scripts/star_key.py, one own star, kept in net.fast_star) finds the real star (scores 0.31-0.43 vs bar 0.24) once sightings
  must be steady (5 of 8 frames at one spot; R478: v1 fired on sparkles) and habituated (star emblems that never pay stop).
- **The hand-written reflex (rejected):** stick toward the sighting turned 12 of 15 finished releases into stars, median 86 s,
  13 stars / 435 body-h vs 2 / 160 without (R479-R482; Fisher P 0.001 on 10/10 vs 18/41). Rejected by the owner (not general).
- **Learning the walk failed twice:** reflex-learned weights with the reflex off took stars 11-13 min after release (R481);
  with the sense as an input of the learned layer and its critic (--star-sense, reflex as scaffold) three learners took 1 star in
  145 body-h and learned 'push down-right' in every screen cell (R484 VN). One star per learner-hour cannot teach a skill.

## Lessons (with numbers; read docs/FAILED.md 'Credit and learners' and 'Skills and goals' for the 11-07/08 entries)

- Rare pays only choose between skills; skills must come from dense own experience. Coins (every minute) were learned; stars
  (once an hour) never were.
- With -1 per death the learner learns caution (R466/R467); use --death-cost 0. An oracle pound pay doubles pounds (R468,
  quarantined): the learner works when the outcome is sensed; no own sense of the pound exists.
- Per-arm pound counts are trajectory noise (same weights 38 vs 13, R481). Real-time reads of releases need ~7 h (R483).

## Night 11-08/09 (done): selection and conditioned reinforcement, all null (details in FAILED.md 'Credit and learners')

- Evolution by own HUD stars too weak (R486, R490, R500: genomes cost skill). Own-star precursor phi (scripts/precursor.py,
  runs/lab/precursor-2026-11-08/v2) is real but values the act's result: planner R495, per-tick pay R497 (hacked), frontier R499
  all null; its sudden rises detect releases (18/18, precursor_jump.py).

## Day 11-09 (owner override D061): the climb

- Arrow-of-time sense (scripts/arrow.py) finds own stars (AUC 0.92) but not the release or a pound (R503 VN).
- Today's play never climbs: 204 course body-h of O72, max 1,382 after landing (q99.9 1,331), closest to the summit 3,874; the
  24 highest moments are all jumps on the Chomp's fence (scripts/high_sheet.py, climb_read.py; runs/lab/arrow-2026-11-09).
- Novelty frontier (--novelty-progress): rarity of the view steers the practice engine (R504 trace). O80: no effect; every arm
  saturates at ~1,600 200-unit cells, 10-40 new per 15 min after minute 45 - the frozen policy, not goal choice, is the cap.
- The trunk state, standardized by net.fast_mu/fast_sd, tells places apart across lives at AUC 0.92-0.93 (R505); a temporal
  InfoNCE embedding trained on top destroyed it (0.54). --novelty-space state uses it (R506 trace). The LLM-named place head is
  unreliable on BoB ('White slope' at median height 110, 'Title screen' in the course).
- --novelty-reward k pays the learner the rarity of its place (centred, habituating; R507 trace). O85-learn (learn vs
  write-shuffle vs learn+steer, 110 min) is the test that the policy learns to cross into new ground.
- --front-from / --novelty-from carry the exploration memory between runs (novelty.pt saved beside frontier.npz).

## How to run (what worked today)

- Every card: --frozen 1 (no gradient learner), --ev-pay 0 --write-progress 0 --death-cost 0; learners --write 1000
  --write-from <writer.pt> --ckpt <its net.pt>; merge with scripts/merge_write.py (pass --star-sense 1 if the stats have it).
- Real time: at most 24 bodies and two arms on the 4090s (R475); the PRO 5000 has late pads.
- Releases: post_read.py 'after_release'; climb: climb_read.py (after landing; load frames and the entry fall excluded).
- Lock-step can use all three GPUs; two cards of 3 x 32 bodies side by side run at ~92 ms per tick (limit 150).

## Weights

- Start network: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt (trained with Terra on 11-05; allowed by H7).
- Coin learner, merged three learners (13.25 M rows): runs/lab/O56-three/20261108-013218/merged (R474, R476).
- Star key: runs/lab/star-key/{start_star,merged_star}; reflex-learned (20.8 M rows) O64-three/20261108-132400/merged.

## Code (all tests pass: 394; test_adapter_sm64 close/lease is timing-flaky)

- scripts/one.py: Writer, StarSense (--star-reflex/--star-sense), Population (--genomes/--breed/--pop-dir), History
  (--star-window), Precursor (--precursor ...), Novelty (--novelty-progress/-reward/-space/-yoke/-from, --front-from).
- scripts/precursor.py, precursor_jump.py, arrow.py, place_fit.py: offline fits on own star windows.

## Still true

- Post funnel (11-06): near the post 7,452 lives -> on top 342 -> pound 105 -> release 11 -> star 5; P(pound | on top) 0.12.
- gamma 0.997 = 33-s horizon (ONE_GAMMA); imagination ignores presses (R449-R452); frozen-read noise ~30 percent at ~24 body-h.
