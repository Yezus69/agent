# State (core, 2026-11-08 22:15): evolution chain (O67-O68) gave weak genomes; a precursor sense learned from own star windows steers the planner next (O73), pending its held-out reads

## The owner's binding direction (11-07 / 11-08, his words in the transcript)

- No LLM, no judge, no teacher, no cheating (H1-H7): "figure out how to make our agent improve without the help of a judge or
  teacher". Coins are not progress: "a star does". He wants several stars and a breakthrough, not essays or idle compute.
- "Same code will have to get all stars and beat the game sm64. It will have to play bloodborne and beat it." So no
  hand-written behaviour for one kind of goal. "No game change, sm64 is the game you need to figure out."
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
- Gradient learning on shared weights forgot (R453-R458); the closed-form fast layer does not forget but needs frequent pays.
- With -1 per death the learner learns caution (R466/R467); use --death-cost 0. An oracle pound pay doubles pounds (R468,
  quarantined): the learner works when the outcome is sensed; no own sense of the pound exists.
- The agent's own vision sees the Chomp's release (position-matched AUC 0.99, 3 lives) but a raw same-place token distance does
  not fire on it; whole-frame goal embeddings and the planner's reach head do not find the star (R477, analysis files below).
- Per-arm pound counts are trajectory noise (same weights 38 vs 13, R481). Real-time reads of releases need ~7 h (R483).

## Running (11-08 night): selection, then conditioned reinforcement (owner: "the core deep truth" of life without a teacher)

- Evolution (3e9009ad): per-body genomes copied only by own HUD stars; O67 R486 PP: copies follow the rule, but genomes move
  press rates only 1.2-1.5x the clones' spread (falsifier line 1.5x), too weak for ~15 stars a night. Populations kept in
  runs/lab/evolve-2026-11-08 (O68 running to ~23:10; O69-O72 cards committed, not run if O73 goes).
- Precursor (conditioned reinforcement): each own star saves 10-20 game-min of the star-taker's trunk states (--star-window);
  scripts/precursor.py fits a ridge sense phi = how soon a star follows (label exp(-dt/tau)) and reads it leave-one-star-out.
  3 windows (22:06): AUC last minute vs other bodies 0.99-1.0, Spearman with nearness 0.69-0.93 inside new star lives.
- Uses: the planner adds each candidate's imagined 3-s rise of phi, centred and in units of its own spread (--precursor-plan,
  R488/R489); the learner can be paid its rise (--precursor-pay; a critic cancels it as it learns, R487). Imagination ignores
  presses, so the planner term steers the stick only. O73-learn (plan vs shuffled-phi control, frozen; paid learner vs plain)
  launches at the O68 boundary only if the pre-set reads pass on all O68 windows (touch the HOLD file first).

## How to run (what worked today)

- Every card: --frozen 1 (no gradient learner), --ev-pay 0 --write-progress 0 --death-cost 0; learners --write 1000
  --write-from <writer.pt> --ckpt <its net.pt>; merge with scripts/merge_write.py (pass --star-sense 1 if the stats have it).
- Real time: at most 24 bodies and two arms on the 4090s (R475); the PRO 5000 has late pads.
- Releases and release-to-star: post_read.py 'after_release'; star events carry 'at' (the touch tick; processed ~40 s later).
- Full frames for contact sheets only with --archive-size 0 (default archives are 96x72).
- Analysis code, outputs and contact sheets of 11-08: runs/lab/star-key/analysis (tally.py counts stars per release across
  cards; releases.py there has a WRONG release detector - use post_read). Results R466-R485 in lab/results.jsonl.

## Weights

- Start network: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt (trained with Terra on 11-05; allowed by H7).
- Coin learner, merged three learners (13.25 M rows): runs/lab/O56-three/20261108-013218/merged (R474, R476).
- With the star key: runs/lab/star-key/{start_star,merged_star}; reflex-learned merged 20.8 M rows: runs/lab/O64-three/
  20261108-132400/merged; sense-input merged 26.0 M rows (failed): runs/lab/O65-sense/20261108-163207/merged (needs
  --star-sense 1 to play).

## Code (all tests pass: 394; test_adapter_sm64 close/lease is timing-flaky)

- scripts/one.py: Writer (closed-form actor-critic; pad_stats pads old stats for new inputs), StarSense (key, steadiness,
  habituation, features), flags --star-reflex / --star-sense / --sense-scale / --star-q / --star-hold (all off by default);
  Population (genomes, births, shared directory; --genomes / --breed / --breed-shuffle / --pop-dir / --pop-from).
  couch/agent/one.py: net buffers fast_w, fast_w2, fast_w3, fast_star, fast_gv/gu/gq (a genome); act(h, e, s, g); gene_out.
- scripts/star_key.py: writes the vanished patch of a run's star events into a copy of a net.

## Still true

- Post funnel (11-06): near the post 7,452 lives -> on top 342 -> pound 105 -> release 11 -> star 5; P(pound | on top) 0.12.
- gamma 0.997 = 33-s horizon (ONE_GAMMA); imagination ignores presses (R449-R452); frozen-read noise ~30 percent at ~24 body-h.
