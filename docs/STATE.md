# State (core, 2026-11-07 06:00): own-play learning rewrote the trunk and destroyed the route (R453-R455); a frozen trunk keeps it (R456) but the heads unlearn the pound; my first B0 test was void (R457/R458); the clean rerun O41/O42 reads about 08:15

## Where the system stands (the truth, with sources)

- **Distance to the bar:** 1 of 120 stars ('Behind Chain Chomp's Gate'). Frozen weights, no LLM: 8 real-time stars in 946 body-h
  (R407 2, R410, R412 2, R424, R426, R430). Training with Terra: 9 in 1,187 body-h. No rung passed.
- **No second star** in 161.5 holder body-h; holders never above y 1,601 (summit 4,193).
- **No online run has ever made frozen play better** (R432). Tonight's measurements say why (below).

## Why the agent gets worse, not better, over time (11-06 night, 0 Codex, R448-R454)

- **It forgets on its own play (R453).** With a replay holding only its own recent play - the state every long run reaches once its
  1.8M-row FIFO replay turns over, about an hour - the learner lost the route within 10-20 min in both arms: course share of
  body-ticks 15.7% -> 0%, castle reach ~20 -> 2-4 per body-h. Earlier 15-min traces (R439) looked stable only because they
  resumed a 1.8M-row replay of older play.
- **It goes passive (R450, R453).** Its policy update pushes away from every decision that did worse than expected - mostly those
  before deaths (14-17 per body-h) - while progress pay is rare: control far-travel P(still) 0.13 -> 0.87, stick entropy
  1.65 -> 0.38. Success-only updates (--awr-pos 1) + an entropy floor (--ent-floor 1.2) keep entropy (1.81) but P(still) still
  rose to 0.40 (R453 VN): the planner, which reads the worse of its two imaginations, also prefers standing still.
- **It is myopic.** gamma 0.997 = 33-s horizon: a death 5 s away weighs -0.86, the lost restart 90 s away -0.07, a star minutes
  after a release ~0. ONE_GAMMA env var now sets it (default unchanged, untested).
- **A memory of past best lives does not save it (R454 PP in training, R455 VN frozen).** Half of each batch from O27-coach's
  kept-lives store kept bodies in the course during training, but frozen from power-on the learned networks reach the castle
  3.1 and 0.6 times per body-h against 19.6 for the start network (seed 9181): the training-time share was parked bodies.
- **Mechanism: the shared trunk is rewritten (R456 SP).** After 40 min its state for the same moments has cosine 0.69 with the
  start network's, weights 10% changed in norm, so every head reads a different representation. With the trunk frozen (heads only,
  same memory and settings) the frozen player keeps its route: castle 18.35 vs 20.02 per body-h, course 18.09 vs 19.26 (seed
  9191), where the trunk-learning arm fell to 3.05. The policy head already reads detached features; the trunk's drift comes from
  the value, goal, advice and event heads and the world-model terms. Fix for long runs: frozen or slow, anchored trunk.
- **But the heads unlearn the pound (R456).** 0 pound landings on the post vs 12, stake-top episodes 37 vs 60, ground pounds -35%,
  Z on held-out stake states 0.107 vs 0.132. Nothing it is paid for values the pound (own pay at a pound 0.31 vs 0.20 standing on
  the post; R432's audit), the Chomp punishes standing there, and its memory held 27 verified-step rows to imitate (0 in batches by
  the end). A stable learner with this signal reliably learns away from the act a star needs.
- **A self-made outcome sense trained on a few positives fires on the act anywhere, and paying it wrecks play (R457/R458 BR).**
  My B0 oracle arm kept the event head's provisional pay (0.3; only Terra takes it back, and Terra was off). Trained on the oracle's
  27 post landings, the head fired 2,169 times on pounds anywhere. Frozen, that network pounded everywhere (+35% in the course), sat
  in the dirt pit and reached the castle 5.9 vs 20.0 times per body-h. Any learned outcome sense needs negatives of the same act
  elsewhere, or no pay without a check.

## The imagination (R449, R451, R452)

- Root read: the agent never compares two press sequences from one moment, and its imagination ignored presses (one chunk ahead
  0.0885 error vs 0.0921 for 'nothing changes'; real presses best of 15 alternatives 32.5% on held-out stake states).
- **--cf (counterfactual contrast)**, the imagined future under the executed presses must beat futures under other presses: R449 PP
  (36.6/34.1/41.5% vs 29.3/32.5/36.6% at 0.3/0.9/1.5 s); no frozen gain from swapping only the imagination (R451 BR); **--opt**
  (read the better imagination) R452 VN. **--re** (practice in imagination) collapsed the policy to still in 6 min (R450).
- **Frozen-read noise:** same weights and seed: 1.25 vs 1.67 post-top lives per body-h (R451 vs R452); a ~26 body-h read cannot
  resolve under ~30% on that metric; keep frozen reads on the 4090s (PRO 5000: 6-7% late pads).

## Still true from the 11-06 deep diagnosis (runs/lab/deep-2026-11-06/findings.json)

- Post funnel: near the post 7,452 lives -> on top 342 -> pound 105 -> release 11 -> star 5. Near the post the agent hops in
  place with the stick neutral (practice runs Terra's 'A then Z, stick still' beside the post); on top 62% of decisions press
  nothing; the Chomp knocks Mario off the top within 0.2-0.4 s (contact sheets 11-06 night).
- No sense values the pound: own pay is the same for pounding the post and standing on it; event and reward heads memorised the
  few trained pounds. Holders replay the first star; Whomp's Fortress visits fall off the spawn lawn within 80 s.

## Next, in order (each a card; 0 Codex)

1. **B0 for the pound, clean (running, 0 Codex):** O41-oracle (05:50-07:21): two arms (seeds 771, 772) from the start network,
   trunk frozen, R456's settings, 90 min; a quarantined telemetry oracle (--oracle-pound 3.0, D004) pays and labels every pound
   landing on the post as a verified step, and nothing else pays pounds (--ev-pay 0 --win-ev 2). O42-read (about 07:22-08:15) reads
   both frozen at seed 9191 beside the start read (12 landings in 23.7 body-h) and O40's control (1). Never a parent.
   - Oracle network pounds 2x+ the start's: the sense is the blocker. Next: the agent's own outcome sense for lasting changes it
     causes (or Terra's checks distilled into it), with the oracle's curve as its target.
   - At or below the start's: even a perfect sense does not teach this learner the pound in 90 min. The learner or its exposure
     (68 s on the stake top per 40 min of 32 bodies) blocks; fix those first.
2. Long runs: frozen or slow, anchored trunk (distillation to its own past features on the memory), fast heads, success-only
   updates, entropy floor, optimizer-state fix (load_net drops Adam's state since the q/cf heads were added); reads every 30-60 min.
3. Myopia: ONE_GAMMA 0.999 on the same design (passivity and credit to stars).
- **Odds (calibrated):** several different stars from a long run started now: under 5%. The first precondition - a learner that
  does not destroy what it knows - is met by freezing the trunk (R456); nothing yet values the pound or reaches a 2nd star.

## Code and tools

- Start network: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt. Flags added 11-06 night: --cf, --cf-hard, --re, --opt,
  --awr-pos, --ent-floor, --train-only; ONE_GAMMA. scripts/imag_read.py reads imagination faithfulness on the deep-diagnosis
  collections (valid only for nets whose trunk equals the start network's). Tests (156) run inside cards (the guard blocks pytest).
- The owner's direction (11-05, 11-06): learn to play any game from own experience, better over time; Terra teaches in training
  only (H7) and calls must fall; one system learning together; simple beats complex; after one star the same system gets another.
