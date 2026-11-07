# State (core, 2026-11-07 02:00): learning from its own play rewrites the agent's trunk and destroys its route in 40 min, memory or not (R453-R455); O38 tests a frozen trunk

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
- **Mechanism: the shared trunk is rewritten.** After 40 min its state for the same moments has cosine 0.69 with the start
  network's (difference larger than the state), weights 10% changed in norm (policy 10%, imagination 23%), so every head reads a
  different representation. **O38-trunk** (same learner, trunk frozen, then a frozen read beside the start network, seed 9191,
  read ~03:35) tests it. If the route survives, the fix is a slow, anchored trunk with fast heads (distillation to its own past
  features plus the memory). Note: since the q and cf heads were added, load_net drops the start checkpoint's optimizer state
  (missing keys), so recent live runs began with a fresh Adam - fix when building the anchored trunk.

## The imagination (R449, R451, R452)

- Root read: the agent never compares two press sequences from one moment, and its imagination ignored presses (one chunk ahead
  0.0885 error vs 0.0921 for 'nothing changes'; real presses best of 15 alternatives 32.5% on held-out stake states).
- **--cf (counterfactual contrast):** from one moment, the future imagined under the executed presses must match the real next
  frame's own embedding better than futures under other presses (--cf-hard: same stick, other A/B/Z). R449 PP: 36.6/34.1/41.5% vs
  29.3/32.5/36.6% at 0.3/0.9/1.5 s (modest). No frozen gameplay gain from swapping only the imagination (R451 BR: PRO 5000 late
  pads; the plain refit even hurt). **--opt** (read the better imagination): no detectable gain (R452 VN).
- **--re (practice in imagination, the learner re-runs the planner's search on replay moments):** collapsed the policy to still in
  6 min (R450) - distilling a pessimistic planner self-reinforces. Off until redesigned (mean of twins, broad proposals, anchor).
- **Frozen-read noise:** same weights, same seed: 1.25 vs 1.67 post-top lives per body-h (R451 vs R452). A ~26 body-h read cannot
  resolve under ~30% on that metric; keep frozen reads on the 4090s (PRO 5000: 6-7% late pads).

## Still true from the 11-06 deep diagnosis (runs/lab/deep-2026-11-06/findings.json)

- Post funnel: near the post 7,452 lives -> on top 342 -> pound 105 -> release 11 -> star 5. Near the post the agent hops in
  place with the stick neutral (practice runs Terra's 'A then Z, stick still' beside the post); on top 62% of decisions press
  nothing; the Chomp knocks Mario off the top within 0.2-0.4 s (contact sheets 11-06 night).
- No sense values the pound: own pay is the same for pounding the post and standing on it; event and reward heads memorised the
  few trained pounds. Holders replay the first star; Whomp's Fortress visits fall off the spawn lawn within 80 s.

## Next, in order (each a card; 0 Codex)

1. O38-trunk verdict. If a frozen trunk keeps the route: an anchored trunk (slow learning rate, distillation to its own past
   features on the memory) with fast heads, success-only updates and the entropy floor; then a learning-curve run with frozen
   reads every 30-60 min - the first test of "better with its own experience". If not, the heads drift too: anchor them as well.
2. Myopia: ONE_GAMMA 0.999 on the same design (passivity and credit to stars).
3. An act sense: presses whose imagined effect lasts after the body settles (the post sinking) - needs a press-faithful
   imagination first (R449 is a start; the 11-06 night check of lasting effects on the stake was flat).
- **Odds (calibrated):** several different stars from a long run started now: under 5%. The precondition - a learner that does
  not destroy what it knows on its own play - is what tonight's cards address; nothing yet values the pound or reaches a 2nd star.

## Code and tools

- Start network: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt. Flags added 11-06 night: --cf, --cf-hard, --re, --opt,
  --awr-pos, --ent-floor, --train-only; ONE_GAMMA. scripts/imag_read.py reads imagination faithfulness on the deep-diagnosis
  collections (valid only for nets whose trunk equals the start network's). Tests (156) run inside cards (the guard blocks pytest).
- The owner's direction (11-05, 11-06): learn to play any game from own experience, better over time; Terra teaches in training
  only (H7) and calls must fall; one system learning together; simple beats complex; after one star the same system gets another.
