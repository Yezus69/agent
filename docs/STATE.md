# State (2026-10-04 night CDT)

Goal and rules: AGENTS.md. History by tag: `pre-replay-2026-10-03` (one network + PPO), `pre-one-2026-10-03` (chains, judges,
programs), older `pre-coins-2026-09-29`, `pre-trim-2026-09-28`, `pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`.
Branch `review` is the system described here.
Stars taken by the general architecture so far: 0. Course entries without telemetry in the loop: 1 (2026-10-04, collector run
g0, env 17: the network trained on System 2's reward walked to the Bob-omb painting and played 196 s in the course; kept in
runs/k1/first_course). The bar (the same code takes all 120 stars given enough compute) is NOT met.

## Owner's ruling (2026-10-04 night)
Priors are allowed and must be used: System 2's general intelligence drives play, reliably, with its full output flowing into
weights; pixels in, controls out; no telemetry, savestates or demonstrations. This overrides the earlier "System 2 gives
proposals, never reward". The day before this ruling the reward that drove play was deleted, a planner was built whose model
failed its gate, and nothing trained; do not repeat that: a playing agent measured on castle / course / star exists at every
step, and the signal that drives play is never removed before its replacement plays better.

## How System 2 is used now (commits 569409e, 78a7fa3, 2b34bf0, cf2839b; 77 CPU tests)
Every life is reviewed in windows of at most 120 s (40-48 key frames in time order, gpt-6.1-sol medium, about 50 s a call,
4 calls in flight; a finished window waits for a free call). Per key frame System 2 returns the place, `togo` (seconds a
competent player still needs for the next objective), a state, and the pad it would press: stick (8 directions, none, or
unknown) and buttons.
- Reward: Phi (MLP on the frozen CLS) is trained only on within-review pair differences of togo; the progress stream pays
  the decrease of Phi between consecutive ticks (zero across a process start and at a star tick; a death costs the time it
  loses), from a copy of Phi refreshed every 120 s once 480 labels exist. Explore arm: stars + 0.3 novelty + progress,
  16 held pads scored by the critics. Exploit arm: stars only.
- Advice: the advised pad labels its key frame's tick in the replay; the explore half of the actor gets -log pi(advised pad)
  there (per factor, the stick skipped when unknown). Half of the picked decisions play the actor's own sample (`--direct`).
Measured on stored own play before building (probes with contact sheets):
- The 0-100 progress used until now is not comparable between reviews (painting room 3-7 in one review, 27-35 in others;
  course start below the lobby). Seconds-to-go has the right order inside every review and the same differences between
  reviews (grounds -> lobby ~13 s, lobby -> painting room 10-25 s, room -> course 17-25 s) with a free offset per review.
- The advised pad is right wherever it can be checked by eye: pause menu -> START, text box -> A, look-around view -> A,
  under water -> stick back + A, door in view -> toward it, camera facing away -> stick down. Two independent calls on the
  same frames agree on the stick exactly in ~75% and within 45 degrees in ~92%; `unknown` is used in 0-6 of 40 frames.
- The old one-sentence `next` advice was right in every review and was never used; the agent sat in pause menus, the
  look-around view and text boxes for minutes.
Review of the build (Astra): no error in reward sign, label tick, factor or actor half; two stop/resume defects fixed.
Not verified: that the actor follows the advice in the real game, and any gain in play. Run n1 measures both.

## Run n1 (started 2026-10-04 23:43, 720 minutes; `runs/n1/launch.sh`, hourly table `runs/n1/watch.py`, sheets `look.py`)
24 lock-step envs, 8 on stars only and 16 on the System 2 arm, from yesterday's 110-minute network (critic heads and Phi new,
the 20,263 old progress labels dropped: wrong scale and direction for the new target), `--pick 16 --commit 8 --review --s2`.
Baseline, same network without System 2 (g0, 45 minutes): 23% of play time inside the castle, 0.25% in the course, one
course entry in 1,416 env-minutes. Stop rule: at 3 hours, if the System 2 arm is not above that baseline in castle time or
its entropy stays under 0.5, stop and look at sheets before anything else. No new mechanism while it runs; if it stalls in
one place, the first thing to change is what System 2 is asked, not the learner.

## What still caps the code
1. Phi and the advice see one frame (CLS) or the 80-tick belief, not the objective: with more than one star the same view
   needs different actions. Both need the star ledger / chosen objective as input (Astra and Sol, same point).
2. Nothing returns practice to the frontier after a death except the 10 s horizons of the progress and novelty streams.
3. The model-based planner (slice 2, branch `worktree-agent-a814aa418c6c102fa`, not merged) failed its model gate; in the
   follow-up M1 the residual-CLS arm passed the 90-minute checks (k=16 margin 0.0248) before M1 was stopped. A lead, not a
   result; the branch stays until the owner decides.
4. The star sensor: without `--s2` the student reader pays directly and invents stars; it cannot read 100+; its calibration
   frames came from hand-made save files (owner's decision pending).
5. System 2 runs on a weekly API meter (about 2% of the week per 465 reviews; n1 will use roughly 15-20%).
6. Memory and perception: 80-tick training windows, PCA fitted once, no trainable pixel path; the actor's advice loss does
   not reach the eye or the GRU (the belief is detached there, as for the AWR term).
7. Nothing stops the agent from erasing its own save in the file menu; the signed ledger would charge it.

## Kept facts (numbers in git history)
- Slice 1 (accumulation): one permanent save per env, no wipes or timed relaunch, full stop/resume with durable frames,
  star-only signed ledger with teacher-confirmed claims; verified live.
- x3 real v2 (2026-10-03): System 2's reward alone entered the castle before a death in 263 of 1,401 episodes against 5 of
  1,164 with shuffled labels. AWR alone (x3 v1) had no effect on play; held-pad critics + pick did.
- At 10 Hz a per-tick Q cannot rank single pads; multi-tick sequences can. Adam follows a 1e-3 systematic score error to
  collapse; the +-20 critic support decodes with noise 0.1-0.5 (now +-9: 1.6e-4).
- Theses: Dohare ch. 7 (plasticity loss under default Adam); Vasan (a sparse goal needs ~10 hits per 20K steps).

## Kept data (runs/ is gitignored)
runs/k1/hud (reader_v8.pt and calibration sets); runs/k1/first_course (the first course entry: frames and trace);
runs/x3/real (yesterday's network, old labels, reviews.jsonl); runs/g0 (episodes and traces of the baseline; ring deleted);
runs/look (contact sheets); runs/n1 (the live run, about 14 GB of frames).
