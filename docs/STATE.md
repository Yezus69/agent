# State (2026-10-05 morning CDT)

Goal and rules: AGENTS.md. History by tag: `pre-replay-2026-10-03` (one network + PPO), `pre-one-2026-10-03` (chains, judges,
programs), older `pre-coins-2026-09-29`, `pre-trim-2026-09-28`, `pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`.
Branch `review` is the system described here.
Stars taken by the general architecture so far: 0. Since run n1 (2026-10-05) the agent goes from power-on through the castle,
the painting and the star select into Bob-omb Battlefield and to the Chain Chomp by itself, about five minutes after each
game over, with no telemetry in the loop; before that night the count of course entries was 1. The bar (the same code takes
all 120 stars given enough compute) is NOT met: it has not pounded the Chain Chomp's post once.

## Owner's ruling (2026-10-04 night)
Priors are allowed and must be used: System 2's general intelligence drives play, reliably, with its full output flowing into
weights; pixels in, controls out; no telemetry, savestates or demonstrations. This overrides the earlier "System 2 gives
proposals, never reward". The day before this ruling the reward that drove play was deleted, a planner was built whose model
failed its gate, and nothing trained; do not repeat that: a playing agent measured on castle / course / star exists at every
step, and the signal that drives play is never removed before its replacement plays better.

## How System 2 is used now (branch `review`, 76 CPU tests)
Every env is reviewed in windows of at most 120 s (40-48 key frames in time order, gpt-6.1-sol medium, about 65 s a call,
4 calls in flight; a finished window waits for a free call). Per key frame System 2 returns the place, `togo` (seconds a
competent player still needs for the next objective), a state, and the pad it would press: stick (8 directions, none, or
unknown), tilt (full or half) and buttons.
- Reward: Phi (MLP on the frozen CLS) is trained on within-review pair differences of togo plus a tenth of the absolute
  error; the progress stream pays the decrease of Phi between consecutive ticks (zero across a process start and at a star
  tick; a death costs the time it loses), from a copy of Phi refreshed every 120 s once 480 labels exist. System 2 arm:
  stars + 0.3 novelty + progress. Stars-only arm: stars.
- Advice: the advised pads are a permanent label column; a head on the frozen CLS is trained on every label ever, buttons
  weighted by the square root of their inverse frequency, and on every tick the System 2 arm's half of the actor batch gets
  the cross-entropy between a frozen copy of that head and the actor's next-pad distribution (belief detached). Measured
  offline on held-out reviews: stick exact 62%, within 45 degrees 81% (System 2 against itself 75% / 92%), START 0.99
  against 0.0006, Z 0.23 against 0.004 (plain weights: Z never predicted). Before 2026-10-05 13:00 the pads lived in the
  34-minute replay ring: 4,324 labels in it, none with Z, out of 99,000 produced.
- Acting: decision blocks of 8 ticks; in half of them one pad picked by the critics among 16 is held, in the other half the
  actor plays a fresh sample of its own every tick (`--direct`).
- Closer reviews: when a review's lowest togo is in the lowest tenth of the last 20,000 labels, System 2 also gets the 12 s
  of the replay ring around that frame at 0.3 s spacing (up to half of the free calls).
- A life boundary is a process start only (the HUD reader's lives count flickers inside the course).
Measured on stored own play before building (probes with contact sheets):
- The 0-100 progress used until 2026-10-04 is not comparable between reviews (painting room 3-7 in one review, 27-35 in
  others). Seconds-to-go has the right order inside every review and the same differences between reviews, with a free
  offset per review of about 20 s.
- The advised pad is right wherever it can be checked by eye: pause menu -> START, text box -> A, look-around view -> A,
  under water -> stick back + A, door in view -> toward it, airborne beside the post -> Z. Two independent calls on the same
  frames agree on the stick exactly in ~75% and within 45 degrees in ~92%.
Reviews of the code: Astra four times (build: two stop/resume defects fixed; night changes: the lock-step one-tick pad delay
named, known, left; closer reviews: ship); Astra and Sol attacked the design before the build (advice on the key frame's
tick only, `unknown`, direct decisions: all taken).

## Run n1 (started 2026-10-04 23:43; `runs/n1/launch.sh`, `report.py`, `look.py`; stop with `touch runs/n1/STOP`)
24 lock-step envs from the 2026-10-03 network (critic heads and Phi new, old progress labels dropped), `--pick 16 --commit 8
--direct 0.5 --review --s2`; 16 envs on the System 2 arm and 8 on stars only until 02:50, then 22 and 2.
From the evaluation traces (never used in training), time moving inside the course, System 2 arm: hour 1 0.4%, hour 2 50%,
hour 3 65%, hours 7-10 62-69%; stars-only arm 0% for six hours (then it follows by imitating the shared replay); the six
envs switched to the System 2 arm at 02:50 went from 0% to 57% within an hour. Baseline, same network without System 2
(g0): 0.25% in the course. Course entries per hour 136-169. Real deaths about 45 an hour.
What the run showed and what was changed for it, in order: all envs end a window on the same tick (windows queue); Phi put
the course above the painting room (weak absolute anchor); 958 false deaths an hour cut the windows to seconds (boundary =
process start); after a game over the file-select cursor overshot for minutes, 27% of the frames (per-tick own blocks and
half tilt: 1%); four hours at the Chain Chomp's post without a pound (closer reviews, from 09:32); the advised pads
expired with the replay ring and the rare ones (Z above the post: 22 labels in 13 hours) never reached the actor (the advice
head, from 12:57).
There is no save file before the first star, so every restart of the run puts Mario back outside the castle.
Open at the time of writing: the ground pound of the post. System 2's plan (in its own `next` text) is the star behind the
Chain Chomp's gate, not King Bob-omb; its togo is lowest (9-20 s) at the post and Mario is hit there again and again.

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
6. Memory and perception: 80-tick training windows, PCA fitted once, no trainable pixel path. The advice term must not
   train the belief at weight 1: eight minutes of it took the GRU from 0 to 14% saturated units and the actor from 6% to 46%
   dormant units (run n1, 12:45; rolled back).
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
