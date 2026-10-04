# State (2026-10-04 early morning CDT)

Goal and rules: AGENTS.md. History by tag: `pre-replay-2026-10-03` (one network + PPO), `pre-one-2026-10-03` (chains, judges,
programs), older `pre-coins-2026-09-29`, `pre-trim-2026-09-28`, `pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`.
Branch `fusion` (9c0f573) holds the Director/Clerk harness the owner rejected; branch `review` is the system described here.
Stars taken by the general architecture so far: 0. Course entries without telemetry in the loop: 0. Castle entries without a
death on System 2's reward alone: 263 of 1,401 episodes (x3 real v2) against 5 of 1,164 with shuffled labels.
Owner (2026-10-04): this code will not take all 120 stars at any compute. Agreed; the ceilings and the core problems are in the next section.

## Next session (owner, 2026-10-04): make the code satisfy the bar
Mandate, in his words: "research and complete the system where the same code takes all 120 stars given infinite compute ... the code
as it stands will not take all 120 stars at any amount of compute ... solve the core problems that will enable same code getting all
120 stars given enough compute." This is the Bitter Lesson as a test: only learning and search improve with compute; every hand-built
piece is a ceiling. Test for any piece: with 100 times more compute, does it get better by itself, or does it stay as written?
Do not open with a new mechanism. Do not re-test what "Verified" lists. When Astra and Sol both disagree with Fable, their position
is the default (Fable overrode them twice on 2026-10-03/04 for a faster short-term gain; the owner called it out).
Ceilings in the code today (file:line from a full read on 2026-10-04):
- The game save is deleted at every new game and every stall restart, so stars never accumulate (scripts/play.py --wipe 1,
  --episode-ticks 9000; couch/adapter/fleet.py:174-177, 243; couch/agent/play.py:186-188). Only the first 15 minutes of the game exist.
- Every run starts from a random network; no network has trained longer than 110 minutes; launch scripts never pass `--policy`.
- 99% of the reward the agent receives is the reviewer progress difference (kappa 1.0, learn.py:38-40, 56): not objective-preserving,
  so the agent is capped by System 2. Phi reads one frame (policy.py:45); nothing tells Phi or the controller which objective is
  pursued (context in task mode is zeros, policy.py:80-81, play.py:83).
- Decisions every 8 ticks from 16 one-step candidates, half from a prior frozen at initialisation (play.py:176-181,
  policy.py:56, 101-115). The world model is trained (learn.py:203-220) and never used to choose.
- Stall restart after 120 s without a 0.02 rise of Phi (play.py:90-100); death window of fixed length (replay.py:62-71); key-frame
  rule, 480-label rule, novelty cells at a fixed tau: thresholds that stay as written.
- Memory: the belief is trained on 80-tick windows (learn.py:55, 60); the replay keeps 50 minutes per env (--cap 30000).
- System 2 runs on a weekly API meter (2 points per 110 minutes), so it does not scale with our compute; its place, events and next
  advice are discarded; SM64 counters are hard-coded (policy.py:7, reward.py, hud.py).
- Waste and bugs: half of every batch trains goal and explore contexts that are never played (learn.py:80-90); the actor advantage is
  per tick while the critics value 8-tick holds (learn.py:156-187); hot sampling follows "has coins" (replay.py:80); the System 2
  budget guard runs only on every 500th call (s2.py:140); a restarted game skips the random start and is cut at the next boundary.
Core problems to solve (problems, not designs):
1. Accumulation: a persistent game save; one network that resumes and trains continuously; long runs.
2. The objective is the game reward (stars). Any System 2 signal must preserve it and be optional: thinker off must still learn.
3. Search: choose every tick by search with the learned model, with a budget that is a compute knob.
4. Exploration that reaches the whole game from natural resets only: how practice gets to the frontier. This is the research core.
5. Memory over minutes (red coins, races, 100 coins).
6. Compute leverage: updates per second, model size, fleet throughput, a System 2 that scales with our GPUs.
Proposed meaning of done (Fable; the owner may change it): a written argument, piece by piece, that nothing hand-built caps the path
from compute to stars; a measured slope on the fixed ladder (door, castle, course, first star) where more compute goes further; a
thinker-off run that still learns.

## What the owner asked (2026-10-03) and what the night measured
1. "The 6-second clip test could be flawed; LLMs are smart given enough context and a clear goal." He was right. The probes that made
   me write "the dense signal cannot come from System 2" showed it one frame or 6 frames at low effort.
2. "Extremely strong RL that hill-climbs fast on any task." It was not. Given a perfect dense reward the learner plateaued; two causes
   were measured and fixed, the learner is still slow (below).
3. Three Sutton-lab theses (Dohare; Hernandez-Garcia; Vasan) and the Bitter Lesson. Used: Vasan's rule that a sparse goal is learnable
   only when the current policy already hits it (about 10 hits per 20k steps), so far goals need nearer targets; never weight-decay
   LayerNorm gains or biases (done); plasticity diagnostics logged (dormant units, GRU saturation, stable rank, LayerNorm gain);
   Adam betas (0.99, 0.99) and continual backprop wait until those diagnostics show a loss. Bitter Lesson reading: System 2 enters
   only as labels on the agent's own experience that learning consumes; search and learning do the rest.

## System 2: reviews whole episodes; its judgment is trained into a network (`couch/agent/review.py`, s2.py)
Measured on 36 recorded own episodes (13 min each, telemetry for scoring only), one call = one episode as 40-48 key frames in time
order (chosen by DINOv3 CLS change, at least 2 s apart, index and time on each), the brief in front; the answer gives for every frame
a place, a progress 0-100 toward the next objective, a state, plus events. Spearman with minus distance to the castle door / AUC of
castle interior vs grounds:
- one frame per call (luna): -0.11 / 0.49. Whole episode in order: luna 0.34 / 0.76; gpt-6.1-sol 0.67 pooled, 0.79 within an
  episode / 0.84, 22 of 28 castle entries reported, none invented; gpt-6-astra (6 episodes) 0.71 / 0.98.
- the same frames in shuffled order (luna): -0.01 / 0.50. The story across time carries the signal, not the number of frames.
- an MLP 768-256-1 on a single frame's DINOv3 CLS fitted on the labels of 24 episodes, scored on all 10,126 frames of 12 held-out
  episodes: luna labels 0.59, sol labels 0.72 (monotone over distance deciles), shuffled labels -0.08, true labels 0.95. The tree's
  own trainer reproduces 0.71 (-0.08 with labels permuted within each call).
- seen on the sheets: scores partly pay for the castle being in view; drowning scores 0 and the respawn at the door 10-12; the scale
  is compressed (inside the castle is about 20 of 100). 270 calls cost under one point of the Codex week; 30-50 s per call.
Built: at each new game the finished episode goes to gpt-6.1-sol (medium effort, at most 4 in flight, never blocking play); the
per-frame progress labels are a training set (saved with the checkpoint; one call in ten held out); a progress network Phi (MLP on the
stored CLS, in the checkpoint) is trained on them by MSE plus ranking within a call; a snapshot of Phi (copied every 2 min) pays
Phi(t+1) - Phi(t) into its own reward stream `prog` (discount 0.99). Nothing is paid across a new game, a star tick or a death
(replay column `dead` on ticks [t-70, t+30] around a HUD death detection; the first dead tick pays -Phi), nor below 480 labels.
Nothing System 2 wrote is read at run time; reviews.jsonl is an audit log. Control: `--shuffle-review` permutes a call's labels
across its frames. Astra, Sol and Fable reached this design independently (blind round). Open disagreement: Astra and Sol prefer
potential shaping (gamma * Phi' - Phi); `kappa` on the Learner selects it; both predict the first live failure is camping with the
castle in view (detect: Phi from a frozen snapshot rises while the telemetry door distance does not).

## System 1 (`couch/agent`: policy.py, replay.py, learn.py, novelty.py, reward.py, play.py)
One network, never reset: frozen DINOv3 patches -> fixed PCA-64 tokens -> conv eye -> GRU-512 belief; actor; twin two-hot critics with
four reward streams: task (the game's own counters, 0.9997), goal (-0.01 per tick until arrival at a hindsight goal, 0.9995), explore
(novelty, 0.99), prog (Phi differences, 0.99); world-model head. Replay ring of all own experience, learner thread on the second GPU
(24 envs: 410-510 env-ticks/s, 6.5-7 updates/s of 32 x 80 ticks). Mode weights over the streams: task mode (1, 0, 0.3, 1).
Acting while learning: the best of 16 candidate pads by the held-pad critics, held 8 ticks; a game restarts when the env's best
progress has not risen for 120 s (`--stall`).
The oracle bench (branch `diag-oracle` in worktree .claude/worktrees/agent-a926f4475d61d45c2, NEVER merged, never a result):
`--oracle` pays Phi(t+1) - Phi(t) from telemetry (1 at the castle door, 2 at the Bob-omb painting, 3 at the summit; -Phi on dying).
It measures the learner alone; run it before blaming System 2. Episode-end Phi and castle-entry share per 10 minutes:
- h1, the learner as it was (6 task-mode envs; my launch left the other 18 in explore mode, `--task-envs` defaults to envs // 4):
  0.40 / 0.33 / 0.42 per half hour, castle 21% / 0% / 12%; deaths fell 0.67 -> 0.06. A plateau far from the door (a 15 s run).
  Measured on its films: reward intact; critic knows progress (V vs Phi -0.78); the actor target (Q of a pad minus the mean over 16
  candidates) has Spearman 0.02-0.04 with realised progress, candidate spread 0.0004 vs 0.028 for 30-tick progress; a GAE advantage
  of the logged pad has Spearman 0.25. At 10 Hz one tick of one pad is too small for a per-tick Q to rank.
- h2, actor = advantage-weighted regression on the logged pad with a GAE(0.95) advantage per stream, shifted one tick (the fleet
  executes a pad one tick late), 0.2 prior mixing while learning, all 24 envs task mode: 0.34, 0.53, 0.63, 0.64, 0.62; castle 17%,
  38%, 33%, 39%, 33%. Better, then flat: with discount 0.9997 the sum of progress differences telescopes to "where I end up minus
  where I am" and the advantage of climbing cancels (task Q drifted to -0.10).
- h3, the same with the progress reward on a 0.99 discount: episode-end Phi 0.26, 0.32, 0.59, 0.74, 0.63, 0.89, 1.02, 1.11 per
  10 minutes; castle entry 8% -> 57-67%, a course entry in 3-10% of late episodes; task Q stays near 0. BUT only 3.8% of episodes
  enter the castle before any death (0.78 deaths per episode): the rise is drowning, the respawn at the door and a learned walk
  inside. The best Phi in the first 60 s of an episode did not improve (0.32, 0.36, 0.36, 0.36 per 20 minutes; a straight run to
  the door takes 15 s). One attempt at that run per 9000-tick episode, then 40-50% of all ticks in the moat: about 213 attempts
  in 80 minutes. The learner is still NOT a fast hill-climber, and its practice is in the wrong place.
- h4 (04:03-05:43): `--stall 120`: an env whose best progress has not risen by 0.02 for 120 s starts a new game at once (the
  fleet boots the new game in the background and swaps it in). About 600 episodes in 50 minutes and no gain: best Phi by tick 100 / 200 / 300 stayed
  0.16-0.19 / 0.22-0.25 / 0.27-0.29, median ticks to Phi 0.3 stayed 380-490 (a directed run needs about 50), door before a
  death about 1%; the same flat numbers hold for h3 and for x3 real. The actor was not learning which stick direction pays
  (corr(log pi, advantage) 0.01-0.02 in every run). More attempts were not the missing piece.
- h5 (05:23-06:10): search at decision time. Every critic head scores the logged pad HELD for 8 ticks (C-step return plus a
  bootstrap that evaluates the acting rule), and acting plays the best of 16 candidates (half actor, half fresh prior) for 8
  ticks (`--pick 16 --commit 8`); the actor distils the picks. A stream that has never paid is gated out of the sums (its
  normalised critic noise had the same weight as the paying stream; this hit x3 real). Per 10 minutes: median ticks to Phi 0.3
  240, 48, 54, 43, 40; best Phi by tick 100: 0.22, 0.44, 0.45, 0.52, 0.55; by tick 300: 0.36, 0.53, 0.55, 0.58, 0.61; door
  before a death 0%, 1%, 4%, 1%, 12%; actor entropy 2.8 -> 1.66. The directed run is learned within 10-20 minutes. What is
  left on the bench is the moat: the Euclidean oracle pulls straight into the water beside the bridge (swim share 0.3-0.4).
  Decisions come every 0.8 s; a commit length chosen per option is the general form and is not built.
Kept from before: goal-following gate G-GOAL not passed (0.36 vs 0.22 with an 8-tick commit; goals stay off); a death (HUD lives
down by one) ends the task return; the HUD reader gave one false death in a dialog box (h1).
Tests: 59 CPU tests incl. two toy learning tests (task 0.77; goal 0.54 vs 0.14 shuffled).

## Verified (do not re-test unless the named files changed since the commit)
- Learner climbs a perfect dense reward (oracle bench h5, diag-oracle 2ff7f83 = review b46e615 + oracle): directed run in 10-20
  minutes, door before a death 23% by minute 50-60. Depends on couch/agent/learn.py, policy.py, play.py, replay.py.
- System 2's whole-episode review carries progress (probe: sol 0.67, distilled 0.72 held-out) and drives play (x3 real v2 vs shuf at
  review b46e615: 263 of 1,401 vs 5 of 1,164 castle entries before a death). Depends on couch/agent/review.py and the above.
- Saved network to continue from: runs/x3/real/policy.pt + novelty.pt (110 minutes of training, 18,088 labels); load with
  `--policy` and `--novelty`. No network in this architecture has trained longer; the launch scripts do not resume yet.

## Open
1. x3 real (02:03-04:03, the first live run of the review loop, 24 task-mode envs, no stall restart): mechanically sound (302
   reviews, 0 failed, 11,900 labels, held-out pair accuracy 0.81, 2 points of the Codex week) and NO effect on play: true
   episode-end progress flat near 0.2, castle entry in 7.4% of episodes (0.9% before a death), no course entry. Looked at: a fast
   approach in the first 40 s, a fall into the moat beside the bridge, 14 minutes of swimming with Phi 0.00-0.16. The shuffled arm
   was not run: while the learner cannot climb even the oracle from the start, the control cannot inform. Rerun real vs shuffled
   (`runs/x3/launch.sh real|shuf <minutes>`, now with `--stall 120`) once the bench shows castle entries before a death.
2. x3 real v2 (06:11-08:00, 110 min; the review loop with `--pick 16 --commit 8 --stall 120` and the empty-stream gate; System
   2's Phi is the only progress signal, telemetry scores only): castle entered BEFORE any death in 0%, 2.5%, 3.7%, 26%, 40%, 30%,
   17%, 9%, 10%, 26%, 32% of the episodes of successive 10-minute windows (about 263 of 1,401 episodes; v1: 3 of 324); deaths
   0.00-0.02 per episode; median ticks to true Phi 0.3: 1302, 196, 97, 80, 72, then 70-150; swim share 0.15-0.19 in the good
   windows, 0.56-0.66 in the dip at minutes 60-90, 0.12 at the end. No course entry, no star. 461 reviews, 0 failed, 18,088
   labels, held-out pair accuracy 0.79-0.81, 2 points of the Codex week. Looked at (minute 59-62): one episode runs from the
   start over the bridge, through the door and the lobby to a star door that needs 3 stars and stays in its message box; five
   run into the lake and restart on stall. CONTROL x3 shuf (08:00-09:36, stopped by the owner at minute 97 of 110; the same
   run with each review's labels permuted across its frames): castle before a death in 5 of 1,164 episodes (0%, 1.8%, 0%, 0%,
   0%, 0.8%, 0%, 0%, 0.8%, 0.8% per window), median ticks to true Phi 0.3 between 125 and 2,500 with no trend, held-out pair
   accuracy 0.49. The effect is System 2's labels: 18.8% vs 0.4% of episodes.
   Next: the reviewer's labels inside the castle now accumulate; watch whether Phi leads to the Bob-omb door. On the bench:
   option length chosen by the picker (decisions every 0.8 s are too slow for fights); the oracle paid through the prog stream.
3. Phi is single-frame; a short temporal context may remove the camera-view component. The reviewer could also name the next
   objective in words (a later layer: language-conditioned goals from hindsight labels); not built.
4. hud.py still hard-codes SM64's counters; the lives reader misfires in dialog boxes.
5. G-GOAL and imagination (G-IMAG) as before; the option critic and `--pick` exist for the goal stream only.

## Kept data (runs/ is gitignored)
runs/k1/hud (reader_v6, the reward sensor); runs/e1, x1, x2 (own play with films and traces; x1/x2 were the rejected harness: castle
entries only through a death-respawn exploit, no course entry); runs/h1, h2, h3 (oracle bench); the probe and its labels are in the
session scratchpad (review/, accept/, h1diag/), numbers above.
