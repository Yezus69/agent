# State (2026-10-04 early morning CDT)

Goal and rules: AGENTS.md. History by tag: `pre-replay-2026-10-03` (one network + PPO), `pre-one-2026-10-03` (chains, judges,
programs), older `pre-coins-2026-09-29`, `pre-trim-2026-09-28`, `pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`.
Branch `fusion` (9c0f573) holds the Director/Clerk harness the owner rejected; branch `review` is the system described here.
Stars taken by the general architecture so far: 0. Course entries without telemetry in the loop: 0.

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
(24 envs: 430-510 env-ticks/s, 7 updates/s of 32 x 80 ticks). Mode weights over the streams: task mode (1, 0, 0.3, 1).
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
  10 minutes (door = 1.0); castle 8%, 25%, 44%, 55%, 33%, 52%, 67%, 57%; course entries in 3%, 7% and 10% of episodes in three of
  the last five windows (the first course entries of this architecture; oracle reward, so not a result); task Q stays near 0;
  still rising at minute 80; deaths 0.6-1.1 per episode; actor entropy flat near 2.82 and corr(log pi, advantage) about 0.01,
  so the actor is still slow.
Kept from before: goal-following gate G-GOAL not passed (0.36 vs 0.22 with an 8-tick commit; goals stay off); a death (HUD lives
down by one) ends the task return; the HUD reader gave one false death in a dialog box (h1).
Tests: 52 CPU tests incl. two toy learning tests (task 0.76; goal 0.54 vs 0.14 shuffled). Size: couch/agent 1,518 lines, scripts/play.py 244.

## Open
1. x3 (runs/x3, `launch.sh real|shuf <minutes>`, watch.py): the first live run of the review loop, real labels vs labels permuted
   within each call. REAL started 02:03 on 2026-10-04 (minute 16: 37 reviews done, 0 failed, 1,436 labels, held-out pair
   accuracy 0.80, Phi paid); SHUF follows. Expected: pre-death closest approach to the door and castle entries without a prior
   death better than the control, odds 40%; a course entry within 2 h, 10%. Look at the sheets for camping before believing Phi.
2. System 1 is still slow on the bench. Next on the bench, one at a time: AWR temperature, the oracle paid through the prog stream
   instead of the gamma hack, a longer run to saturation.
3. Phi is single-frame; a short temporal context may remove the camera-view component. The reviewer could also name the next
   objective in words (a later layer: language-conditioned goals from hindsight labels); not built.
4. hud.py still hard-codes SM64's counters; the lives reader misfires in dialog boxes.
5. G-GOAL and imagination (G-IMAG) as before; the option critic and `--pick` exist for the goal stream only.

## Kept data (runs/ is gitignored)
runs/k1/hud (reader_v6, the reward sensor); runs/e1, x1, x2 (own play with films and traces; x1/x2 were the rejected harness: castle
entries only through a death-respawn exploit, no course entry); runs/h1, h2, h3 (oracle bench); the probe and its labels are in the
session scratchpad (review/, accept/, h1diag/), numbers above.
