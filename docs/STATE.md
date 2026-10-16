# State (2026-10-16 12:30 CDT)

Goal and rules: AGENTS.md. Failed ideas with numbers, cost and why: `docs/FAILED.md` (read before proposing anything).
Everything before 2026-10-16 (runs n1-n8, M1, M2, the pair n6a/n6b, the credit defect, gates, panels) is in git history
at 6aec23b; older history by tag (`pre-replay-2026-10-03`, `pre-one-2026-10-03`, `pre-trim-2026-09-28`, ...).

## Start here (next session)
The project changed direction on 2026-10-16. The model-free one-network learner (belief GRU, TD critics, hindsight
actor; `policy.py`, `learn.py`, `novelty.py`, `play.fly`, `scripts/play.py`) is now the legacy baseline: in 8-33 h runs
its per-tick credit carried 0-5% action information and it never took a star. The new controller learns what the pad
does from minutes of deliberate experiments and plans with that model toward targets System 2 points at; it is in the
tree (`couch/agent/motor.py`, `play.drive`, `review.Pointer`, `scripts/drive.py`) and telemetry-free. Run it with
`~/venvs/gpu/bin/python scripts/drive.py --run runs/<name> --envs 6 --minutes 15 --hz 10 --point 1 --learn 1`.
Three jobs were started at 12:40 (see Sessions and leases); otherwise do the open problems below in order; each has a gate.

## Sessions and leases (the contract between sessions; address sessions by local_ id)
- Parent ("General game-playing agent for SM64", local_d04277c9-f92d-449d-bf45-fa1a7c91ff95), from 12:40 2026-10-16
  for about 3 h: 4090 #0 swimming (agent, `runs/motor/swim/REPORT.md`), 4090 #1 System 2 pointing distilled into a
  head (agent, `runs/motor/propose/REPORT.md`), PRO 5000 the ledge replicate (`runs/motor/l2`, partial results in
  `attempts_partial.json`). If this session is gone, read those files; the GPUs are free once their processes exit.
- Compliance session (local_db3e5f59-34e4-4568-ac36-512e8094584c): `runs/n6`, `n6a`, `n6b`, `n6e`, `n7`, `tc` and
  worktrees `agent-pair`, `agent-n4`, `agent-n7` are its own; nothing here depends on them.
- The 10 GbE controller crashed twice on 2026-10-16 (07:37 firmware reset; around 11:20 a hang that needed a power
  cycle); `sudo modprobe -r bnxt_en && sudo modprobe bnxt_en` restores the link if the box still responds. Long runs
  must save partial results as they go (one finished run was lost to an end-of-run crash and one to the outage).

## Distance to the bar
Stars by the general architecture: 0. What the new controller can do, frozen, from power-on, telemetry-free, with System
2 pointing in real time: enter the castle in 4 of 6 envs and Bob-omb Battlefield in 1 of 6 within 15 min (twice, in
separate runs), jumping into the painting. What stops it: the moat (no swimming control; a third of System 2's answers
say "in the moat"), System 2's wrong castle layout (it sent Mario up the stairs), and nothing yet for precise relations
(land on the post, pound it). Learning from practice is suggestive, not shown. Everything was measured on SM64; a
second game (ViZDoom deathmatch) is wired up but the controller has not run there.

## The architecture in the tree
- Experiments (`motor.Chunks`): coherent random pad chunks (a stick cell held 2-25 ticks, log-uniform; buttons off /
  held / tapped), also the planner's candidate distribution.
- Perception heads on the DINOv3 PCA-64 tokens of the last 3 frames, trained only from pretrained teachers and System 2
  on own frames, never telemetry: `motor.Foot` (the controlled character's foot point / point below it, from 1,320
  System 2 labels), `motor.Flow` (where each cell's content moves next tick, from CoTracker3 tracks), `motor.Dyn`
  (where the foot point will be in the current frame's pixels after each of the next 20 pads; labels = the surface
  point under the future foot tracked back into frame t).
- Planner (`motor.Planner`): 256 chunk sequences, rolled through `Dyn`, cost min over k of |pred_k - goal| + 3 px * k,
  warm start, replan every tick; one pad per tick at 10 Hz.
- Targets (`review.Pointer`): System 2 (gpt-6.1-sol) gets 4 frames over 15 s, the brief and the objective, its own
  earlier answers this session, and returns one pixel (or an off-screen edge), reach, and an optional button to press
  there; asked every 12 s or when the controller judges arrival (foot within 12 px for 3 ticks). The goal pixel is
  carried by `Flow` between answers.
- Online learning (`motor.Labels`, `motor.Learner`): hindsight labels from flow-carried grids, trained continually.
- Adapters: SM64 (`couch/adapter/fleet.py`, real-time `sm64_rt.py`) and ViZDoom (`couch/adapter/doom.py`, `cig.wad`
  map02 vs 15 bots, frags; same pad layout; `couch/adapter.make(game, ...)`); briefs in `couch/configs/`.
- Heads are loaded from `runs/motor/labels/{foot,flow,dyn2}` (gitignored), the token PCA from `runs/n5/start.pt`.

## Measured 2026-10-16 (telemetry for scoring only; lab scripts in `runs/motor`)
- Controls from experiments (`b1`: 24 envs x 18,000 ticks from power-on, 6.5 wall-min; 53% underwater, 31% ground):
  with telemetry displacement as a perfect teacher (`f1.py`), at stick changes on ground at 1 s the error is 58% below
  the action-blind and pad-shuffled twins (direction 92% vs 70%); on dithered own-policy data pads lower it only 4%.
  Underwater nothing predicts 1 s displacement (R2 0.07 even from true state).
- Learning speed: from tokens the controls need about an env-hour of experiments; from a compact perceived state
  (flow head's camera and local motion + foot point and velocity, `perc.py`) direction is 74% vs 60% blind after 2
  env-minutes; Mario's true state gives 82% vs 65% at 2 env-minutes. Human speed needs the compact self-state.
- Telemetry-free stack: foot head median 3.3 px ground / 2.1 px air (1 ms for 24 envs); flow head 1.06 px per tick,
  carried pixel drift 3.4 / 5.5 / 9.8 px at 0.5 / 1 / 2 s; pixel dynamics at 1 s on ground 34-41% below both twins
  (88% of the telemetry-trained model). Closed-loop reach, frozen, new seeds, 30 envs (`reach4.py`): 300-1,500 units
  in 15 s planner 76%, pixel servo 88%, action-blind 19%, shuffled target 23%, oracle geometry 100%; 800-3,000 units
  in 30 s planner 77%, servo 65%, blind 8%, shuffled 13%, oracle 94%.
- Routes with System 2 pointing (real time, 6 envs, 15 min, from power-on): telemetry-free planner `rt3` 1/6 reached
  Bob-omb Battlefield; in-tree `dv1` 4/6 castle, 0/6 course; `dv2` (Pointer remembers its answers) 4/6 castle, 1/6
  course (jumped into the painting at the last minute). Films: `runs/motor/{rt3,dv1,dv2}/episodes`.
- Practice: ledge targets (raised ground Mario stood on, 20 s; `ledge.py`, telemetry-free, online labels): learning
  online 54.1% vs frozen 45.5% vs servo 24% (`l1`; by quarter 57/53/56/50 vs 58/44/43/36; over envs +8.1 points,
  95% CI [-0.7, +17.3]); the replicate `l2` was cut by the outage after 28% of the session: 59% vs 56%. Not shown.
  Moat escape: the planner with the telemetry-trained model escapes in 12.6 s median (random chunks 75 s, a servo
  never); a hand-set stall rule hurt.
- System 2 pointing (`runs/motor/point`): one pixel per frame correct 61%, plausible 15%, wrong 24%; with 15 s of
  history most failures are fixed; layout errors remain; p50 latency 6-8 s.
- Failed today (details in FAILED.md): SLAM / EmbeddingGemma 2 / live tracking as perception; per-event contingency
  for "me"; recurrent target estimator; pixel-only carry re-estimated each tick; the stall rule; the learned
  time-to-arrival cost (82-85% vs 89-93% for distance); water dynamics from transported labels (55% vs blind 50%).

## Open problems, in order (each with its gate)
1. Swimming. "Me" underwater works (`runs/motor/water/me_head.pt`, body centre, 2 px); the dynamics there does not.
   Try labels from bank/wall tracks only (never water texture) or a latent dynamics; gate: telemetry-free moat escape
   within 60 s at least 75% (the telemetry-labelled planner's rate) vs blind twin and random chunks.
2. Hazard-aware value. A time-to-arrival cost on pixel pairs learned nothing beyond distance. Next: a value on the
   dynamics model's latent, trained by goal-conditioned TD on the planner's attempts (data: `runs/motor/value/c2`,
   4,237 attempts), with hazard-rich attempts (routes along the moat); gate: fewer moat entries on the route and at
   least the distance cost's reach rate.
3. Practice. Rerun the ledge replicate to the end with partial saves; gate: online beats frozen with an env-level CI
   above 0 in two runs. Then the post (land on it, pound it: `Pointer`'s press field) as the practised skill.
4. System 2's layout errors. Its memory of its own answers is in; next, distil its pointing into a head trained on
   the answers (`runs/motor/{dv1,dv2,rt3}` hold ~1,600 answers with films) so the thinker-off agent navigates, and a
   place memory of traversals. Gate: thinker-off route progress above random targets.
5. Second game. Run the same controller on ViZDoom (`runs/motor/d1`: 24 envs x 18,000 ticks of experiments, own PCA in
   `d1/start.pt`); what breaks is listed below. Gate: controls learned in first person from the same code (the twins
   test), then aiming at System 2's targets.
6. Search distilled into an actor (proposals for long precise sequences, reflexes); relations beyond "foot on pixel".
7. Delete the legacy learner once `drive` beats it frozen on the route (n1's network, frozen from power-on, spent
   17.6% of its moving time in the course: that is the bar to beat).

What the SM64-shaped code assumes that first person breaks (ViZDoom adapter's audit): a visible foot point (in first
person "me" is the camera; the weapon sprite and status bar need masking), a following camera (all background motion
is one's own; a full turn moves the view ~87 px per tick), arrival as "foot on pixel" (aiming needs "target in the
centre column"), 15 s of history for pointing (targets leave a 90-degree view in ~4 ticks of turning), counters and
reward keyed to coins/stars, the SM64 HUD reader, chunk mix (Z switches weapons, C_UP/C_DOWN random-walk the pitch).

## Data and heads (runs/ is gitignored)
- `runs/motor/b1`, `b2` (SM64 experiments, 24 x 18,000 ticks each; b1 has teacher labels), `d1` (Doom experiments).
- `runs/motor/labels/`: `track/` (CoTracker3 labels of b1, 15,712 clips), `me/` (System 2 self labels), `foot/`,
  `flow/`, `dyn2/` (heads and their training scripts), `perc.npy` (compact state features).
- `runs/motor/value/c2` (4,237 planner attempts with tokens, pads, foot, goals), `water/` (underwater "me" head and
  System 2 water labels), `point/` (pointing test), `curve/` (learning-speed sweeps), route and reach runs.
- Lab scripts (not in the tree): `babble.py` (experiment collection), `f1.py`, `o0.py`, `reach.py`, `reach4.py`,
  `ledge.py`, `perc.py`, `dbabble.py` (Doom collection).
- `runs/k1/hud` (SM64 HUD reader), `runs/n5/start.pt` (SM64 token PCA), `runs/m1`, `m2`, `n1`-`n4`: final policies,
  System 2 archives and logs of the legacy learner.

## Kept facts
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` breaks cuDNN on this box; do not set it.
- A pad first affects the frame two ticks later (pipelined fleet): pad[t] moves frame t+2.
- Background learner threads must start after the encoder's CUDA graph is captured (about tick 50).
- Never `pgrep -f` in a waiter whose own command line contains the pattern; wait on PIDs or files.
- `test_close_sends_quit_and_releases` (SM64 adapter) is flaky, about 1 run in 6.
