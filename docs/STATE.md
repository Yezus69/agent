# State (2026-10-16 13:05 CDT)

Goal and rules: AGENTS.md. Failed ideas with numbers, cost and why: `docs/FAILED.md` (read before proposing anything).
Everything before 2026-10-16 (runs n1-n8, M1, M2, the pair n6a/n6b, the credit defect, gates, panels) is in git history
at 6aec23b; older history by tag (`pre-replay-2026-10-03`, `pre-one-2026-10-03`, `pre-trim-2026-09-28`, ...).
This file was fact-checked against the run files by an adversarial review on 2026-10-16 (51 agents); every number
below is traceable to a file under `runs/motor`.

## Start here (next session)
The model-free one-network learner (`policy.py`, `learn.py`, `novelty.py`, `play.fly`, `scripts/play.py`) is the legacy
baseline: in 8-33 h runs its per-tick credit carried 0-5% action information and it never took a star. The new
controller learns what the pad does from minutes of deliberate experiments and plans with that model toward targets
System 2 points at. It is in the tree: `couch/agent/motor.py`, `play.drive`, `review.Pointer`, `scripts/drive.py`
(SM64 only for now). Run: `~/venvs/gpu/bin/python scripts/drive.py --run runs/<new name> --envs 6 --minutes 15 --hz 10
--point 1 --learn 0` (lock-step fleet paced at 10 Hz; not the real-time fleet). Always use a new run name and seed.
Then work the open problems below in order; each has a gate.

## Sessions and leases (the contract between sessions; address sessions by local_ id)
- Parent ("General game-playing agent for SM64", local_d04277c9-f92d-449d-bf45-fa1a7c91ff95), 12:23-15:30 CDT
  2026-10-16: all jobs finished by 15:25; nothing is running and all GPUs are free.
- Compliance session (local_db3e5f59-34e4-4568-ac36-512e8094584c): finished; its runs (`n6*`, `n7`, `tc`, 211 GB) and
  worktrees were deleted 2026-10-16 at the owner's request (commits kept on branches `pair` and `review`).
- The 10 GbE controller crashed twice on 2026-10-16 (07:37 firmware reset; about 11:20 a hang that needed a power
  cycle); `sudo modprobe -r bnxt_en && sudo modprobe bnxt_en` restores the link if the box responds. `/tmp` is wiped at
  boot: keep everything that matters under `runs/`. Long runs must save partial results as they go.

## Distance to the bar
Stars by the general architecture: 0. Death-free scoring (added after `dv4`) shows that every route run gets past the
castle door only after drowning in the moat respawns Mario there: in `dv5` (System 2 pointing, frozen, seed 11) 5/6
envs progressed (1 into Bob-omb Battlefield, 3 to the Bob-omb door area, 1 castle) and 0/6 before a death; in `dv6`
(thinker off: the distilled head points, frozen) 1 course, 1 Bob-omb room, 2 castle, and 0/6 past the grounds before
a death (all 6 died). So the door -> lobby -> painting -> course leg works (with System 2 or thinker off); the spawn ->
castle door leg (along and across the moat) does not. `dv4`'s 2/6 course entries predate death scoring and are probably
the same. Earlier route tests from power-on with System 2 pointing (6 envs, 15 min, lock-step
paced at 10 Hz, telemetry only scoring): in-tree `drive` with online learning on (not frozen) reached the castle
interior in 4/6 envs in both `dv1` and `dv2` and Bob-omb Battlefield in 0/6 and 1/6 (dv2 env 0 jumped into the
painting at 14.8 min); entries were not held: 7 of the 8 env-runs that entered walked back out, most within seconds,
and all of dv1 and 5/6 of dv2 ended outside. The earlier lab script `rt3` (3 planner + 3 servo envs) reached the
castle and the course in 1 of 3 planner envs. System 2 placed Mario in the moat in 30% (rt3), 51% (dv1) and 64% (dv2)
of its answers; only 9-13% of its on-screen targets were reached in dv1/dv2, and 42-56% of its answers were off-screen
edges. Those drive runs had bugs found afterwards (pad timing one tick off from training, System 2's pixels applied to
a frame 6-8 s newer than the one it saw, the press field overwriting the stick); all are fixed (commit 22f12b6). The frozen rerun with the fixes (`dv3`, same seed) is
worse in a revealing way: 2/6 castle, 0/6 course, and 359 of 392 usable System 2 answers were dropped because the area
it pointed at had left the view during its 6-8 s latency (the waiting env plays random chunks that swing the camera),
so the planner ran on only 10% of env-ticks. The stale-pixel bug had hidden this. Holding the neutral pad while an
answer is pending (`--still 1`, now the default) fixes it: `dv4` (frozen, same seed, telemetry-free controller, System 2
pointing, lock-step at 10 Hz) reached Bob-omb Battlefield in 2/6 envs, the Bob-omb room in 1 more, the castle in 1
more; one env entered the course at 7.5 min, stayed, crossed the bridge, worked through the checkered-lift pit and
ended beside Chain Chomp with System 2 targeting its post; 139 answers kept, 189 dropped, 64 targets reached (46%),
System 2 placed Mario in the moat in 31% of answers. One seed: replicate before building on it. What stops a star: swimming, the castle layout, holding the target, and nothing yet for
precise relations (land on the post, pound it). Learning from practice: about +8 points at reaching raised ledges in two runs (difficulty-adjusted CIs above 0; arms
fixed per env). Everything was measured on
SM64; ViZDoom is wired up but the controller has not run there.

## The architecture in the tree
- Experiments (`motor.Chunks`): coherent random pad chunks (a stick cell held 2-25 ticks, log-uniform; buttons off /
  held / tapped), also the planner's candidate distribution. While an env holds no target `drive` plays these chunks
  (the first ~15 s, System 2's 6-8 s latency, after arrivals, timeouts and deaths); in dv1/dv2 the planner set 54-56% of
  env-ticks, edge turns at most 6-8%, chunks at least 37-38%.
- Heads on the DINOv3 PCA-64 tokens of the last 3 frames, trained from pretrained teachers and System 2 on own frames,
  never telemetry: `motor.Foot` (foot point or the point below it; coarse token stage + a fine crop stage on the frame,
  which `drive` uses since 22f12b6; the lab harnesses used the coarse stage only), `motor.Flow` (each cell's motion to
  the next frame, from CoTracker3 tracks), `motor.Dyn` (the foot point in the current frame's pixels after each of the
  next 20 pads; label = the surface point under the future foot tracked back into frame t).
- Planner (`motor.Planner`): 256 chunk sequences rolled through `Dyn`, cost min over k of |pred_k - goal| + 3 px * k
  (hand-set), warm start, replanned every tick; one pad per tick.
- Targets (`review.Pointer`): System 2 (gpt-6.1-sol) gets 4 frames over 15 s, the brief, the objective and its own
  earlier answers this session; returns one pixel (or an off-screen edge), reach, and optionally one button. `drive`
  carries the answer from the frame System 2 saw to now with `Flow` (`motor.Asks`) and drops it if that area left the
  view; asks again every 12 s or on the agent's own arrival judgement (foot within 12 px on ground for 3 ticks). The
  button press (`motor.Press`: held 3 ticks within 40 px) is a provisional hand-set trigger, not a skill: it cannot
  express a ground pound (A, then Z in the air) and has not run in closed loop.
- Online learning (`motor.Labels`, `motor.Learner`): hindsight labels from flow-carried grids, masked across episode
  resets and lost visibility; the learned `Dyn` is saved to `<run>/dyn.pt` each minute and resumed (`--resume`).
- Adapters: SM64 (`couch/adapter/fleet.py`; real-time `sm64_rt.py` unchecked with `drive`) and ViZDoom
  (`couch/adapter/doom.py`, cig.wad map02 vs 15 bots, frags; same pad layout; `couch/adapter.make(game, ...)`).
- `drive` and every lab harness still depend on legacy modules (`replay.Tokens` holds the token PCA inside a Policy
  checkpoint, `play.py` imports `policy.start_pad`, `novelty.jpeg`, `replay.store`; the harnesses run inside `play.fly`
  with a replaced `act`). Move those first before deleting the legacy learner.

## Measured 2026-10-16 (lab scripts in `runs/motor`; telemetry scores every result and, in `reach4.py`, `ledge.py`
## and `water/escape.py`, also chooses the targets and gives their first pixel by projection)
- Controls from experiments (`b1`: 24 envs x 18,000 ticks from power-on, 6.5 wall-min; 53% underwater, 31% ground),
  telemetry displacement as a perfect teacher (`f1.py`), stick changes on ground at 1 s, held-out envs: direction
  within 90 degrees 92% vs 70% for the blind twin (within 45 degrees 79% vs 43%), error 58% below both twins; on
  dithered own-policy data the pads lower the error only 4%. Underwater the pads add almost nothing at 1 s.
- Learning speed (not directly comparable rows): tokens as input need about an env-hour of experiments (2 env-min:
  nothing); a compact perceived state (`perc.py`: flow's camera and local motion + the foot point and its velocity,
  scored against tracker labels, 539 test rows) reaches direction 74% vs 60% blind (within 90 degrees; within 45:
  51% vs 39%) after 2 env-minutes; Mario's true state (telemetry-scored) 82% vs 65% at 2 env-min.
- Heads: foot head median 3.3 px ground / 2.1 px air with the fine stage, 3.7 / 3.7 px tokens only, about 23 px
  underwater; flow head 1.06 px per tick; offline carried-pixel drift on static points 3.4 / 5.4 / 9.8 px at 0.5 / 1 /
  2 s, but in closed loop the carried goal was 20 px (15 s attempts) to 38 px (30 s) median from the true projection,
  p90 130-158 px. Pixel dynamics at 1 s on ground, scored against telemetry: 29% below both twins on all ground rows
  (34-41% against its own tracker labels); a telemetry-labelled model gets 44%. Underwater it is worse than its blind
  twin (61 vs 38 px) and worse than predicting no motion (16 px); it had ~600 underwater training rows.
- Closed-loop reach (`reach4.py`, frozen, new seeds, 30 envs, castle grounds; targets = places Mario stood, picked and
  projected by telemetry, then carried by Flow): 300-1,500 units in 15 s planner 76%, pixel servo 88%, action-blind 19%,
  shuffled target 23%, oracle geometry 100%; 800-3,000 units in 30 s planner 77%, servo 65%, blind 8%, shuffled 13%,
  oracle 94%.
- Practice (`ledge.py`; targets = raised ground Mario stood on, 150-1,000 units away, over 100 units up, picked and
  scored by telemetry; arms assigned by env index): `l1` online learning 54.1% vs frozen 45.5% vs servo 24%; raw
  per-env difference +8.1 points [-0.7, +17.3]; difficulty-adjusted (height x distance cells) +8.0 [+2.1, +13.9]; online
  stays flat (57/52/56/50% by quarter) while frozen falls (adjusted 0/-6/-6/-10), which fits adapting to new places
  or a place confound (arms are fixed per env). The first replicate was cut by the outage at 28% (pooled online 59% vs
  frozen 56%, per-env 53.7% vs 56.0%; files overwritten). The full replicate `l2` (seed 6901): online 53.1% vs frozen
  46.7% vs servo 23.8% (per-env means); raw +6.4 points [-0.4, +14.2], difficulty-adjusted +8.0 [+1.5, +15.1]; by
  quarter online 56/48/50/58% vs frozen 50/52/44/44%. Two runs agree on about +8 points with the adjusted CI above 0;
  the arms were still fixed per env, so a place effect is not fully excluded.
- Moat escape (`water/p1`, `water/escape.py`, 30 envs, seed 9201, frozen, 60 s): oracle-geometry planner (true goal
  offset from telemetry every tick, telemetry-trained model) 75% (33/44, only 5 envs); telemetry-free planner with
  water labels 55%, its shuffled-target twin 56%, blind twin 50%, old pixel planner 48%, random chunks 48%. An earlier
  run (pr1, deleted) gave a 12.6 s median under different conditions; not comparable.
- System 2 pointing (`runs/motor/point`): one pixel per frame correct 61%, plausible 15%, wrong 24%; with 15 s of
  history most failures fixed; layout errors remain; p50 latency 6-8 s. Self labels on 320 frames: 3 px median.
- Failed today (FAILED.md): SLAM / EmbeddingGemma 2 / live tracking as perception; per-event contingency for "me";
  recurrent target estimator; pixel-only carry re-estimated each tick; the stall rule; the learned time-to-arrival
  cost; water dynamics from transported labels.

## Open problems, in order (each with its gate)
1. Swimming (worked 2026-10-16, `runs/motor/swim/REPORT.md`). Done: an underwater "me" head (body centre, 2 px,
   `water/me_head.pt`, not yet wired into `drive`) and goal-relative labels (a static goal point, filtered without
   telemetry by tracker confidence + forward-backward + epipolar consistency, tracked into frame t+k minus "me" at t+k);
   model `swim/r3_full.pt` (water 1 s error 20.6 px vs blind twin 28.2). Moat escape within 60 s, frozen, pooled seeds,
   env bootstrap: telemetry-free planner 64.1% vs blind twin 48.6% vs random 52.3% vs telemetry-labelled planner 77.8%;
   with dry goals and a fresh goal pixel every 6 s 77.6% vs blind 53.5% (telemetry 93.6%). The loss is finding and
   holding the target, not the dynamics: a perfect goal pixel adds 12-20 points, the harness's goals lie under the
   water surface in ~90% of entries, and every way of carrying a pixel while swimming drifts (FAILED). Next: point at
   visible land every few seconds (the distilled head, open problem 4, is instant), port the goal-relative labels into
   `motor.Dyn`, wire the "me" head into `drive`; gate relative to the telemetry planner, pooled over at least 2 seeds.
2. Hazard-aware value. A time-to-arrival cost on pixel pairs learned nothing beyond distance (FAILED). Next: a value on
   `Dyn`'s latent, trained by goal-conditioned TD on the planner's attempts (`runs/motor/value/c2`, 4,237 attempts) with
   hazard-rich attempts (routes along the moat); gate: fewer moat entries on the route at no loss of reach.
3. Practice. Fix the design first: draw the arm per attempt within each env (not per env), log the scene, train on all
   envs' labels, score with the difficulty-adjusted per-env bootstrap. Gate: online beats frozen with the CI above 0 in
   two new runs with new seeds and new run names. Then precise relations (land on, pound): buttons chosen by the planner
   against a learned outcome head, not the press trigger.
4. Thinker-off navigation: done for this route. `motor.Head` (`runs/motor/propose/head_final.pt`, trained on 1,674 System
   2 answers; agreement with System 2 0.51, System 2 with itself 0.90) points with no latency; thinker off, frozen, 30
   envs in 4 runs: castle 29/30 vs random targets 11/30, Bob-omb 15/30 vs 0/30, before any death 7/30 vs 0/30
   (`runs/motor/propose/REPORT.md`). With System 2's latency the same head falls to 2/6: speed, not better judgement. It
   copies System 2's layout errors (the basement key door, a courtyard trap) and has no memory; next: a place memory of
   traversals and training the head on its own outcomes.
5. Second game. `scripts/drive.py` is SM64-only (fleet, brief, buttons, tokens, heads, objective and the Route scorer
   are hard-coded): add `--game`, per-game tokens/heads (`runs/motor/d1/start.pt` is Doom's PCA) and a Doom scorer.
   First person breaks: a visible foot point (me = camera; mask weapon sprite and status bar), a following camera,
   "foot on pixel" arrival (aiming needs "target in the centre column"), 15 s of history for pointing (targets leave a
   90-degree view in ~4 ticks of turning), coin/star counters and the SM64 HUD reader, chunk mix (Z switches weapons,
   C_UP/C_DOWN random-walk the pitch). Gate: controls learned in first person by the twins test, then aiming.
6. Search distilled into an actor (proposals for long precise sequences, reflexes).
7. Delete the legacy learner once `drive` beats it frozen on the route (n1's network frozen from power-on spent 17.6%
   of its moving time in the course) and once the legacy imports above are moved.

## Data, heads and scripts (runs/ is gitignored)
- `runs/motor/b1`, `b2` (SM64 experiments, 24 x 18,000 ticks; b1 has tracker labels), `d1` (Doom experiments + PCA).
- `runs/motor/labels/`: `track/` (CoTracker3 labels of b1, 15,712 clips, `manifest.json`), `me/` (System 2 self
  labels), `foot/`, `flow/`, `dyn2/` (heads + training scripts `train.py`, `flow_train.py`, `f2.py`), `perc.npy`.
- `runs/motor/water/`: `me_head.pt`, `me.py`, `me.npy` (b1 outputs), `mew.jsonl`, `calls.jsonl` (System 2 water
  labels), `escape.py` (moat-escape harness; arms r2plan, f2plan, babble, f1plan, r2blind, r2shuf), `entries.json`,
  `p1/` (the baseline above). `runs/motor/value/c2` (planner attempts), `point/`, `curve/`, `check/timing.py` (pad
  timing check), route runs `rt3`, `dv1`, `dv2`, `dv3` (films in `episodes/`, answers, route.json).
- Lab scripts: `babble.py`, `dbabble.py` (collection), `common.py`, `frames.py`, `f1.py`, `o0.py`, `reach.py`,
  `reach4.py`, `ledge.py`, `perc.py`; they import the lab copies `labels/{flow,dyn2,foot}/*.py`, not `motor.py`.
- CoTracker3's code lived in the wiped `/tmp`: to make new tracks, clone facebookresearch/co-tracker under `runs/` or
  `extern/`, install it into `~/venvs/gpu`, record the commit and the checkpoint used.
- `runs/k1/hud` (SM64 HUD reader), `runs/n5/start.pt` (SM64 token PCA), `runs/m1`, `m2`, `n1`-`n4` (legacy final
  policies, System 2 archives, logs).

## Kept facts
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` breaks cuDNN on this box; do not set it.
- A pad first moves the frame two ticks later in both `fly` and `drive` (checked live: `runs/motor/check/timing.py`).
- Background learner threads must start after the encoder's CUDA graph is captured (about tick 50).
- Never `pgrep -f` in a waiter whose own command line contains the pattern; wait on PIDs or files.
- `test_close_sends_quit_and_releases` (SM64 adapter) is flaky, about 1 run in 6.
- Disk: the legacy lifetime store (`replay.Replay`) preallocates its whole `--cap` at launch (about 46 KB per env-tick:
  a fixed 24.6 KB JPEG slot for JPEGs that average 12.9 KB, 19.2 KB of tokens, 2.5 KB of vectors); M1 and M2 reserved
  623 GB each, and arms that copied whole stores added 211 GB. Before reusing it in the new controller: grow files as
  data arrives, store JPEGs at their real size, share one store across arms, and purge after each verdict.
