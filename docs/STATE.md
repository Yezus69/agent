# State (2026-10-16 08:40 CDT)

Goal and rules: AGENTS.md. History by tag: `pre-replay-2026-10-03`, `pre-one-2026-10-03`, `pre-coins-2026-09-29`,
`pre-trim-2026-09-28`, `pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`. `docs/FAILED.md` lists every idea that failed (numbers, cost, why). Everything before this rewrite
(runs n1-n8, M1, M2, the pair n6a/n6b, the credit defect, the gates and panels) is in git history at 6aec23b.

## Sessions and leases (the contract between sessions; messages only point here; address sessions by local_ id)
- Parent ("General game-playing agent for SM64", local_d04277c9-f92d-449d-bf45-fa1a7c91ff95): holds all three GPUs until
  about 15:00 2026-10-16 (4090 #0 time-to-arrival value, 4090 #1 swimming + route tests, PRO 5000 ledge replicate,
  System 2 distillation, ViZDoom experiments). Its worktree `/home/yezus/agent-doom` (branch `doom`). Ask here.
- Compliance session (local_db3e5f59-34e4-4568-ac36-512e8094584c): its runs `runs/n6`, `n6a`, `n6b`, `n6e`, `n7`, `tc`
  and worktrees `agent-pair`, `agent-n4`, `agent-n7` are its own; nothing of the parent's depends on them.
- 2026-10-16 07:37-07:51 the 10 GbE controller crashed (firmware reset); `sudo modprobe -r bnxt_en && sudo modprobe
  bnxt_en` restores it without a reboot.

## Distance to the bar
Stars by the general architecture: 0. The one-network model-free learner on `review` (belief GRU over DINOv3 tokens,
TD critics, hindsight actor, System 2 reviews) learned in 8-33 h runs to leave the moat and wander; its per-tick credit
carried 0-5% action information and its belief explained 2-5% of Mario's own motion. It is being replaced by the
architecture below, which learns what the pad does in minutes and plans with it. Not done yet: perception labels
without telemetry, hazards (the moat), precision (jump onto and pound the post), the place memory, the code in the tree.

## The architecture (converged 2026-10-16: Astra, Sol, an Opus synthesis and Fable, independently)
1. State: the DINOv3 PCA-64 tokens of the last 3 frames (already live at 240 frames/s) plus learned heads: Mario's and
   the camera's motion, the "me" foot point, target-relative geometry. Pretrained teachers only offline on own frames:
   CoTracker3 tracks for motion; System 2 boxes for "me" (in first person, the camera).
2. Controls by experiment: coherent random chunks (a stick cell held 2-25 ticks, log-uniform; buttons off / held /
   tapped) teach a small dynamics model the pad's effect at 2-20 ticks (a pad first moves frame t+2).
3. Search: sample chunk sequences, roll the model, cost = expected time until the target relation holds; execute one
   pad, replan every tick; the actor distils the search (reflexes).
4. Targets: System 2 marks an entity / point and a relation every 10-30 s from 15 s of frames; the controller carries
   it while the camera moves; arrival and "landed on" judged by learned relations.
5. Place memory from actual traversals (arrival, duration, failure) for return and for the layout System 2 gets wrong.
Stars stay the only objective. Telemetry is scoring only.

## Measured 2026-10-16 (scratchpad `motor/`, moving to `runs/motor/`; telemetry for scoring only)
- Perception options: EmbeddingGemma 2 does not beat the tokens on motion and is 7x slower; AMB3R-SLAM is offline-only
  (5-8 frames/s), fails underwater (56-62% of early play) and its scale varies 7x across levels; CoTracker3 cannot run
  24 envs at 10 Hz but works as an offline teacher; "me" by per-event contingency fails (Lakitu follows Mario; the pad
  shows as camera motion), pooled over ~400 blocks it finds him. All three rejected for run time; only CoTracker3 kept.
- Experiment data `b1`: 24 envs x 18,000 ticks from power-on, 6.5 wall-minutes; 53% underwater, 31% ground, 8% air.
- Controls (`f1.py`, telemetry displacement as a perfect-teacher label): trained on 20 game-minutes of 18 envs, tested
  on 6 others at stick changes, ground, 1 s: error 58% below the action-blind and pad-shuffled twins, direction right 92%
  (within 45 degrees 79% vs 43%), R2 0.63 vs -0.12; air 34% below; underwater unpredictable (R2 0.07 even from true
  state). Mario's true state as input instead of tokens: only slightly better. On dithered own-policy data pads lower
  the error 4%: experiments, not ticks, teach the controls.
- Pixel to offset (`o0.py`, hindsight: the pixel Mario later stood on): R2 0.94 / 0.79 for the camera-frame offset;
  direction within 30 degrees 98-99.6% beyond 300 units; median error 11-15% of the distance; shuffled pixel useless.
- Odometry head (`v0.py`): Mario's one-tick motion on ground R2 0.52, camera turn 0.73.
- Closed-loop reach, frozen, new seeds, castle grounds, 30 envs (`reach*.py`), share of targets reached:
  oracle geometry, 300-1,500 units in 10 s: planner 103/103, action-blind model 1/15, shuffled target 6/17, random
  chunks 3/15, direction servo 109/110; 800-3,000 units in 30 s: planner 99%, servo 89%, blind 2%, shuffled 16%.
  Pixel only (the controller gets the target's pixel once, carries it by token matching and re-estimates the offset
  every tick), 300-1,500 units in 15 s: planner 48%, servo on the same estimate 67%, oracle 99.8%, shuffled 19%,
  random 20%; worse with distance (planner 18% at 1,000-1,500). Perceiving and carrying the target is the bottleneck.
  A recurrent target estimator trained end to end (8,000 steps) failed (137 units error at the first step).
- Telemetry-free stack (no telemetry in any label or input; all from tracker labels and System 2 self boxes):
  foot head (`labels/foot`, 1,320 System 2 labels): median 3.3 px ground, 2.1 px air, 1 ms for 24 envs; flow head
  (`labels/flow`, CoTracker3 labels): 1.06 px per tick, a carried pixel drifts 3.4 / 5.5 / 9.8 px at 0.5 / 1 / 2 s;
  pixel dynamics (`labels/dyn2/f2`: the surface point under the foot k ticks later, tracked back into frame t):
  ground 1 s error 34-41% below both twins, 88% of the telemetry-trained model. Closed loop, frozen, new seeds
  (`reach4.py`): 300-1,500 units in 15 s planner 76%, pixel servo 88%, action-blind 19%, shuffled target 23%, oracle
  100%; 800-3,000 units in 30 s planner 77%, servo 65%, blind 8%, shuffled 13%, oracle 94%. Carry drift (median
  20-38 px) is the remaining loss.
- Practice (`practice.py`, moat escapes, 30 envs x 30 game-min): the planner with the experiment-trained model escapes
  in 12.6 s median (random chunks 75 s, a servo never); a hand-set stall rule hurt (18 s); online fine-tuning showed
  no gain in 30 min. Ledge practice (`ledge.py`, telemetry-free, targets on raised ground Mario stood on, 20 s, 30 envs x
  30 game-min): planner learning online from its own attempts (flow-carried hindsight labels) 54.1% vs frozen 45.5%
  vs servo 24%; by quarter online 57/53/56/50% vs frozen 58/44/43/36%; ledges 250-500 up 30% vs 19%; over envs +8.1
  points, 95% CI [-0.7, +17.3]: suggestive, replicate (`l2`) running.
- Learning speed of the controls (ground, stick changes, 1 s): tokens as input need about an env-hour of chunks
  (2 env-min: nothing; 60: direction 85% vs blind 67%); a compact state learns in minutes: Mario's true state 82% vs
  65% at 2 env-min, perceived compact state (flow head's camera and local motion + foot head's point and velocity,
  `perc.py`) 74% vs 60% at 2 env-min, 83% at 360. Human speed needs the compact perceived self-state; tokens add
  detail with data.
- First course entry by the new architecture (`route2.py`, real time from power-on, telemetry-free controller,
  System 2 pointing every 12 s): 1 of 6 envs reached Bob-omb Battlefield in 15 min; the other 5 were lost to the moat
  (the stack is blind underwater: no foot labels there). Being fixed (`water/`) with the time-to-arrival value
  (`value/`).
- System 2 pointing (`point/`): one pixel per frame correct 61%, plausible 15%, wrong 24%; with 15 s of history most
  failures fixed; layout errors (which door leads where) remain; p50 6-8 s. Self boxes on 320 own frames: foot point
  median 3 px on ground, 96-99% within one token cell, including the point below Mario in the air; useless underwater.
- First System 2-driven route test from power-on (real time, 6 envs): Mario falls into the moat on the way to the
  castle door; the planner has no notion of hazards yet.

## Next (each with its gate)
In the tree since 2026-10-16: `couch/agent/motor.py` (chunks, foot head, flow carry, pixel dynamics, planner, online
hindsight labels and learner), `play.drive`, `review.Pointer` (System 2 points a pixel every 12 s from 15 s of frames,
remembers its own earlier answers), `scripts/drive.py`; heads load from `runs/motor/labels/`.
1. Hazards and long horizons: a learned time-to-arrival value T(frame, from-pixel, to-pixel) in the planner's cost
   (agent `value/`); gate: beats the 3 px/tick cost in closed loop and halves moat entries.
2. Swimming: "me" = body centre underwater, water dynamics labels (agent `water/`); gate: telemetry-free moat escape
   at least as fast as the telemetry-labelled planner (12.6 s).
3. Practice: replicate the ledge result (`l2`); then the practice loop with the value learning online.
4. Second game: ViZDoom adapter on branch `doom` (agent), experiments `d1`; gate: controls learned in first person
   from the same code, then reach and aim at System 2's targets.
5. Search distilled into an actor (proposals for long precise sequences, reflexes at 10 Hz); relations beyond
   "foot on pixel" (landed on, pounded, hit, avoided) for the post and for opponents.
6. Delete the old model-free learner (`policy.py`, `learn.py`, `novelty.py`, `fly`) once `drive` beats it frozen.

## Kept facts
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` breaks the learner's first conv on this box (cuDNN); do not set it.
- Local VLMs (Qwen3.6-35B-A3B, Gemma 4 26B in `~/venvs/vllm`) are unfit as System 2 reviewers.
- A swap guard must use available RAM (under 15 GB) or swap growth, not absolute swap: file copies push idle pages out.

## Kept data (runs/ is gitignored)
runs/k1/hud (the HUD reader used live); runs/n5/start.pt (the DINOv3 PCA every experiment uses); runs/m1, m2, n1-n4:
final policy, novelty, System 2's reviewed-frame archives and logs only (replay stores and frame rings deleted
2026-10-16); runs/motor (experiment data b1, teacher labels, the new heads).
