# State (core, 2026-10-28 14:30, squirrel learner: own practice made a better player, R174)

Read AGENTS.md and lab/QUESTION.md. Q3 remains proposed (unratified); only instrument cards run without the owner's
override. No learned policy has a recorded star. R174: 97 minutes of own practice took frozen castle entries from power-on
from 1 to 16-22 of 48; R175: in real time (H5, p99 28 ms) castle 11/24 vs 2/24 start, painting room 5, Bob-omb Battlefield 1.

## Owner request (10-27 evening, restated 10-28 morning and again 10-28 at 10:00)

- A judge-free "superlearner" on the common thread of biological learning (predict own consequences, inborn general drives,
  replay of memories, credit back in time), extremely sample efficient, every learning signal traced, surgery on the models at
  every run, the whole system built before it runs, all three GPUs used. The deliverable is a better Mario in frozen play from
  power-on, not a loss curve; know within 5 minutes whether a run learns; no long runs with bugs.

## The squirrel learner as of 74fa9cb..HEAD (couch/agent/squirrel.py, scripts/squirrel.py, couch/agent/surgery.py)

- World model unchanged (RSSM over DINOv3 PCA-64 tokens, own-command loss, reward head, reachability head, ensemble).
- Rewards: own senses only (-1 sensed death, +1 arrival in a scene new to the life); curiosity as its own critic stream.
- Credit: every stored and live tick carries the exact discounted return of later sensed rewards (gamma 0.997, cut at game
  restarts; live events write it back along the replay, Replay.reward). The critic's outcome stream regresses it; curiosity and
  hindsight goals have their own critic streams and advantage scales. The outcome head (`outcome`) learns the distribution of
  real returns only (no bootstrap) and is the value for imagination and search: the critic is inflated on imagined states
  (0.17 real, about 4 after ten imagined steps) because it learns them only from its own bootstrap (R164).
- Actor (10-28 midday): self-imitation of remembered presses only where the exact discounted return beat the critic's value
  (weight clamp(G - V, 0, 2); presses that did no better are not imitated), plus the imagination actor-critic on the outcome
  stream. The old exp(TD advantage / std) weighting re-learned the agent's own random presses (live stick entropy 2.93 of 3.22).
- Credit ends at each sensed death (Replay.dead; mc_returns treats r < 0 as terminal), so a later arrival never pays the presses
  before a death (the moat death-warp).
- Replay of own events with priority: a positive event's window starts anywhere in the 60 s before it (BACK = 600 rows; deaths
  keep the 6 s window); the twin's focus is outcome-blind and never gets the long window.
- Behaviour holds the previous pad with probability --stick (0.75 in Q3-squirrel-sil, also in its frozen reads).
- Split learner (--learn-device): the learner trains in its own process on the replay in shared memory (Replay.share) and
  publishes weights to run/pub.pt every 15 s; the play loop reloads them every 5 s and stops if the learner dies. Measured:
  one update 136 ms (batch 16) / 176 ms (batch 32) on a 4090; DINOv3 18 ms per 32 frames; acting 1 ms per tick.
- Search (--plan 32): 32 actor-proposed presses held 10 ticks, latents sampled as in training, 8 rollouts each, end states
  scored by the outcome head (mean or --plan-q quantile), plus 0.02 x actor log-probability. Independent evaluations rank alike
  (0.56; the old planner 0.07).
- Twin: reward and return targets from independent pools prefilled from random ticks; replay focus at outcome-blind positions.
- scripts/squirrel_watch.py: frozen lock-step reads from power-on of every new checkpoint during training (16-32 bodies x 3 game
  min in 40-180 s), scored by ladder.py (evaluator telemetry only, never reaches the agent), water share, button rates, sheets.

## Results 10-28 (all instruments; fleets use separate port blocks since R165)

- R160 BR: first credit card stopped at 3 min on an independent audit: the twin imitated pre-arrival play by selection
  (event-focused replay on true events; also in R159), and the old planner ranked by one noisy rollout.
- R161 PP: search on the critic at 2000 updates: door 11/32 vs twins 1/32, castle 3/32 vs 0. R163: pooled over 3 checkpoints
  castle 6/128 vs 0/128, with 12 drownings beside the castle. R164 BR: those searches rode on critic artefacts on imagined states.
- R162 VN: with the credit repaired (held-out critic 30 s before arrivals about 2x random, twins flat) the actor alone plays like
  the twin (castle 8 vs 5 of 256 body-reads): imitation of the stored controllers decides the play.
- R165 VN: honest search (outcome head) also equals the twin: remembered outcomes carry too little direction on the grounds,
  because from almost every grounds state the stored controllers wandered for minutes before entering (stored play: the first
  arrival after a game start came within 60 s in 64 of 385 starts).
- R166 PP: deliberate practice from own experience (game restart every 3 game-min, 32 bodies per arm, own events written back
  and replayed with priority) separates the arms on the agent's own play for the first time: learner door passes 10.3 vs 1.7 per
  body-hour, own new-scene arrivals 1.22 vs 0.68 per body-hour; frozen castle 8/128 vs 3/256, door 18/128 vs 12/256 (learner
  sheet: bodies inside the castle within 0.9-1.3 min of power-on). One lineage per arm; the learner arm stopped at 20 of 45 min
  on a game boot failure after a port race (fixed in fleet.py: ports below the ephemeral range, boot retried).

- R168 BR / R169 UP: split learner, held presses and death-cut credit ran as built; self-imitation from near-random
  successes teaches randomness (held-out loss on successful approaches 1.88 -> 2.04; the twin's decline made the arm gap).

## Next (10-28 13:10)

- R170 VN: offline imitation of stored successes runs into the moat; its live phase separated 7/144 vs 0/144 before a stop.
- R171-R173 (place map + progress-critic navigator): the map learns layout (distance to entry goals 13 -> 0.7 over the last 60 s;
  spearman 0.37) and pulled bodies to the door once (8/48, closest 1,445 u, drowned); an additive outcome term took over (R172);
  argmax stalled in dialogs and the critic did not separate presses (R173). Not reliable; a strong map is its own build.
- R174 SP [instrument] (Q3-squirrel-practice3): R170's lineage practised 80 more minutes (restart every 3 game-min, self-
  imitation of fresh decisions that beat the critic, half of each batch from stored own play): frozen castle before death learner
  1 -> 16-22 of 48 (last four 78/192), twin 0/192; own arrivals 0.6 -> 10.4 per body-h. Weights: practice3 learn/learner.pt.
- R176 SP [instrument] (practice4, 5-minute lives): painting room 7 -> 18-28 of 48, castle 23 -> 28-35, Bob-omb Battlefield
  1-3 of 48 per read from about 40 minutes; own arrivals 6.6 -> 12.1 per body-h; twin flat. Moat still about 40% of grounds time.
- R177 VN (practice5, 6-minute lives): best reach ever (castle 39/48, painting room 27/48 within 6 game-min) but course
  entries flat (0-4 per read): the new-scene sense was farmed (1.6 paid castle arrivals per life between lobby and courtyard).
- Q3-squirrel-practice6 (launched 18:07, ends about 19:55): scene snapshots every 2 s (repeat courtyard pays stopped; lobby
  still pays about twice per life). Habituation across lives is built and off by default (--habit) for the next card.
- D028 (owner, 13:05): no toy or synthetic learning tests; judge learning only on SM64. Toy tests removed; charter entry waits
  for his yes in a regular message. He also asked to free disk: the delete list waits for his override naming the paths.
- Read-time noise: one 48-body read moves by 1-3 bodies by chance at 2-6% rates; pool checkpoints before reading a trend.
- Throughput: each 4090 runs one arm's DINOv3 and its learner: about 600 env steps/s and 3 updates/s at batch 32. Next lever:
  CUDA graphs or torch.compile for the update.
- Inside Bob-omb Battlefield the next drives need senses that do not exist yet (star reader false on all 554 own rises, R038).
- Tools: squirrel_watch.py (--stick, --nav for every read), squirrel_sheet.py, ladder.py.
