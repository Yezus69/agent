# State (2026-09-29 evening CDT)

Goal and rules: AGENTS.md. History in git; tags `pre-coins-2026-09-29` (the deleted screen-point stack), `pre-trim-2026-09-28`,
`pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`. Stars taken by the general architecture so far: 0.

## Start here: the requirements were the wall (2026-09-29 evening, Fable)
Seven weeks and ~12 architectures aimed at stars whose progress the agent cannot see (the post sinks, the King is thrown: nothing on the
screen the agent reads changes until the star), so every learner starved (STATE history: "no general success generator"). Two changes,
both to requirements, not to learners:
1. THE OBJECTIVE IS CHOSEN FOR VERIFIABLE PROGRESS. The game's own HUD counters, read by the agent (a CNN distilled from System 2 reading
   whole own frames, `couch/agent/hud.py`), are the reward; System 2 picks the weights from a route-free brief and the learner's constraint
   ("it learns only from rewards it meets often") (`couch/agent/reward.py objective`, `scripts/play.py --objective`). In SM64 that makes the
   100-coin star and the 8-red-coin star the first stars (two of course 1's seven, 30 of the game's 120): every coin is a certified +1, coin
   trails mark the designers' routes including up the mountain, a death forfeits the visit's coins. In Fortnite or CoD the same reader
   reads eliminations, damage, placement. The old brief carried a hand-written route to the summit star; System 2, asked with it, called
   coins "incidental"; with the game described instead of a route it pays coins 0.1 / death 2 / star 10 (second ask 0.01 / 0.1 / 1).
2. EPISODES ARE LIVES, NOT SIX-MINUTE POWER CYCLES. With 4,500-tick episodes only 47% of ticks were inside the course (castle chain median
   1,600 ticks) and no visit could last long enough for 100 coins; episodes are now 9,000 ticks and will be 18,000. Death is the only reset.
Deleted (Musk step 2; all in `pre-coins-2026-09-29`): consequence model M, actor, 806-program planner, drills, Director, Sight, hindsight
distillation, learn.py rounds, the AWR guide, the goal-map/gated policy plumbing, three task files, three tests. 7,756 -> 3,186 lines.
Kept: fleet, DINOv3, the one network + PPO, HUD reader + Task, System 2 client + labeller, world model + quasimetric return (for red coins
and far places later), feet head, evaluation (Milestones, hud.py score, world.py compare).

The loop now: `scripts/play.py --task <reader> --learn <out> --objective` = PPO on the one recurrent network inside the lock-step fleet,
reward from its own HUD reading, KL to the parent weights, System 2 weights. Evaluation: frozen arms on new seeds, coins per course-minute
and max coins per visit read by System 2 on visit-end frames (`scripts/hud.py score`), stars from the sealed telemetry (Milestones), a
shuffled-coin control (`--shuffle-coins`: each env is paid the previous env's pickups).

## This session (runs/k1; every run stopped)
- Phase 1 (17:36-18:00 CDT, runs/k1/real, control): REAL (own coin increments) and CONTROL (shuffled coins) from runs/t1/real/policy.pt,
  24 envs, 9,000-tick episodes, reader v4, coin 1 / star 50 / death 5. Purpose: first learning + frames for the reader. Found by looking
  (runs/k1/hud/sheet_k1.png): reader v4 misread 8 of 30 in-course frames (labels had 1-14 examples of most digits) and the agent spends
  nearly all its course time in the brown elevator pit the s1 rounds taught the habits, which holds ~5 coins.
- Reader v5 (runs/k1/hud/reader_v5.pt): +716 late in-course frames labelled by System 2 (rule-free sheets), fit on 2,244 frames: 29/30 by
  eye on random in-course frames (v4 22/30; System 2 itself 28/30). Held-out coin value 79%, dominated by label noise (System 2 writes
  coins 0 where no counter is drawn) and the rare glyphs 6-9; refit as the agent's counts grow (hud.py sample --course, label --plain, fit).
- Phase 2 (18:00-18:45 CDT, runs/k1/real2, control2): from the phase-1 checkpoints (runs/k1/ck/*_p1.pt), 18,000-tick episodes, reader v5,
  System 2's weights from the route-free brief (runs/k1/objective.json: coins 0.1, star 10, life -1 -> normalized coin 1 / star 100 /
  death 10; entry 5 once per episode), paid increments capped at 3 per agreed reading. Seeds 22001/22002, 24 envs each, one GPU each.
- Phase 2 at 30 min: REAL2 visits are long now (p90 8,877 ticks: reader v5 holds), 128 pickups in 96k course ticks (0.5-1.0 per
  course-minute; the phase-1 "3-6 per minute" was inflated by flicker-short visits), max coins per visit 6, course_y_max median 510: the
  agent stays at the pit entrance with coins in view and does not walk to them (runs/k1/hud/sheet_real2.png). CONTROL2 degenerated (0 envs
  in the course at 30 min, 48 moat deaths vs 24): stopped; the frozen parent is the control from here.
- FRONT (18:33-18:45 CDT, runs/k1/front, GPU 2, seed 22003, same phase-1 checkpoint as REAL2): PPO on coins as REAL2 plus the world-model
  frontier (return with commit 8 to rarely visited remembered cells within quasimetric 40 after 30 s in the course, 150 ticks of random own
  chunks, System 2 choosing among thumbnails once new cells exist; the course gate is the reader's own flag). The frontier's pads are
  recorded as the policy's own samples, so PPO pulls the policy toward returns that pay coins.
- REWARD EXPLOIT FOUND AT 45 MIN (18:45): REAL2 visits with 197 and 80 paid increments while the count never passed 6 and no star came.
  The reader alternates 6/0 or 2/3 at particular spots (env 16: 222 changes in 668 readings) and the Task's rule "the baseline drops after
  30 ticks of a lower reading" re-paid every rise, so PPO learned to stand where the reader flickers (the standing-still frames in
  sheet_real2.png). Fix (4d15ea1): the baseline never drops inside a visit; a rise above the cap (3) is accepted only after 30 ticks. Every
  coin-trained checkpoint (t1/real, phase 1, phase 2) is suspect, so phase 3 restarts from the habits.
- Phase 3 (from 18:52 CDT): REAL3 (runs/k1/real3, GPU 1, seed 23001) = PPO on coins from runs/s1/r5a; FRONT2 (runs/k1/front2, GPU 2, seed
  23002) = the same plus the world-model frontier and System 2 chooser. Same reader v5, weights, 18,000-tick episodes.
- Reader v6 (runs/k1/hud/reader_v6.pt, 19:12): +570 frames at reading-change points of the phase-1/2 runs labelled by System 2. On those
  hard frames it agrees with System 2 87% (v5 65%) and changes its reading between consecutive frames 38% of the time, the rate at which
  System 2 says the count truly changes there (40%); v5 62%. Held-out coin value 83.5% (label noise remains).
- Phase 3b (from ~19:20 CDT): REAL4 (runs/k1/real4, GPU 1, seed 24001) and FRONT3 (runs/k1/front3, GPU 2, seed 24002) continue from the
  phase-3 checkpoints (runs/k1/ck/real3_end.pt, front2_end.pt; 12 min each) with reader v6, all else as phase 3.
- FRONT3 had been launched on the 2080 Ti by a shell-chain mistake (the export reached only the first background job); relaunched as
  FRONT4 on the free 4090 (19:40).
- REAL4 at 45 min (20:25): 38 visits up to 15,170 ticks, 224,000 course ticks, 0 coins, 15 deaths in 24 episodes: the agent stands still
  against a grassy wall for whole visits (runs/k1/hud/sheet_real4.png). The death weight System 2 chose (10 coins per life) made the
  "avoid dying" agent again (the 09-27 lesson, then at -20). FRONT4 at 40 min: 65 pickups in 132k course ticks (0.25-0.40 per course-
  minute), max 8 coins per visit, course_y_max up to 1,457, 30 deaths in 24 episodes, ~10 frontier trips and ~10 System 2 choices per
  minute; it also latches false course visits while swimming in the castle moat (reader course flag on the power meter).
- System 2 revised its weights from that outcome (runs/k1/objective2.json): coins 1, star 10, life lost 0.1, "reduce the life penalty so
  exploration beats hiding". Phase 4 (from 20:35): REAL5 (runs/k1/real5, PCI 1, seed 25001, from r5a) and FRONT5 (runs/k1/front5, PCI 2,
  seed 25002, from FRONT4's checkpoint) on those weights, reader v6.
- FRONT5 (from FRONT4's checkpoint) never reached the course (0 of 24 envs at 15 min, 2-8 in the castle, the rest on the grounds): 45 min
  of PPO under the 10-coin death weight with frontier pads recorded as own actions had destroyed the castle chain. Stopped at 21:05. The
  frontier line restarts from the habits when a GPU is free.
- Coin head (runs/k1/hud/coin_v1.pt, scripts/object.py): System 2 boxes "the nearest coin" on 994 own frames (random in-course frames: 6%
  have a coin; frames 1-3 decisions before an own pickup: 19%); 140 boxes; held-out F1 0.77 at threshold 0.15, median box error 3.6 px
  (runs/k1/hud/sheet_coinboxes.png: the boxes are right, and the pit floor holds coins the agent walks past). Fires on 0 of 30 random
  frames (conservative).
- APPROACH (from 21:07, runs/k1/appr, PCI 2, seed 26001, from r5a): REAL5's recipe plus the approach term (play.py --approach: 0.05 per px
  of growth of the nearest coin since the last pickup, at most 8 px per tick; the s1 mechanism).
- Killed by the owner at 21:35 (all runs stopped, no game processes left). Last numbers: REAL5 at 31 min 0.24 pickups per course-minute,
  max 8 coins per visit, one episode to y 2,345 (above the remembered 2,140), 8 deaths in 12 episodes; APPROACH at 13 min, too early.
  No frozen evaluation was run. Stars: 0.
- Owner's questions and the answers given (21:20-21:40): with infinite compute the code as it stands gets at most the 100-coin star (and
  only with the reader relabel loop automated); the five precision stars have no success generator. What changes that: (1) return that
  works at any range (graph over remembered cells with measured hop reliabilities, hop controller practised on its own trips; the one
  number: arrival at any remembered cell, target 60%+), (2) an archive of every new cell with the trajectory that reached it, explored by
  return-then-explore, so first successes (on the post, holding the King) are new cells kept for being new, not events anyone labels,
  (3) the policy trained on its own archive (self-imitation to cells) plus PPO on the counters, (4) the reader relabel loop automated.
  Other games: nothing per game in the loop; damage numbers play the role of coins; hard parts are real-time-only experience, tick rate
  against humans, non-stationary opponents.

Frozen evaluation: runs/k1/eval.sh <gpu> <seed> <minutes> <reader> name=policy ... (12 envs per arm in parallel, 18,000-tick episodes,
visits by the reader; hud.py score has System 2 read visit-end frames; stars from Milestones).

## Facts still true (measured earlier, details in git)
- Habits r5a reach the course ~85% of episodes; course entry median 1,600 ticks; ~0.6 deaths per 4,500-tick episode; memory tops at y 2,140
  (summit 4,242); nobody has climbed the mountain in 49 game-hours of habit play.
- World model + quasimetric return (couch/agent/world.py, runs/w3/new/world_dyn.pt --commit 8): return to a remembered view 800-4,000 units
  away 42.0/37.8% vs habit 16.0/18.7 vs shuffled 10.2/11.8 (compass ceiling 62%); far arrivals 4-7%; one round of own practice gave no gain
  over a same-seed refit. Frontier by local novelty explores no more than habits; goal-directed travel explores 2.5x more.
- System 2 (GPT-6 Luna via Codex): names visible targets (precision 0.92 with a second look), reads HUD digits off whole frames, cannot judge
  height, landings or progress in terrain, cannot navigate.
- The one-star hand-written recipe (09-26) took 33/288 stars in real time; rejected by the owner as memorisation; the real-time fleet
  (RtFleet --warm, p99 45 ms) and its lessons stay.

## Not to restart (measured dead ends; details in git history)
Dreamer/RSSM mind, view graphs, route replay, maps/SfM/relocalisers, VLM progress rankings, RND/novelty rewards, PPO on self-set drill
rewards, hindsight goal imitation, S2-labelled landing heads, success-gated planning, VLM direct motor control, NitroGen, head-spread
exploration, dynamics backprop through a consequence model, screen-space raised-landing labels, AWR policy extraction from undirected data,
frontier by local novelty, the screen-point goal stack as a whole (M + actor plateaued at 13-17% go hits, 0 post pounds, flat learning curve).

## Artifacts (runs/ is gitignored)
Policies: runs/s1/r5a (habits), runs/t1/real (26 min coin PPO), runs/k1/* (this session). Reader: runs/t1/hud/reader.pt (v4), labels
runs/t1/hud/labels*.json, frames runs/t1/hud/frames.npz. World: runs/w1/prep, runs/w3/new/world_dyn.pt, runs/w2/critic.pt. Feet head
runs/s2/spot/mario_v2.pt. Caches for the world model: runs/s3/cache, runs/e2/learn/cache, runs/a1/cache.
