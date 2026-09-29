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

## Running (runs/k1)
- Phase 1 (18:36-19:00 CDT, runs/k1/real, control): REAL (own coin increments) and CONTROL (shuffled coins) from runs/t1/real/policy.pt,
  24 envs, 9,000-tick episodes, reader v4, coin 1 / star 50 / death 5. Purpose: first learning + frames for the reader. Found by looking
  (runs/k1/hud/sheet_k1.png): reader v4 misread 8 of 30 in-course frames (labels had 1-14 examples of most digits) and the agent spends
  nearly all its course time in the brown elevator pit the s1 rounds taught the habits, which holds ~5 coins.
- Reader v5 (runs/k1/hud/reader_v5.pt): +716 late in-course frames labelled by System 2 (rule-free sheets), fit on 2,244 frames: 29/30 by
  eye on random in-course frames (v4 22/30; System 2 itself 28/30). Held-out coin value 79%, dominated by label noise (System 2 writes
  coins 0 where no counter is drawn) and the rare glyphs 6-9; refit as the agent's counts grow (hud.py sample --course, label --plain, fit).
- Phase 2 (from 19:03 CDT, runs/k1/real2, control2): from the phase-1 checkpoints (runs/k1/ck/*_p1.pt), 18,000-tick episodes, reader v5,
  System 2's weights from the route-free brief (runs/k1/objective.json: coins 0.1, star 10, life -1 -> normalized coin 1 / star 100 /
  death 10; entry 5 once per episode), paid increments capped at 3 per agreed reading. Seeds 22001/22002, 24 envs each, one GPU each.
Expected: coins per course-minute rises over hours in REAL and not in CONTROL; max coins per visit climbs; the agent leaves the pit
(course_y_max and new places in the sealed telemetry). Kill: REAL's pickups per course-minute not above CONTROL's after 60 min of matched
play. If coverage stalls in the pit: exploration by return to rarely visited remembered places (world.py Frontier, own-sense course gate)
between coin runs, and System 2 choosing far remembered places with coins in view.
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
