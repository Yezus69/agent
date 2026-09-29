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
- REAL (GPU 1, seed 21001) and CONTROL (GPU 2, seed 21002, shuffled coins): 24 envs, 9,000-tick episodes, parent runs/t1/real/policy.pt
  (26 min of coin PPO from r5a on 2026-09-27: pickups 0.34 -> 2-3 per course-minute, never evaluated frozen), reader v4 (reads 0-9 only),
  coin 1 / star 50 / death 5. Purpose: first learning phase + frames with two-digit coin counts for the reader.
- Reader v5: labels of late in-course frames (`hud.py sample --course`) by System 2, refit, checked by eye; then both arms relaunch from
  their checkpoints with reader v5, 18,000-tick episodes and System 2's weights.
Expected: coins per course-minute rises over hours in REAL and not in CONTROL; max coins per visit climbs toward 100; a coin star is the
first star. Kill: REAL's pickups per course-minute not above CONTROL's after 60 min of matched play; or the reader disagrees with System 2
on >10% of two-digit frames.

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
