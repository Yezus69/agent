# State (2026-10-03 CDT)

Goal and rules: AGENTS.md. Everything before the one-network rebuild (condition chains, judges, referees, programs, coaches, Spot
detectors, the world-model scripts, every measurement and pre-registration) is at tag `pre-one-2026-10-03`; older tags
`pre-coins-2026-09-29`, `pre-trim-2026-09-28`, `pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`. Stars taken by the general
architecture so far: 0.

## Why the old system had a ceiling (measured 2026-10-02)
- The pre-registered run c6 (5.3 h, two arms) never entered Bob-omb Battlefield in 210 episodes; the learner's return was 0 the whole run.
- Cause (c7, frozen, thinker off, 12 envs): best_1546 alone reaches the course 0/48 (either pad, either chain) and 0/36 on older code;
  with the frozen navigator r5a driving off-course 16/27; r5a alone 21/30. Every earlier course arrival was r5a's (--base), deleted in
  a548601. Nothing paid the learner off-course and nothing drove exploration, so a skill outside the chain, once lost, never came back.
- Reward existed only where System 2 wrote a chain step; the chain had none for reaching the course. Competence sat in programs (all 12
  Chomp releases) and never reached S1's weights (0 frozen pounds). C_UP at bias -4 put Mario in first-person 6-8% of ticks.

## The system now (one network, own experience only)
- `couch/agent/policy.py`: fresh-init network. Frozen DINOv3 patch tokens (15x20x768) -> trainable 1x1 projection -> conv eye -> GRU-512;
  inputs also the previous pad and the agreed HUD counters. One categorical per adapter factor (stick 25, each button 2) with a floor inside
  the distribution and a learned hold (repeat the previous value with prob 0.02-0.98); exact log-probs. Heads: value and CLS at +1.5/5/15 s.
- `couch/agent/reward.py`: the brief's counter schema. Objective (stars): +1 per change of the 30-tick-agreed count against a per-save
  ledger (a star the game did not keep is paid back at the next boot's lower read; a misread pays itself back). Progress (coins):
  potential gamma*phi' - phi (cannot be farmed). Lives/health: inputs only.
- `couch/agent/novelty.py`: exploration drive (see the open problem). `couch/agent/ppo.py`: recurrent PPO on own rollouts (T=160, GAE
  0.999/0.95, bootstrap across reboots of a kept save, cut only at a wipe), future loss 0.1; no KL prior, no imitation of anything.
- `couch/adapter/fleet.py`: lock-step fleet; `--wipe p` starts a new game with probability p per boot (both save copies deleted, the
  learner gets a wiped flag). System 2 (`s2.py` + `hud.Relabel`, `--s2`) only teaches the HUD reader on own frames; S1 never reads it.
- `scripts/play.py` (train/eval), `scripts/score.py` (castle/door/course/cells/first-person per episode, bootstrap CI vs a control),
  `scripts/film.py` (contact sheets). The game binary is `binaries/v3` (restored 2026-10-02 from extern/sm64-port/build after the
  snapshot cleanup deleted it through a junction; see its manifest). 11,092 -> ~2,900 lines.
- Measured: 415 ticks/s per 12-env learner on one 4090 (3.9 GB), 29 CPU tests pass.

## The open problem: an exploration drive the policy cannot farm (measured 2026-10-03)
- Patch-token SimHash counts (the synthesis design): fail. At 10-14 bits the grounds alone fill the code space and a course frame has 0
  codes never seen on the grounds (median); at 16 bits standing still makes 2.2 new codes per tick vs 7 per course frame.
- Frame-level CLS cells (leader clustering, radius 0.1 cosine): pass offline (course frames 0.25 from all grounds frames vs grounds
  p99 0.17; swimming/standing/first-person no more novel than walking) and FAIL live: in 11 min the learner held C_UP 99% and C_LEFT
  70% and dived in the moat; cells grew linearly (2,700/min, 30k at 11 min), novelty pay did not decay, castle 0%. The offline gate
  used frames from a policy that had not yet exploited the bonus: a gate must include the adversarial case.
- This reproduces the old dead end ("view novelty pays turning", RND/novelty rewards). In a 3D game where the agent controls the
  camera, appearance novelty is not place novelty.
- Temporal-distance novelty (reachability) is the answer tried next: an embedding trained on own trajectories so that frames within a few
  seconds are close; a frame pays when it is far in that space from everything remembered. Camera spins and underwater wobble are
  reachable in seconds, so they collapse.

- Temporal-distance cells (phi = MLP on CLS, InfoNCE on own pairs within 5 s): offline on the farmed frames, new cells per 100 frames
  7.2 -> 3.3 -> 2.5 across episodes (raw CLS 23 -> 24 -> 18) with 90% of course frames still new cells. Live with phi trained online every
  160 ticks the review found metric churn (90% of new cells were revisits under a fixed phi). Now (b2926de): phi fit on a run-long
  reservoir at refits (1/3/9 min, then ~18 min) and frozen between; refits re-cluster and merge cells (counts summed). Live 15 min: merges
  2,169 -> 1,696 and 6,865 -> 1,621 at the refits, novelty pay 20-37 -> 12-17 per minute after the second refit, entropy 2.0-2.4,
  first-person 1.3%; between refits cells still grow 400-1,200 per minute (states new to the current phi). Whether this drives the
  agent anywhere is what e1 tests.

## e1 RESULT (stopped 04:37 CDT by the pre-registered hour-3 rule): local novelty explores more, toward the moat, not the castle
2.73M ticks per arm. Hour 3 castle entries REAL 1 vs SHUFFLED 2 (rule: REAL >= 10 and >= 2x). Course 0 in every arm, stars 0. Per hour
from training traces (episodes >= 8,000 ticks), castle entries realA 5/0/0, realB 2/1/1, shufA 0/0/0, shufB 21/4/2; swim share REAL
0.43-0.48 -> 0.59-0.67, SHUFFLED 0.12-0.40 -> 0.33-0.52; 500-unit ground cells per episode REAL ~195-205 vs SHUFFLED ~106-141 (1.8x
coverage). Novelty pay per minute halved and stayed down (no farm), entropy 2.2-2.6, first-person < 5% (REAL). Looked at (realA e01_00024):
Mario walks ~1 min, passes the castle wall at 92 s, and swims the moat for the rest of the episode. Reading: the temporal-cell drive is
a real, unfarmable coverage drive, but it is myopic; the moat is the largest cheap pool of unseen places and absorbs it, as the old notes
said ("frontier by local novelty explores no more than habits; goal-directed travel explores 2.5x more"; "the moat sink"). With infinite
compute it saturates and moves on; at this budget it does not reach the castle. Weights: runs/e1/*/policy.pt, novelty.pt.
Next (proposed, not built): goal-directed exploration in the same network (Go-Explore without state restore): condition the policy on a
remembered cell (its phi embedding), pick goals at the frontier (low-count cells, far in temporal distance), pay progress toward the goal
in phi space and arrival, then explore from there with the novelty bonus. The project measured goal-directed return working before
(quasimetric return 42% vs 12% shuffled). Open for the owner: whether System 2 may pick goals (e.g. from the brief) or only S1's counts.

## e1 setup (LAUNCHED 2026-10-03 01:37 CDT): does the same fresh network learn power-on -> Bob-omb Battlefield?
runs/e1/launch.sh from the worktree ../agent_e1 at b2926de (binary copied, no junctions), launched detached (Start-Process) so the session
cannot kill it. 4 x 12 envs, 480 min, fresh weights, thinker off, --wipe 1, 9,000-tick episodes; REAL (realA seed 101 GPU 1, realB 102
GPU 2) vs SHUFFLED novelty (shufA 101 GPU 2, shufB 102 GPU 1: paid another env's novelty), paired init. ~274 ticks/s per arm.
Watcher runs/e1/watch.py (every 10 min -> watch.jsonl, STOP files): entropy < 0.3, first-person > 25% after 1 h, REAL novelty pay per
minute rising > 1.5x its first 30 min, disk < 15 GB, hour 3 REAL castle entries < 10 or < 2x SHUFFLED. Expected at hours 7-8: REAL
castle >= 30%, course >= 5% of training episodes; SHUFFLED castle <= 15%, course <= 2%. Odds (mine): REAL castle >= 2x SHUFFLED with
CI excluding 0: 40%; REAL course >= 5%: 20%; no difference: 40%. Then frozen evals of the 8 h policies on new seeds (--no-stagger,
learning off) and films.

## Facts still true (measured earlier)
- r5a (habits, old lineage) reaches the course ~70-85% of episodes, median ~250 s; a learned quasimetric return-to-view worked (42% vs
  12% shuffled); System 2 names visible targets well but cannot judge progress or navigate; the real-time fleet holds 10 Hz (p99 45 ms).

## Kept data (runs/ is gitignored)
runs/k1/hud (reader_v6 + S2-labelled own frames, the reward sensor); runs/s2/spot, runs/p3/b, runs/s1/r5a, runs/e34 (old weights, unused
by the new code, kept until the owner says otherwise); runs/smoke3 (the adversarial frames for the novelty gate).
