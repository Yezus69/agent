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
- Next: temporal-distance novelty (reachability): an embedding trained on own trajectories so that frames within a few seconds are close;
  a frame pays when it is far in that space from everything remembered. Camera spins and underwater wobble are reachable in seconds,
  so they collapse; the embedding keeps training on wherever the agent dwells, so farmed variety dries up. Gate it offline on the
  adversarial smoke3 frames (underwater + held camera) and the in-course frames, then a 12-min live run must show cells saturating.

## First experiment (not launched): the same network learns power-on -> Bob-omb Battlefield
4 x 12 envs, 8 h, fresh weights, thinker off, new game every boot (--wipe 1), 9,000-tick episodes; REAL vs SHUFFLED novelty (each env
paid another env's), two seeds, paired init. Frozen evals at 0/4/8 h on new seeds (48 episodes per checkpoint per seed), LOOK at films.
Expected REAL castle >= 40% and course >= 10% at 8 h, SHUFFLED castle <= 15%, course <= 2%. Kill: first-person share > 25% or cells
growing linearly at 1 h; REAL castle entries in hour 3 under 2x SHUFFLED.

## Facts still true (measured earlier)
- r5a (habits, old lineage) reaches the course ~70-85% of episodes, median ~250 s; a learned quasimetric return-to-view worked (42% vs
  12% shuffled); System 2 names visible targets well but cannot judge progress or navigate; the real-time fleet holds 10 Hz (p99 45 ms).

## Kept data (runs/ is gitignored)
runs/k1/hud (reader_v6 + S2-labelled own frames, the reward sensor); runs/s2/spot, runs/p3/b, runs/s1/r5a, runs/e34 (old weights, unused
by the new code, kept until the owner says otherwise); runs/smoke3 (the adversarial frames for the novelty gate).
