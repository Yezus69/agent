# State (core, 2026-11-06 10:10): clean-up done; star rule one per body; R430 VN: still candidates not the cause; next = owner

## Where the system stands (the truth, with sources)

- **Distance to the bar:** 1 of 120 stars ('Behind Chain Chomp's Gate'). Taken 9 times in training with Terra in the loop
  (R402-R405, R411, R419-R421, R425) and 6 times by frozen weights with no LLM (R407 2, R410, R424, R426, R430). No rung passed.
- **H7 (D054, 11-05):** every claim of skill is read from frozen weights, from power-on, no LLM, nothing carried over that holds
  an LLM's labels; LLM calls per body-hour must fall in training.
- **Legitimate (audit 11-05, 16,900 lives, telemetry for evaluation only):** restarts are power-ons, course deaths go back to the
  castle, course entries are through the painting, stars are read from the screen. Terra's steps come from its SM64 prior (H2).
- **The owner, 11-06 07:05:** "i am looking to beat the game, after one star agent needs to go get another one with same system".

## The clean-up (11-06 06:30-08:15; table: lab/proposals/2026-11-06-cleanup-audit.md)

- Code before it: tag pre-cleanup-2026-11-06 (70248a90). Commits 2d1f088f, 69fcdfaa; the prune 504f94da (tag pre-prune-2026-11-06).
- **Star progression is one rule for every body** (69fcdfaa).
  - Each body follows the milestone voted from Terra's reviews of bodies holding as many stars as it, leaving out the stars it
    holds. Goals, waypoints, spot picks and place plans follow each body's own milestone.
  - It replaces the holders' special cases: per-body targets b80ae283, holders' vote 7c738057, per-stage votes bac05236.
  - On O18-dense's real review history it gives the same assignments as before: no-star bodies to 'first stake pound', the 9
    holders to 'Big Bob-omb on the Summit: enter Bob-omb Battlefield'.
  - Not yet seen in play (it needs Terra): the next Terra card's first window reads `thinker.votes` in log.jsonl.
- **Deleted:** the `--task` star head (no measured gain; old checkpoints load); the dead Terra-pays-progress path (`relabel`,
  `--own-pay`); dream()'s front-death branch; `Frontier.pick(strict)`.
- **Kept, with evidence:** v8-v11.16 practice (R399-R405, the first four stars); v12 credit (R409-R412); screening (R411); the
  real-time frozen fleet; `--mem` (the start network needs it; no evidence it helps); every fix.
- **Pruned (the owner: "do it here"):** the legacy squirrel stack and its tools and one.py's offline teacher/fit/eval
  subcommands, 6,912 lines; the repo's Python 20,522 -> 13,628. The eight squirrel-era baselines keep their checkpoints; their
  code is at the tag, as for f5_dyn after the 10-25 trim.
- Size: `scripts/one.py` 2,897 -> 2,636 lines, `couch/agent/one.py` 1,324 -> 1,302. Tests: couch/tests 196 pass with the game
  adapter (1 skipped); 334 on CPU with scripts/tests.
- **O19-clean (R427 SP, 0 Codex):** the start network's first frozen minutes match O18-curve's start arm (minute 1 to three
  decimals; minutes 3-9 inside its range: still 0.377 vs 0.374, Z 0.097 vs 0.095, late pads 1.2%); a 5-minute Terra-free
  training run made 1,643 updates, all finite. It does not run the thinker: the star rule is checked by tests and the offline read.

## Frozen reads (no LLM, real time, power-on, new saves, 32 bodies x 100 min per arm)

- R412 (O13-curve SP): O13-train's end pounded the post 17 times vs its start's 6 (p 0.017); training with Terra helped once.
- R424 (O17-curve2 VN): the sparse chain O16-1..4 made a worse player: 2 / 5 / 16 pounds (end / mid / start, p 0.0006).
- **R426 (O18-curve VN, seed 9106):** dense-Terra rerun's end / O16-1's end (sparse) / start: pounds 12 / 5 / 14 (dense > start
  p 0.72), castle 15.6 / 10.4 / 20.4 per body-h. Terra's rate is part of the slide, not all of it. The dense end took the star
  (body 27; runs/lab/O18-curve/20261106-060451/dense_star_b27.png).
- **R430 (O20-still VN, the owner's go):** with the planner's stand-still candidates off, the start network stood still as
  much (0.402 vs 0.412) and reached the castle as often (20.9 vs 21.6 per body-h, p 0.78): its stillness is its own policy's.
  It took the star (body 29). Post pounds vary 4-14 between identical frozen runs, so per-arm pound gaps are noise.

## Why the night's training made a worse player (open; runs/lab/O18-dense/20261106-042245/diag/FINDINGS.txt)

- O16-1 and O18-dense both began from an empty replay: `lab.py stop` lost O15-on's ring (R418). That is a confound.
- The progress sense rates by place, not by pounding; own pay does not pay pounds made on the castle grounds.
- Practice rows are never imitated. The policy imitates the planner's travel picks, 43-47% of them more than 1,000 u from the post.
- Passivity: imagination stops preferring movement as the heads sharpen (score gap 0.18 -> 0.05); frozen still share start 0.41,
  chain 0.49-0.59. R430: at play time the planner's still candidates are not the cause; the policy's own picks are.
- **R431 (O22-eyes, full frames):** the agent's own 64-number tokens read on the post top vs beside 0.973, in the air vs standing
  0.911; full 768 / 2x grid / 2x zoom add +0.01-0.02. R428-R429's low scores were an under-regularised probe. Eyes fine; learning not.
- Holders steered to the Summit never rose above y = 1,486 u in O18-dense. Steering works; climbing is not learned.

## Next (the owner's pick; Codex meter 76% until Tue 11-10 07:20; no Terra run without his go)

1. **Terra-paid, about 3 meter points and 4 h:** the empty-replay confound. Rerun link 1 at the dense rate from the same start,
   resuming O13-train's replay as O15-on did, then a frozen read like O18-curve. R412's improving run kept its replay; every
   degrading run (O16-1..4, O18-dense) started empty.
2. **Terra-paid, about 6 points and 6 h:** the redesign A/B in the audit file (Terra as teacher only vs the full steering).
- The second star: holders are steered to the Summit milestone but never climb. The clean-up keeps the steering; learning the
  climb is the open problem.

## Earlier and learned state

- O11-1..6 (11-04 night): pounds 39/27/40/50/40/18, stars 0/0/1/1/1/1; R409-R411: v12 credit, frozen v12 24 pounds vs control 11.
- The start network, the best frozen player: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt (R424 16 pounds and a star,
  R426 14). Tools: frozen_read.py, post_read.py, check_read.py, window_read.py, top_read.py, refit.py, one_surgery.py.

## The owner's direction (11-05, 11-06)

- The agent must learn to play and beat any game from its own experience, efficiently, gaining capability over time until it
  surpasses humans; learning is the heart of the problem. Terra teaches during training; the trained network plays alone (H7);
  every call to Terra costs money, so dependence must fall. One complete system learning together, only DINOv3 frozen; simple
  beats complex; no brittle per-scene logic; no new bugs; judge by gameplay. After one star, the same system gets another.
