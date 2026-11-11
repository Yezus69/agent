# State (2026-11-11, night): the repo is cut to one architecture, the network learner. 1 star of 120, no second star. Nothing is running. Read this, then AGENTS.md

## What the owner decided on 11-11 (his words are in AGENTS.md)

- One architecture from now on: the network learner (`scripts/one.py`, `couch/agent/one.py`). The touch agent, the
  world-model agent, the experiment-card ceremony and about 40 read and fit scripts left the tree; everything is at the tag
  `pre-cleanup-2026-11-11`. 658 files and 55,600 lines became 52 files and about 15,100.
- An LLM may teach during training; it costs money, so its calls must fall, and the agent must end up better than its
  teacher. The trained agent plays with no LLM.
- Keep the repo small, keep the surgery tool, and do not spend a run on what can be worked out from the record.

## Where the agent stands

- **One star: 'Behind Chain Chomp's Gate'.** Taken 9 times in training with the teacher (Terra) in the loop (R402-R405,
  R411, R419-R421, R425) and 4 times by frozen weights with no LLM, in real time, from power-on on new saves (R407 twice,
  R410, R424). About one star per learner-hour at best; no second star; a Terra-sparse chain made the frozen player worse
  (R424: 2 pounds on the post against 16).
- **What the network learns is what it is paid for and what happens often**: the walk to the castle and the course, coins
  (+26 to +39 percent by frozen copies, R473/R474), leaving water. Paid for anything it can produce cheaply, it farms it
  within an hour (rarity through the camera R543/R549, true height up a dead-end face R548, a learned predictor of stars R497).
- **The open problem** is the first success at each new thing and then learning from it faster than a teacher can teach:
  the next star cheaper than the last. Nothing in the tree does that yet.

## The one architecture, as it is in the tree

`scripts/one.py` (2,754 lines, 164 switches) has been run in two ways; the surgery read of both is below.
The switches the record settled were stripped on 11-11 in six commits (bd6424ad to bfb92239; 1,701 lines, 53 switches): the
press cost and the Far critic, the oracle arms, the rarity pays and place senses, the precursor sense, the star reflex and
star sense, genomes and temperaments. `--star-pay` stays. A saved network that still holds `fast_star`, `fast_w3` or
`fast_gv / gu / gq / gk` loads with those fields dropped; neither network named below holds any of them.
After the strip the tests, both frozen reads (planner; `--plan off` with the writer) and both networks were checked, and the
planner, `Writer` and `Bouts` give identical numbers to before on fixed seeds. No learning run was started: the learner
process and the teacher path are covered by the tests only, and `train_loss`, `learner` and `Thinker` are unchanged.
- **Learning with the planner and the teacher** (11-04/05, the line that took the star): 32 bodies play, the planner searches
  the network's own world model, every part of the network is trained by gradient from its own lives (`train_loss` in
  `couch/agent/one.py`), Terra reviews lives and checks practice tries, and a practice engine returns bodies to frontier
  spots. Command of record: card O15-on at the tag. Networks: `runs/lab/O13-train/20261105-122530/learn/net.pt`, baselines
  in `runs/core/baselines` (o8_start.pt), saves in `runs/core/saves/o8`.
- **Held decisions written in closed form, no LLM** (11-07 to 11-10): the trunk is frozen (`--frozen 1 --plan off`), the
  policy's fast layer is solved from every own pay (`--write`, `--bout`, `--pool`), several processes learn as one. Latest
  network: `runs/lab/O56-three/20261108-013218/merged/net.pt` with `writer.pt`. It learns coins, not stars.

## How to run (checked after the cleanup on 11-11)

- Tests: `~/venvs/gpu/bin/python -m pytest couch/tests scripts/tests -q` (254 tests, 50 s;
  `test_close_quits_and_releases_lease` fails now and then when the box is busy, a race in its fake game, and passes alone).
- A frozen read (no learner, no LLM; 8 bodies, 2 minutes, ran clean):
  `~/venvs/gpu/bin/python scripts/one.py --run runs/lab/<name>/a --ckpt runs/lab/O56-three/20261108-013218/merged/net.pt --frozen 1 --envs 8 --minutes 2 --device cuda:2 --gpus 2 --seed 1`
  then `scripts/frozen_read.py <run>` (stages from the castle to the star) and `scripts/post_read.py <run> 30`.
- Model surgery on any run that kept its replay: `scripts/one_surgery.py <run> --device cuda:1 --out <file>.json` (what each
  part learned, what moves it, how the heads read the agent's own frames, whether credit reaches the choices that caused pay).
- The lab launcher is gone; scripts start directly. A learning run with Terra spends Codex money: say the calls per
  body-hour before starting one.
- Box: two RTX 4090 (cuda:0/1), RTX PRO 5000 72 GB (cuda:2, the games render there), 128 GB. Never delete under `runs/`.
- Judge a change on 24 bodies or more against a control run in the same session, from frozen weights, and look at a
  contact sheet (`scripts/film.py`) before believing a number.

## The surgery read of the two ways (11-11, R560; no new play was needed)

- **Gradient way: its own pay does not reach the choices before it.** 43 surgery reads were already on disk
  (`runs/lab/O1*/*/surgery*.json`, `O2*`; 11-04 to 11-06). Change in log-probability of the pads pressed 3, 10 and 30 ticks
  before a pay, from the run's start network to its end, less the same on random rows: +0.022, +0.025, +0.012 (spread
  between reads 0.15 to 0.17; above random in 20, 17 and 15 of 43). The 3 s before a step the teacher verified: +1.45,
  above random in 26 of 27 reads. So the policy moved where the teacher verified and nowhere else; the real-outcome term
  was a tenth of the pull on it (copying the planner and imagination were the rest). Its frozen copies never beat their
  start network (R407, R426), fewer teacher calls made them worse (R424), and on a fresh replay it collapsed by copying
  its planner (R450). The trunk does learn: value against own returns 0.6 to 0.95, executed against shuffled pads 0.85 to 0.89 at 2 s.
- **Closed-form way: its own pay does change the frozen player.** Frozen copies against the start network on new seeds,
  with shuffled controls: coins +26 % (shuffled -6 %, R473), +39 % (shuffled -3 %, R474), +18.5 % in real time (R476).
  Told the true outcome it learned the pound within the hour (15 against 2; R468, oracle, quarantined). It follows any pay
  within an hour, the farmable ones too. From own HUD pays it learned coins and no pound or star, and it flattened after
  about 380 body-hours. The surgery tool cannot read it as it is: these runs kept no replay and its credit read skips counter pays.
- **The tool after the strip:** on `runs/lab/O13-train/20261105-122530/learn` the commit before the strip and the tree
  now give identical credit, policy pull, weight change, dead units and steps reads; the reads that sample imagination
  differ by sampling (reports in `runs/lab/strip-check/`).

## Next: complete the recipe (the owner's direction of 11-11, D071)

- **He rejected both ways as the way the policy learns.** The closed-form way has a fixed ceiling (a frozen trunk; it
  flattened at about 380 body-hours). Learning what the teacher verifies has the teacher as its ceiling and a token cost
  that grows with every hour played.
- **His test for every part:** the same code must get stronger with more compute, with nothing hand-written, frozen or
  teacher-bound capping it. SM64 on this box is the proof of the recipe; a Fortnite champion is the same recipe with more
  cards. Other games may be trained on. Paid teacher calls are allowed only in a form that scales.
- **The recipe to complete in this one network:** (1) trained end to end to predict what its presses do, to value where that
  leads in the game's own terms, and to act; (2) search makes each choice better than the first guess, and the policy learns
  the better choice only when the real outcome confirms it; (3) goals are sentences from the game's own screens and brief,
  and the same network is conditioned on them, so a new star is a new sentence; (4) the teacher is asked once per new
  thing, never per try or per life, and the agent's own senses learn its answers; (5) the final signal is the game's own
  outcomes, which is how the agent passes its teacher; (6) more games and play against its own copies are later knobs.
- **Where the loop is open today (R560):** the policy copies the planner whether or not real outcomes agree, the value has
  almost nothing real to learn from because pay is rare, and own pay does not reach the choices before it.
- **The open problem is sparse goals in a 3D world from pixels:** the first success at each new goal, then credit from the
  real outcome. Measure: a second distinct star by frozen weights with no LLM, then a third for less play than the second.

## What the record says (details and numbers in docs/FAILED.md; grep it before proposing anything)

- A drive the agent can satisfy cheaply is farmed: novelty, rarity, learning progress, contingency, a learned predictor of
  reward paid as reward. Use such senses to choose what to practise; let the game's own pays check them.
- One tick of one pad carries almost no information about any return; held decisions and chunks do.
- The teacher rated places, about one frame in 1 to 4 s, so the weights learned the commute it graded and nothing past it.
- Views are not places, and the agent moves the camera: every appearance-based place or progress sense was moved by it.
- Hand-written behaviour buys a number and leaves nothing learned (the star reflex R479-R482; the touch agent).
- **The touch agent (11-10/11, at the tag)** finds its own body in 14 s, its controls in 10 s and its moves in 3 minutes,
  reaches the castle door within 8 minutes on about 1 trip in 3, and never entered a course. A small network trained on
  every body's own choices (will I get there with my controls, what pay follows) raised the door to 11, 11 and 12 of 24
  against 5 of 24 in the same session and cut water from 31 to about 10 percent of play (R559); nothing past the door moved.
- Runs do not repeat per seed on this box. Batches of 8 have misled many times.
